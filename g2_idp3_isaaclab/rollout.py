"""Run a single batched iDP3 policy against independent Isaac Lab physics scenes."""
import argparse
import faulthandler
from collections import deque
from itertools import count as count_frames
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, required=True)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seconds", type=float, required=True)
parser.add_argument("--check-reset", action="store_true")
parser.add_argument("--continuous", action="store_true")
# Isaac Lab 3.0 accepts headless and camera settings through AppLauncher
# kwargs. They are absent from the built-in CLI registered below.
parser.add_argument("--headless", action="store_true")
AppLauncher.add_app_launcher_args(parser)


def episode_outcome(window, *, lift, tilt, contained, contact, elapsed, limit, validation):
    import numpy as np

    if not contained:
        return "parts spilled"
    if lift < -.08 or tilt > 65.:
        return "bin dropped"
    window.append((lift, tilt, *contact))
    if len(window) == window.maxlen:
        history = np.asarray(window)
        low, high = validation["lift_height_m"]
        if (low <= history[:, 0].mean() <= high
                and np.ptp(history[:, 0]) < validation["max_hold_drift_m"]
                and history[:, 1].max() < validation["max_tilt_deg"]
                and np.all((history[:, 2:] > validation["contact_force_threshold_n"]).mean(axis=0)
                           > validation["minimum_contact_fraction"])):
            return "success"
    return "timeout" if elapsed >= limit else None


def main(args, app):
    import io
    import json
    import math
    import subprocess
    import sys
    import time
    import urllib.request

    import numpy as np
    import torch
    import carb
    if not args.continuous:
        from PIL import Image, ImageDraw

    from environment import LoadedBinEnvironments, tensor, verify_lens
    from optics import optical_rays

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "g2_idp3_data_generation"))
    from capture import corrupt_depth_points
    from geometry import parts_inside
    from point_cloud import sample_points

    ready = json.loads((args.output / "policy_ready.json").read_text())
    cfg = ready["point_cloud"]
    if (ready["observation_steps"], ready["execute_steps"], cfg["num_points"], cfg["frame"]) != (
            2, 15, 4096, "camera_optical"):
        raise ValueError("Expected the G2 iDP3 2-frame/15-command, 4096 optical-point checkpoint")

    # The existing G2 evaluator uses PhysX's local collision cooker for these
    # meshes. UJITSO can stall while attaching the replicated physics stage.
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/cooking/ujitsoCollisionCooking", False)
    settings.set_bool("/app/asyncRendering", False)
    settings.set_bool("/omni/replicator/asyncRendering", False)
    print(f"Creating {args.num_envs} G2 environments", flush=True)
    variant_file = args.output / "scene_variants.json"
    variants = json.loads(variant_file.read_text()) if variant_file.is_file() else None
    env = LoadedBinEnvironments(args.reference, args.output, args.num_envs, args.device or "cuda:0",
                                variants=variants)
    print("Physics initialized. Warming up head cameras.", flush=True)
    count = env.num_envs
    width, height = env.calibration["resolution"]
    rays = optical_rays(env.calibration)
    first_camera = env.scene.env_prim_paths[0] + "/G2/head_link3/head_front_Camera"
    verify_lens(env.scene.stage, first_camera, env.calibration)
    states = np.zeros((count, 2, 16), np.float32)
    clouds = np.zeros((count, 2, 4096, 3), np.float32)
    commands = np.zeros((count, 15, 16), np.float32)
    next_action = np.full(count, 15)
    fresh = np.ones(count, dtype=bool)
    tracking = [[] for _ in range(count)]
    all_episodes = [[] for _ in range(count)]
    hold_windows = [deque(maxlen=60) for _ in range(count)] if args.continuous else []
    episode_numbers = [1] * count
    reset_check = None
    # Let the reset scene settle under normal drives before camera warmup.
    # Avoid driving the Kit viewport during this physics-only check.
    opened = torch.cat((env.last_arm, torch.ones((count, 2), device=env.device)), dim=1)
    support_trace = []
    for tick in range(30):
        env.step(opened, render=False)
        if tick in (0, 5, 14, 29):
            support_trace.append(env.measurements()[0][:, 2].tolist())
    (args.output / "table_support.json").write_text(json.dumps({
        "reset_z_m": env.starting_poses[:, 2].tolist(), "frames": [1, 6, 15, 30],
        "bin_z_m": support_trace,
    }, indent=2) + "\n")
    print(f"Settled bin heights: {support_trace[-1]}", flush=True)
    if np.max(np.abs(np.asarray(support_trace[-1]) - env.starting_poses[:, 2])) > .01:
        raise RuntimeError("Bin failed tabletop support after physics settling. See table_support.json.")

    # Warm up the render products before sending observations to the policy.
    for _ in range(6):
        env.step(opened)
        # Isaac Lab updates cameras lazily. Tick the render product during
        # warmup so the first policy step does not read its empty initial buffer.
        _ = env.camera.data
    # Kit can publish empty depth buffers while RTX finishes loading. Keep
    # pumping the live viewport and camera renderer at the settled pose.
    deadline = time.monotonic() + 60
    depth_min, depth_max = cfg["depth_range_m"]
    waiting_for_depth = False
    while True:
        depth = tensor(env.camera.data.output["distance_to_image_plane"]).reshape(count, -1)
        valid_counts = ((depth > depth_min) & (depth < depth_max)).sum(dim=1)
        if bool((valid_counts >= 100).all()):
            print(f"Head depth ready in all {count} environments.", flush=True)
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Head depth did not become ready within 60s of Kit warmup. "
                f"In-range pixels per environment: {valid_counts.tolist()}."
            )
        if not waiting_for_depth:
            print("Waiting for valid head depth while Kit finishes loading.", flush=True)
            waiting_for_depth = True
        env.sim.render()
        env.camera.update(0., force_recompute=True)
    env.elapsed.zero_()
    start_bins, start_parts, _ = env.measurements()
    expected_z = env.starting_poses[:, 2]
    bad_support = np.flatnonzero(np.abs(start_bins[:, 2] - expected_z) > .01)
    if bad_support.size:
        raise RuntimeError(
            f"Bin failed tabletop support before policy inference in envs {bad_support.tolist()}. "
            f"Reset Z values: {expected_z.tolist()} m. Warmup Z values: {start_bins[:, 2].tolist()} m."
        )
    for i in range(count):
        if not parts_inside(start_bins[i], start_parts[i], env.part_boundary,
                            env.validation["part_containment_tolerance_m"], env.samples[i]["geometry"]):
            raise RuntimeError(f"Parts are outside the bin before policy inference in env {i}")
    first_state = env.state().cpu().numpy().copy()

    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    frames = 0
    grids = (cols * width, rows * height)
    encoder = None
    if not args.continuous:
        encoder = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{grids[0]}x{grids[1]}",
            "-framerate", "30", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output / "overview.mp4"),
        ], stdin=subprocess.PIPE)
    if env.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(env.device)
    started = time.monotonic()
    inference_seconds = 0.
    queries = 0
    requested_frames = round(args.seconds * 30)
    depth_check = None
    try:
        frame_indices = count_frames() if args.continuous else range(requested_frames)
        for frame in frame_indices:
            if not app.is_running():
                break
            if args.check_reset and frame == requested_frames // 2:
                before_state = env.state()[1:].clone()
                before_clock = env.elapsed[1:].clone()
                before_queue = commands[1:].copy()
                before_history = clouds[1:].copy()
                before_cursor = next_action[1:].copy()
                env.reset(env.all_ids[:1])
                fresh[0] = True
                states[0].fill(0)
                clouds[0].fill(0)
                commands[0].fill(0)
                next_action[0] = 15
                start_bins[0] = env.starting_poses[0]
                all_episodes[0].append(tracking[0])
                tracking[0] = []
                reset_check = (torch.equal(env.elapsed[1:], before_clock)
                               and torch.equal(env.state()[1:], before_state)
                               and np.array_equal(commands[1:], before_queue)
                               and np.array_equal(clouds[1:], before_history)
                               and np.array_equal(next_action[1:], before_cursor))
                if not reset_check:
                    raise RuntimeError("Resetting env 0 changed another environment")
                # Refresh the head image at the reset state before policy
                # inference, without spending a physics step on other envs.
                env.sim.forward()
                env.sim.render()
                env.camera.update(0., force_recompute=True)

            camera = env.camera.data
            depths = tensor(camera.output["distance_to_image_plane"]).cpu().numpy().reshape(count, height, width)
            if encoder is not None:
                rgbs = tensor(camera.output["rgb"]).cpu().numpy()[..., :3].copy()
            measured = env.state().cpu().numpy()
            for i, depth in enumerate(depths):
                points = (depth[..., None] * rays).reshape(-1, 3)
                if frame == 0 and i == 0:
                    saved = np.load(env.references[0] / "depth_0000.npy").reshape(height, width)
                    valid = np.isfinite(saved) & np.isfinite(depth) & (saved > .1) & (saved < 1.) & (depth > .1) & (depth < 1.)
                    if encoder is not None:
                        np.save(args.output / "arena_initial_depth.npy", depth)
                        Image.fromarray(rgbs[i]).save(args.output / "arena_initial_head.jpg")
                    if valid.sum() < 100:
                        finite_depth = depth[np.isfinite(depth)]
                        raise RuntimeError(
                            f"Only {valid.sum()} comparable pixels. Arena depth has {finite_depth.size} "
                            f"finite pixels and {( (finite_depth > .1) & (finite_depth < 1.) ).sum()} in range."
                        )
                    abs_diff = np.abs(depth[valid] - saved[valid])
                    depth_check = {"valid_pixels": int(valid.sum()),
                                   "median_absolute_depth_error_m": float(np.median(abs_diff)),
                                   "p90_absolute_depth_error_m": float(np.quantile(abs_diff, .90))}
                    (args.output / "depth_comparison.json").write_text(json.dumps(depth_check, indent=2))
                    if depth_check["median_absolute_depth_error_m"] > .05:
                        raise RuntimeError(f"Reference depth mismatch: {depth_check}")
                # Match the generated-scene evaluator's per-frame sampling
                # order, including its clean draw before adding depth noise.
                rng = np.random.RandomState(
                    (env.samples[i]["seed"] + ready["seed"] + 100003 * int(env.elapsed[i]) + i) % 2**32
                )
                sample_points(points, cfg, rng)
                cloud = sample_points(corrupt_depth_points(points, env.samples[i]["depth_noise"], rng), cfg, rng)
                states[i, 0] = measured[i] if fresh[i] else states[i, 1]
                clouds[i, 0] = cloud if fresh[i] else clouds[i, 1]
                states[i, 1] = measured[i]
                clouds[i, 1] = cloud
            fresh[:] = False
            needed = np.flatnonzero(next_action == 15)
            if len(needed):
                payload = io.BytesIO()
                np.savez(payload, state=states[needed], point_cloud=clouds[needed])
                request = urllib.request.Request(f"http://127.0.0.1:{ready['port']}/dp3/batch",
                                                 data=payload.getvalue(), method="POST")
                with urllib.request.urlopen(request, timeout=60) as reply:
                    prediction = json.load(reply)
                batch = np.asarray(prediction["actions"], dtype=np.float32)
                if batch.shape != (len(needed), 15, 16) or not np.isfinite(batch).all():
                    raise RuntimeError(f"Invalid policy batch shape or values: {batch.shape}")
                commands[needed] = batch
                next_action[needed] = 0
                inference_seconds += prediction["inference_seconds"]
                queries += 1
            actions = commands[np.arange(count), next_action]
            next_action += 1

            # Record the physics state and the action chosen for that state.
            bins, parts, contacts = env.measurements()
            applied = env.step(torch.as_tensor(actions, device=env.device))
            if encoder is not None:
                applied = applied.cpu().numpy()
                grid = Image.new("RGB", grids)
                labels = ImageDraw.Draw(grid)
            restart_ids = []
            for i in range(count):
                lift = float(bins[i, 2] - start_bins[i, 2])
                quat = bins[i, 3:]
                tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * np.sum(quat[1:3] ** 2), -1., 1.))))
                contained = parts_inside(bins[i], parts[i], env.part_boundary,
                                         env.validation["part_containment_tolerance_m"], env.samples[i]["geometry"])
                if args.continuous:
                    outcome = episode_outcome(
                        hold_windows[i], lift=lift, tilt=tilt, contained=contained, contact=contacts[i],
                        elapsed=int(env.elapsed[i]), limit=requested_frames, validation=env.validation,
                    )
                    if outcome:
                        print(f"Env {i} episode {episode_numbers[i]} finished ({outcome}). Restarting.", flush=True)
                        episode_numbers[i] += 1
                        restart_ids.append(i)
                    continue
                tracking[i].append((lift, tilt, contained, contacts[i].copy(), measured[i].copy(),
                                    actions[i].copy(), applied[i].copy(), bins[i].copy()))
                y, x = divmod(i, cols)
                grid.paste(Image.fromarray(rgbs[i]), (x*width, y*height))
                labels.text((x*width+10, y*height+10), f"Env {i}   Lift {lift*100:.1f} cm",
                            fill="white", stroke_width=1, stroke_fill="black")
            if encoder is not None:
                encoder.stdin.write(grid.tobytes())
            if restart_ids:
                env.reset(env.all_ids[restart_ids])
                fresh[restart_ids] = True
                states[restart_ids] = 0.
                clouds[restart_ids] = 0.
                commands[restart_ids] = 0.
                next_action[restart_ids] = 15
                start_bins[restart_ids] = env.starting_poses[restart_ids]
                for i in restart_ids:
                    hold_windows[i].clear()
                env.sim.forward()
                env.sim.render()
                env.camera.update(0., force_recompute=True)
            frames += 1
            if frames == 1:
                (args.output / "first_frame").touch()
                faulthandler.cancel_dump_traceback_later()
            if not args.continuous and frames % 60 == 0:
                print(f"Frame {frames}/{requested_frames}, {count} parallel environments", flush=True)
    finally:
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("Video encoding failed")

    if not frames:
        raise RuntimeError("No rollout frames were collected")
    if args.continuous:
        return
    results = []
    for i in range(count):
        all_episodes[i].append(tracking[i])
        for segment, data in enumerate(all_episodes[i]):
            if not data:
                continue
            lift, tilt, inside, contact, state, raw_action, action, poses = map(np.asarray, zip(*data))
            trace = args.output / f"env_{i:02d}_episode_{segment:02d}.npz"
            np.savez_compressed(trace, lift_m=lift, tilt_deg=tilt, parts_inside=inside, contact_n=contact,
                                state=state, raw_action=raw_action, action=action, bin_pose=poses)
            hold = lift[-60:]
            fractions = (contact[-60:] > env.validation["contact_force_threshold_n"]).mean(axis=0)
            success = (len(hold) == 60 and .19 <= hold.mean() <= .215 and np.ptp(hold) < .005
                       and tilt[-60:].max() < 5 and inside.all() and np.all(fractions > .8))
            results.append({"env": i, "episode": segment, "frames": len(lift), "success": bool(success),
                            "max_lift_m": float(lift.max()), "hold_lift_m": float(hold.mean()),
                            "hold_drift_m": float(np.ptp(hold)), "hold_max_tilt_deg": float(tilt[-60:].max()),
                            "parts_stayed_inside": bool(inside.all()), "hand_contact_fraction": fractions.tolist(),
                            "trace": trace.name})
    wall_time = time.monotonic() - started
    report = {"num_envs": count, "video_frames": frames, "seed": ready["seed"],
              "checkpoint": ready["checkpoint"], "reference_scene": str(args.reference),
              "isolated_reset_passed": reset_check, "depth_comparison": depth_check,
              "initial_state": first_state.tolist(), "environment_steps_per_second": frames * count / wall_time,
              "rollout_frames_per_second": frames / wall_time, "policy_batches": queries,
              "avg_inference_s": inference_seconds / queries,
              "physics_device": env.device,
              "arena_peak_torch_memory_gib": (torch.cuda.max_memory_allocated(env.device) / 2**30
                                              if env.device.startswith("cuda") else None),
              "results": results}
    (args.output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    args = parser.parse_args()
    faulthandler.dump_traceback_later(75, repeat=True)
    # The default window height can be odd, which triggers continual encoder
    # resize requests in the WebRTC plugin during startup.
    stream_size = {"width": 1280, "height": 720} if args.livestream > 0 else {}
    launcher = AppLauncher(args, enable_cameras=True, **stream_size)
    try:
        main(args, launcher.app)
    except Exception:
        import traceback

        traceback.print_exc()
        launcher.app.close(exit_code=1)
    launcher.app.close()
