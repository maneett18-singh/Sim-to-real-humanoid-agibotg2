"""Batched Isaac Lab runner for residual PPO and fixed-seed evaluation."""
import argparse
from collections import deque
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from isaaclab.app import AppLauncher


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--mode", choices=("train", "evaluate"), required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--residual", type=Path)
    parser.add_argument("--self-imitation", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--headless", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def run(args):
    import carb
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from torch.utils.tensorboard import SummaryWriter

    from environment import LoadedBinEnvironments, tensor
    from residual_ppo import ResidualPPO
    from residual_randomization import Randomization
    from rollout import episode_outcome

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "g2_idp3_data_generation"))
    from geometry import parts_inside, transform
    from point_cloud import sample_points

    def read(name):
        return json.loads((args.output / name).read_text())

    def save(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    cfg = read("residual_config.json")
    ready = read("policy_ready.json")
    if (ready["observation_steps"], ready["execute_steps"], ready["point_cloud"]["num_points"],
            ready["point_cloud"]["frame"]) != (2, 15, 4096, "camera_optical"):
        raise ValueError("Expected the G2 two-observation, 15-command, camera-optical policy")
    torch.manual_seed(args.seed)
    # Only PPO tensors live on CUDA in this process. The environment can keep
    # its known-good CPU PhysX setup and RTX still renders on the GPU.
    policy_device = "cuda:0"
    evaluating = args.mode == "evaluate"
    settings = carb.settings.get_settings()
    for key in ("/physics/cooking/ujitsoCollisionCooking", "/app/asyncRendering", "/omni/replicator/asyncRendering"):
        settings.set_bool(key, False)
    n = args.num_envs
    dr = Randomization(cfg["randomization"], args.profile, args.seed, n, args.output, smoke=args.smoke)
    env = LoadedBinEnvironments(args.reference, args.output, n, args.device, read("scene_variants.json"),
                                render_rgb=evaluating, configure_cameras=dr.configure_cameras)
    dr.initialize(env)
    dr.reset(env.all_ids)
    print("G2 physics and randomization initialized", flush=True)
    opened = torch.cat((env.last_arm, torch.ones((n, 2), device=env.device)), dim=1)
    for _ in range(30):
        env.step(opened, render=False)
    bins, parts, _ = env.measurements()
    if not np.allclose(bins[:, 2], env.starting_poses[:, 2], atol=.015, rtol=0):
        raise RuntimeError(f"Randomized bins failed tabletop support: {bins[:, 2].tolist()}")
    if not all(parts_inside(bins[i], parts[i], env.part_boundary,
                            env.validation["part_containment_tolerance_m"], env.samples[i]["geometry"])
               for i in range(n)):
        raise RuntimeError("A randomized reset spilled parts while settling")
    env.elapsed.zero_()

    def depth_buffers():
        return tensor(env.camera.data.output["distance_to_image_plane"]).cpu().numpy().reshape(n, h, w)

    w, h = env.calibration["resolution"]
    near, far = ready["point_cloud"]["depth_range_m"]
    for _ in range(120):
        env.sim.render()
        env.camera.update(0., force_recompute=True)
        depths = depth_buffers()
        if (((depths > near) & (depths < far)).sum((1, 2)) >= 100).all():
            break
    else:
        raise RuntimeError("Head depth failed to warm up for all randomized environments")
    save("initial_randomization.json", dr.records)
    print(f"Valid head depth in {n} environments", flush=True)

    states = np.zeros((n, 2, 16), np.float32)
    clouds = np.zeros((n, 2, 4096, 3), np.float32)
    base_commands = np.zeros((n, 15, 16), np.float32)
    cursor = np.full(n, 15)
    fresh = np.ones(n, dtype=bool)
    remaining_settle = np.zeros(n, dtype=int)
    rng = [np.random.default_rng([args.seed, i, 719]) for i in range(n)]
    last_applied = opened.cpu().numpy().copy()
    windows = [deque(maxlen=60) for _ in range(n)]
    replay_episodes = [[] for _ in range(n)]
    completed = [None] * n
    episodes = []
    evaluation_trace = []
    elapsed = np.zeros(n, dtype=int)
    start_z = bins[:, 2].copy()
    prev_lift = np.zeros(n)
    peak = np.zeros(n)
    returns = np.zeros(n)
    push_origin = np.full(n, np.nan)
    push_shift = [None] * n
    limit = round(args.seconds * 30)
    features = None
    model = None

    def as_policy(array):
        return torch.as_tensor(array, dtype=torch.float32, device=policy_device)

    def observe():
        nonlocal features
        measured = env.state().cpu().numpy().copy()
        measured[:, :14] += dr.bias
        for i, depth in enumerate(depth_buffers()):
            points = (depth[..., None] * dr.rays[i]).reshape(-1, 3).copy()
            valid = np.flatnonzero(np.isfinite(points).all(1) & (points[:, 2] > near) & (points[:, 2] < far))
            if not len(valid):
                raise RuntimeError(f"Head depth was empty after startup in environment {i}")
            if dr.noise[i]:
                # Perturb optical-axis distance along the same calibrated ray.
                z = points[valid, 2]
                points[valid] *= (1 + rng[i].normal(0, dr.noise[i], len(z))/z)[:, None]
                points[valid[rng[i].random(len(valid)) < dr.dropout[i]]] = 0
            cloud = sample_points(points, ready["point_cloud"], rng[i])
            states[i, 0] = measured[i] if fresh[i] else states[i, 1]
            clouds[i, 0] = cloud if fresh[i] else clouds[i, 1]
            states[i, 1] = measured[i]
            clouds[i, 1] = cloud
        fresh[:] = False
        needed = np.flatnonzero((cursor == 15) & (remaining_settle == 0))
        if len(needed):
            payload = io.BytesIO()
            np.savez(payload, state=states[needed], point_cloud=clouds[needed])
            request = urllib.request.Request(f"http://127.0.0.1:{ready['port']}/dp3/residual",
                                             data=payload.getvalue(), method="POST")
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.load(response)
            command = np.asarray(result["actions"], dtype=np.float32)
            embedding = np.asarray(result["features"], dtype=np.float32)
            if command.shape != (len(needed), 15, 16) or embedding.ndim != 2:
                raise RuntimeError("Unexpected frozen iDP3 bridge output shape")
            if not np.isfinite(command).all() or not np.isfinite(embedding).all():
                raise RuntimeError("Nonfinite frozen iDP3 bridge output")
            if features is None:
                features = np.zeros((n, embedding.shape[1]), dtype=np.float32)
            features[needed] = embedding
            base_commands[needed] = command
            cursor[needed] = 0
        base = base_commands[np.arange(n), np.minimum(cursor, 14)]
        actor = np.c_[features, measured, base, last_applied, np.maximum(0, 1-elapsed/limit), cursor/15]
        bins, _, forces = env.measurements()
        critic = np.c_[actor, bins[:, :3], bins[:, 3:], np.clip(forces, 0, 100)/100]
        return as_policy(actor), as_policy(critic), base

    def reset_ids(ids):
        dr.reset(env.all_ids[ids])
        cursor[ids] = 15
        features[ids] = 0.
        fresh[ids] = True
        remaining_settle[ids] = 12
        elapsed[ids] = 0
        prev_lift[ids] = peak[ids] = returns[ids] = 0.
        push_origin[ids] = np.nan
        for i in ids:
            push_shift[i] = None
            windows[i].clear()
            replay_episodes[i].clear()
        last_applied[ids, :14] = env.last_arm[env.all_ids[ids]].cpu().numpy()
        last_applied[ids, 14:] = 1.

    observation, critic_observation, base = observe()
    model = ResidualPPO(observation.shape[1], critic_observation.shape[1], cfg, policy_device)
    bound = cfg["training"]["residual_rad"]
    metadata = {"base_checkpoint": ready["checkpoint"], "residual_rad": bound,
                "actor_size": observation.shape[1], "critic_size": critic_observation.shape[1],
                "seed": args.seed, "profile": args.profile, "self_imitation": args.self_imitation}
    if args.residual:
        model.load(args.residual, metadata, resume=not evaluating)
    if args.smoke:
        with torch.no_grad():
            zero = model.actor(observation).tanh().cpu().numpy()
        if not np.array_equal(base, np.c_[base[:, :14]+zero*bound, base[:, 14:]]):
            raise RuntimeError("Zero residual does not preserve frozen iDP3")
        initial = env.state().clone()
        reset_ids(np.array([0]))
        if not torch.equal(initial[1:], env.state()[1:]) or not np.all(cursor[1:] == 0):
            raise RuntimeError("Reset affected another simulation")
        fifo = dr.fifo.clone()
        noise = dr.cfg["command_noise_rad"]
        dr.cfg["command_noise_rad"] = 0.
        probe = torch.ones((n, 16), device=env.device)
        delayed = dr.command(probe, np.ones(n, dtype=bool))
        expected = torch.stack([probe[i] if delay == 0 else fifo[i, delay-1]
                                for i, delay in enumerate(dr.delay)])
        if not torch.equal(delayed, expected):
            raise RuntimeError("Per-environment actuator delay failed the FIFO check")
        dr.fifo.copy_(fifo)
        dr.cfg["command_noise_rad"] = noise
        env.sim.render()
        env.camera.update(0., force_recompute=True)
        observation, critic_observation, base = observe()

    def step(record_observation, measured_privileged, candidate):
        latent, logp, value = model.action(record_observation, measured_privileged, deterministic=evaluating)
        if evaluating and not args.residual:
            latent.zero_()
        correction = latent.tanh().cpu().numpy()
        active = remaining_settle == 0
        cursor[active] += 1
        candidate = candidate.copy()
        candidate[:, :14] += bound * correction
        mask = dr.push(elapsed, active)
        at_start = mask & (elapsed == dr.push_frame)
        if at_start.any():
            original_bins, _, _ = env.measurements()
            push_origin[at_start] = original_bins[at_start, 0]
        actual = dr.command(torch.as_tensor(candidate, device=env.device), active)
        last_applied[:] = env.step(actual).cpu().numpy()
        elapsed[active] += 1
        remaining_settle[~active] -= 1
        just_settled = (~active) & (remaining_settle == 0)
        bins, parts, contact = env.measurements()
        start_z[just_settled] = bins[just_settled, 2]
        fresh[just_settled] = True
        lift = bins[:, 2] - start_z
        x, y = bins[:, 4], bins[:, 5]
        tilt = np.rad2deg(np.arccos(np.clip(1-2*(x*x+y*y), -1, 1)))
        done = np.zeros(n, dtype=bool)
        rewards = np.zeros(n, dtype=np.float32)
        for i in np.flatnonzero(active):
            if evaluating and completed[i] is not None:
                continue
            if np.isfinite(push_origin[i]) and elapsed[i] == dr.push_frame[i]+14:
                push_shift[i] = float(bins[i, 0]-push_origin[i])
            inside = parts_inside(bins[i], parts[i], env.part_boundary,
                                  env.validation["part_containment_tolerance_m"], env.samples[i]["geometry"])
            outcome = episode_outcome(windows[i], lift=float(lift[i]), tilt=float(tilt[i]),
                                      contained=inside, contact=contact[i], elapsed=elapsed[i],
                                      limit=limit, validation=env.validation)
            if evaluating:
                evaluation_trace.append({
                    "frame": int(elapsed[i] - 1), "env": int(i),
                    "gripper_command": last_applied[i, 14:].tolist(),
                    "gripper_opening": states[i, 1, 14:].tolist(),
                    "contact_n": contact[i].tolist(), "lift_m": float(lift[i]),
                    "tilt_deg": float(tilt[i]), "parts_inside": bool(inside),
                    "outcome": outcome,
                })
            progress = 8 * (np.clip(lift[i], 0, .20) - np.clip(prev_lift[i], 0, .20))
            bilateral = (contact[i] > env.validation["contact_force_threshold_n"]).all()
            if cfg["training"].get("level_lift_progress", False) and progress > 0:
                progress *= bool(bilateral and inside and tilt[i] < env.validation["max_tilt_deg"])
            holding = bilateral and .19 <= lift[i] <= .215 and tilt[i] < 5 and inside
            reward = progress + .015 * holding + .003 * (bilateral and lift[i] > .01)
            reward -= .01 * min(tilt[i]/20, 2.) + .005 * float(np.mean(correction[i]**2))
            if not evaluating:
                replay_episodes[i].append((record_observation[i].detach().cpu(), latent[i].detach().cpu()))
            if outcome is not None:
                done[i] = True
                reward += {"success": 5., "parts spilled": -3., "bin dropped": -3., "timeout": -1.}[outcome]
                if outcome == "success" and not evaluating:
                    model.replay.extend(replay_episodes[i])
            rewards[i] = reward
            returns[i] += reward
            peak[i] = max(peak[i], lift[i])
            if done[i]:
                entry = {"env": int(i), "scene": env.references[i].name, "outcome": outcome,
                         "peak_lift_m": float(peak[i]), "frames": int(elapsed[i]), "return": float(returns[i]),
                         "push_shift_m": push_shift[i], "randomization": dict(dr.records[i])}
                hold = np.asarray(windows[i])
                if hold.shape == (60, 4):
                    entry["hold"] = {"mean_lift_m": float(hold[:, 0].mean()),
                                     "height_drift_m": float(np.ptp(hold[:, 0])),
                                     "maximum_tilt_deg": float(hold[:, 1].max()),
                                     "contact_fraction": (hold[:, 2:] > env.validation[
                                         "contact_force_threshold_n"]).mean(axis=0).tolist()}
                if outcome == "parts spilled":
                    geometry = env.samples[i]["geometry"]
                    inverse = np.linalg.inv(transform(bins[i, :3], bins[i, 3:]))
                    violations = {}
                    tolerance = env.validation["part_containment_tolerance_m"]
                    for name, pose in zip(env.part_names, parts[i], strict=True):
                        local = (inverse @ transform(pose[:3], pose[3:]) @ env.part_boundary.T)[:3]
                        below = (np.asarray(geometry["cavity_low"]) - local.min(axis=1)).clip(min=0.)
                        above = (local.max(axis=1) - np.asarray(geometry["cavity_high"])).clip(min=0.)
                        if max(below.max(), above.max()) > tolerance:
                            violations[name] = {"below_cavity_min_m": below.tolist(),
                                                "above_cavity_max_m": above.tolist()}
                    entry["containment_violations"] = violations
                episodes.append(entry)
                completed[i] = entry
        prev_lift[:] = lift
        if done.any() and not evaluating:
            reset_ids(np.flatnonzero(done))
            env.sim.render()
            env.camera.update(0., force_recompute=True)
        active_t = torch.as_tensor(active, device=policy_device)
        done_t = torch.as_tensor(done, device=policy_device)
        return record_observation, measured_privileged, latent, logp, value, as_policy(rewards), done_t, active_t

    started = time.monotonic()
    if evaluating:
        from math import ceil, sqrt

        cols, rows = ceil(sqrt(n)), ceil(n/ceil(sqrt(n)))
        size = (cols*w, rows*h)
        video = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                                  "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
                                  "-framerate", "30", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
                                  "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output/"overview.mp4")],
                                 stdin=subprocess.PIPE)
        frames = 0
        try:
            for frame in range(limit):
                step(observation, critic_observation, base)
                if frame == 0:
                    (args.output/"first_frame").touch()
                rgb = tensor(env.camera.data.output["rgb"]).cpu().numpy()
                canvas = Image.new("RGB", size)
                for i in range(n):
                    image = Image.fromarray(rgb[i, ..., :3])
                    label = completed[i]["outcome"] if completed[i] else "Running"
                    event = ""
                    if dr.push_force[i] and elapsed[i] > dr.push_frame[i]:
                        direction = "forward" if dr.push_force[i] > 0 else "backward"
                        event = f" | {direction} push"
                    caption = f"Env {i} | {label} | Peak {peak[i]*100:.1f} cm{event}"
                    ImageDraw.Draw(image).text((10, 10), caption, fill="white", stroke_width=2, stroke_fill="black")
                    canvas.paste(image, (i%cols*w, i//cols*h))
                video.stdin.write(canvas.tobytes())
                frames += 1
                if all(completed):
                    break
                observation, critic_observation, base = observe()
        finally:
            video.stdin.close()
            if video.wait(timeout=30):
                raise RuntimeError("Evaluation video encoding failed")
        with (args.output / "evaluation_trace.jsonl").open("w") as output:
            for row in evaluation_trace:
                output.write(json.dumps(row, allow_nan=False) + "\n")
        save("result.json", {"video_frames": frames, "profile": args.profile, "seed": args.seed,
                             "base_checkpoint": ready["checkpoint"], "residual": str(args.residual) if args.residual else None,
                             "episodes": episodes, "successes": sum(e["outcome"]=="success" for e in episodes)})
        return

    updates = 2 if args.smoke else args.updates
    horizon = 24 if args.smoke else cfg["training"]["rollout_frames"]
    checkpoint = args.output/"residual.pt"
    with SummaryWriter(log_dir=str(args.output/"tensorboard")) as log:
        for update in range(updates):
            batch = []
            episode_start = len(episodes)
            for _ in range(horizon):
                batch.append(step(observation, critic_observation, base))
                (args.output/"first_frame").touch(exist_ok=True)
                observation, critic_observation, base = observe()
            metrics = model.update(batch, critic_observation, args.self_imitation)
            recent = episodes[episode_start:]
            wins = sum(e["outcome"] == "success" for e in recent)
            throughput = (update+1)*horizon*n/(time.monotonic()-started)
            for name, metric in {**metrics, "episodes": len(recent), "successes": wins,
                                 "replay_size": len(model.replay), "transitions_per_s": throughput,
                                 "gpu_memory_mib": torch.cuda.max_memory_allocated()/2**20}.items():
                log.add_scalar(name, metric, model.updates)
            print(f"PPO update {model.updates} | {throughput:.2f} transitions/s | "
                  f"episodes {len(recent)} | successes {wins} | replay {len(model.replay)} | {metrics}", flush=True)
            if update == updates-1 or model.updates % cfg["training"]["save_every_updates"] == 0:
                model.save(checkpoint, metadata)
    if args.smoke:
        verify = ResidualPPO(observation.shape[1], critic_observation.shape[1], cfg, policy_device)
        verify.load(checkpoint, metadata, resume=True)
        with torch.no_grad():
            if verify.updates != model.updates or not torch.equal(verify.actor(observation), model.actor(observation)):
                raise RuntimeError("Reloaded residual differs from the saved policy")
    save("result.json", {"mode": args.mode, "updates": model.updates, "episodes": episodes,
                         "self_imitation": args.self_imitation, "replay_size": len(model.replay),
                         "smoke_passed": args.smoke, "transitions_per_s": throughput,
                         "ppo_gpu_peak_mib": torch.cuda.max_memory_allocated()/2**20,
                         "checkpoint": str(checkpoint)})


if __name__ == "__main__":
    args = parse()
    launcher = AppLauncher(args, enable_cameras=True)
    try:
        run(args)
    except Exception:
        import traceback

        traceback.print_exc()
        launcher.app.close(exit_code=1)
        raise
    launcher.app.close()
