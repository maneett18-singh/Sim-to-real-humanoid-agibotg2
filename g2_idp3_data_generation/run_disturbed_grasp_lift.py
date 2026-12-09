"""Record a cuMotion lift while a seeded physical disturbance moves the bin."""

import argparse
import asyncio
from contextlib import ExitStack
from datetime import datetime
from functools import partial
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

from run_cumotion_grasp_lift import BIN_PATH, CUMOTION, ROOT, scene_path, start_in_isaac


# Simulation seconds. One uniform draw per window keeps the pushes separated.
PUSH_START_WINDOWS_S = ((2.0, 3.0), (3.5, 4.5), (5.0, 6.0))
PUSH_DURATION_RANGE_S = (0.10, 0.18)
HOLD_S = 1.0
VIDEO_FPS = 15
CAMERAS = (
    ("head", "/genie/head_link3/head_front_Camera", (480, 300)),
    ("left_wrist", "/genie/gripper_l_base_link/Left_Camera", (364, 300)),
    ("right_wrist", "/genie/gripper_r_base_link/Right_Camera", (364, 300)),
)


def sample_disturbances(seed, mass_kg):
    rng = random.Random(seed)
    timing_rng = random.Random(f"{seed}:push_timing")
    heading = rng.uniform(0.0, math.tau)
    sector = math.tau / len(PUSH_START_WINDOWS_S)
    # Sample one heading per sector, then shuffle the order to avoid all
    # pushes sending the bin to the same side of the table.
    headings = [heading + i * sector + rng.uniform(-0.2, 0.2) * sector
                for i in range(len(PUSH_START_WINDOWS_S))]
    rng.shuffle(headings)
    yaw_sign = rng.choice((-1, 1))
    pushes = []
    for i, (window, direction) in enumerate(zip(PUSH_START_WINDOWS_S, headings)):
        start = timing_rng.uniform(*window)
        duration = timing_rng.uniform(*PUSH_DURATION_RANGE_S)
        magnitude = mass_kg * 9.81 * rng.uniform(1.15, 1.45)
        torque = yaw_sign * (-1) ** i * mass_kg * rng.uniform(0.55, 0.90)
        pushes.append({
            "start_s": start, "duration_s": duration, "heading_deg": math.degrees(direction) % 360,
            "force_n": [magnitude * math.cos(direction), magnitude * math.sin(direction), 0.0],
            "torque_nm": [0.0, 0.0, torque], "steps_applied": 0,
        })
    return pushes


def pose_matrix(position, quaternion):
    from pxr import Gf

    return Gf.Matrix4d(Gf.Rotation(Gf.Quatd(*map(float, quaternion))),
                       Gf.Vec3d(*map(float, position)))


def bin_obstacle_centers(stage, paths):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    # The base launcher registered world-aligned bounds. Save their initial
    # centers so the same boxes can move and turn with the rigid bin.
    return [cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange().GetMidpoint()
            for path in paths]


async def capture_video(output, clock):
    import numpy as np
    import omni.kit.app
    import omni.replicator.core as rep

    with ExitStack() as stack:
        images = stack.enter_context((output / "camera_frames.rgb").open("wb"))
        timestamps = stack.enter_context((output / "camera_times.jsonl").open("w"))
        annotators = []
        for name, path, resolution in CAMERAS:
            product = rep.create.render_product(path, resolution, name=f"disturbed_{name}")
            stack.callback(product.destroy)
            annotator = rep.annotators.get("rgb")
            annotator.attach(product)
            stack.callback(annotator.detach)
            annotators.append(annotator)
        app = omni.kit.app.get_app()
        last_time = -math.inf
        while True:
            await app.next_update_async()
            sim_time = clock["time"]
            if sim_time is None or sim_time < last_time + 1 / VIDEO_FPS - 1e-6:
                continue
            frames = [np.asarray(annotator.get_data()).copy() for annotator in annotators]
            if not all(frame.ndim == 3 and frame.shape[:2] == size[::-1] and frame.shape[2] >= 3
                       for frame, (_, _, size) in zip(frames, CAMERAS)):
                continue
            mosaic = np.concatenate([frame[..., :3] for frame in frames], axis=1)
            images.write(np.asarray(mosaic, dtype=np.uint8).tobytes())
            timestamps.write(json.dumps(sim_time) + "\n")
            last_time = sim_time


async def run_demo(output, seed, save_video, sequence, follow_goals, helper, articulation,
                   base_link, binding, goals, stage_is_current, *, capture_observations=None):
    import numpy as np
    import omni.usd
    import warp as wp
    from isaacsim.core.experimental.prims import RigidPrim

    stage = omni.usd.get_context().get_stage()
    body = RigidPrim(BIN_PATH)
    mass = float(body.get_masses().numpy().reshape(-1)[0])
    pushes = sample_disturbances(seed, mass)
    tool_joints = [name for robot, _, _ in goals for name in robot.controlled_joint_names]
    joint_names = tool_joints + ["idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1"]
    joint_ids = articulation.get_dof_indices(joint_names)
    world = binding.get_world_interface()
    clock = {"time": None}
    hold_start = None
    reference_bin = None
    reference_centers = None
    finished = False
    result = {"seed": seed, "success": False, "joint_names": joint_names, "mass_kg": mass,
              "pushes": pushes, "video_requested": save_video,
              "camera_order": [name for name, _, _ in CAMERAS]}

    def step(elapsed, dt):
        nonlocal reference_bin, reference_centers, hold_start, finished
        clock["time"] = elapsed
        for task in recordings:
            if task.done():
                task.result()
        positions, orientations = body.get_world_poses()
        xyz, quat = positions.numpy().reshape(3), orientations.numpy().reshape(4)
        push_index = -1
        force = torque = [0.0, 0.0, 0.0]
        if sequence.phase == "approach" and elapsed >= pushes[0]["start_s"]:
            from pxr import Gf

            current = pose_matrix(xyz, quat)
            if reference_bin is None:
                reference_bin = current.GetInverse()
                reference_centers = bin_obstacle_centers(stage, sequence.bin_obstacles)
            delta = reference_bin * current
            rotation = delta.ExtractRotationQuat()
            centers = [tuple(delta.Transform(center)) for center in reference_centers]
            quat_wxyz = [rotation.GetReal(), *rotation.GetImaginary()]
            world.update_obstacle_transforms(sequence.bin_obstacles, (
                wp.array(centers, dtype=wp.float32),
                wp.array([quat_wxyz] * len(centers), dtype=wp.float32),
            ))
            for i, push in enumerate(pushes):
                if push["start_s"] <= elapsed < push["start_s"] + push["duration_s"]:
                    push_index = i
                    force, torque = push["force_n"], push["torque_nm"]
                    body.apply_forces_and_torques_at_pos(forces=[force], torques=[torque], local_frame=False)
                    if not push["steps_applied"]:
                        helper._follow_status = (f'Push {i + 1}/{len(pushes)} at {elapsed:.2f} s '
                                                 f'for {push["duration_s"]:.2f} s, heading {push["heading_deg"]:.0f}°, '
                                                 f'yaw torque {torque[2]:+.2f} N·m.')
                    push["steps_applied"] += 1
                    break

        # Samples describe the measured state and the existing drive target
        # at the start of this physics step, before writing the next targets.
        trace.write(json.dumps({
            "timestamp": elapsed, "phase": sequence.phase, "bin_pose": [*xyz.tolist(), *quat.tolist()],
            "joint_position": articulation.get_dof_positions(dof_indices=joint_ids).numpy().reshape(-1).tolist(),
            "joint_target": articulation.get_dof_position_targets(dof_indices=joint_ids).numpy().reshape(-1).tolist(),
            "contact_force_n": sequence.contacts.force_per_hand(dt).tolist(),
            "external_force_n": force, "external_torque_nm": torque, "push_index": push_index,
        }, allow_nan=False) + "\n")
        targets = sequence.step(elapsed, dt)
        if sequence.phase == "hold":
            if hold_start is None:
                hold_start = elapsed
            finished = elapsed - hold_start >= HOLD_S
        return targets

    def is_running():
        return not finished and stage_is_current()

    recordings = []
    if save_video:
        recordings.append(asyncio.create_task(capture_video(output, clock)))
    if capture_observations is not None:
        recordings.append(asyncio.create_task(capture_observations(output, clock, seed)))
    try:
        with (output / "samples.jsonl").open("w") as trace:
            await follow_goals(helper, articulation, base_link, binding, goals, True, is_running,
                               target_pose=sequence.target_pose, extra_targets=step)
        result["success"] = finished and all(push["steps_applied"] for push in pushes)
        if result["success"]:
            helper._follow_status = "Recorded the disturbed lift and hold."
        else:
            result["error"] = "Stopped before a complete disturbed lift and hold."
    except BaseException as error:
        result["error"] = str(error) or type(error).__name__
        raise
    finally:
        for task in recordings:
            task.cancel()
        if recordings:
            await asyncio.gather(*recordings, return_exceptions=True)
        result["push_steps"] = sum(push["steps_applied"] for push in pushes)
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def export_recording(output):
    import h5py
    import numpy as np

    trace = output / "samples.jsonl"
    rows = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    if not rows:
        raise RuntimeError("No physics samples were recorded.")
    result = json.loads((output / "result.json").read_text())
    times = output / "camera_times.jsonl"
    video_times = np.array([json.loads(line) for line in times.read_text().splitlines()]) if times.exists() else []
    with h5py.File(output / "demo.hdf5", "x") as data:
        data.attrs.update(success=result["success"], seed=result["seed"], quaternion_order="wxyz",
                          action_timing="target active at measurement, before next physics command")
        strings = h5py.string_dtype()
        data.create_dataset("joint_names", data=result["joint_names"], dtype=strings)
        data.create_dataset("phase", data=[row["phase"] for row in rows], dtype=strings)
        for path, key in (
            ("timestamp", "timestamp"), ("state/joint/position", "joint_position"),
            ("action/joint_position_target", "joint_target"), ("state/bin/pose", "bin_pose"),
            ("state/hand_bin_contact_force", "contact_force_n"),
            ("disturbance/force_n", "external_force_n"), ("disturbance/torque_nm", "external_torque_nm"),
        ):
            data.create_dataset(path, data=np.array([row[key] for row in rows]), compression="gzip")
        if "push_index" in rows[0]:
            data.create_dataset("disturbance/push_index", data=[row["push_index"] for row in rows])
        if len(video_times):
            data.create_dataset("video/captured_sim_time", data=video_times)
    if result["video_requested"]:
        if not len(video_times):
            raise RuntimeError("The three camera render products returned no complete frames.")
        export_video(output, video_times)


def export_video(output, times):
    import av
    import numpy as np

    width, height = sum(size[0] for _, _, size in CAMERAS), CAMERAS[0][2][1]
    raw = output / "camera_frames.rgb"
    frames = np.memmap(raw, dtype=np.uint8, mode="r", shape=(len(times), height, width, 3))
    video_times = np.arange(times[0], times[-1] + 0.5 / VIDEO_FPS, 1 / VIDEO_FPS)
    indices = np.searchsorted(times, video_times + 1e-6, side="right") - 1
    pending = output / "three_cameras.partial.mp4"
    with av.open(str(pending), mode="w") as container:
        stream = container.add_stream("libx264", rate=VIDEO_FPS, options={"crf": "21"})
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for index in indices:
            frame = av.VideoFrame.from_ndarray(frames[index], format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    pending.replace(output / "three_cameras.mp4")
    del frames
    raw.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-pose", action="store_true")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    episode = args.episode.resolve()
    destination = scene_path(episode)
    if not destination.is_file():
        parser.error("Prepare this episode with run_cumotion_grasp_lift.py --prepare first.")
    output = (args.output or ROOT / "outputs/disturbed_grasp_lift" /
              f"{episode.name}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(CUMOTION))
    from run_g2_left_arm import send_code
    from run_g2_wall_plan import wait_for_follow

    print(f"Recording in {output}", flush=True)
    print(send_code(f"""
import runpy
from pathlib import Path
from functools import partial
import sys
sys.path.insert(0, {str(ROOT)!r})
scope = runpy.run_path({str(Path(__file__).resolve())!r})
runner = partial(scope["run_demo"], Path({str(output)!r}), {args.seed!r}, {args.save_video!r})
scope["start_in_isaac"](Path({str(episode)!r}), Path({str(destination)!r}),
                        start_pose={args.start_pose!r}, sequence_runner=runner)
"""), end="", flush=True)
    try:
        wait_for_follow(send_code, "Disturbed lift running. Press Ctrl+C to stop.")
    finally:
        trace = output / "samples.jsonl"
        for _ in range(20):
            if not trace.exists() or (output / "result.json").is_file():
                break
            time.sleep(0.1)
        if (output / "result.json").is_file() and trace.exists() and trace.stat().st_size:
            python = ROOT.parent / "g2_dp3_training/.venv/bin/python"
            subprocess.run([str(python), "-c",
                            "from pathlib import Path; import sys; "
                            "from run_disturbed_grasp_lift import export_recording; "
                            "export_recording(Path(sys.argv[1]))", str(output)], cwd=ROOT, check=True)
            print(f"Saved recording in {output}", flush=True)


if __name__ == "__main__":
    main()
