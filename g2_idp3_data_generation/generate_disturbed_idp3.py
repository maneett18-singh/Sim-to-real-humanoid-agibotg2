"""Batch collect disturbed lifts and export a head-only iDP3 fine-tuning dataset."""

import argparse
import asyncio
from contextlib import contextmanager
from functools import partial
import json
from math import ceil
from pathlib import Path
import os
import secrets
import socket
import subprocess
import sys
import time

from run_cumotion_grasp_lift import CUMOTION, ROOT, scene_path, start_in_isaac
from run_disturbed_grasp_lift import CAMERAS, export_recording, run_demo


FPS = 30
HEAD = CAMERAS[0][1]
TRAINING = ROOT.parent / "g2_idp3_training"
DEFAULT_EPISODE = ROOT / "datasets/grouped_100/episodes/episode_000000"
SIM_IMAGE = "geniesim-autocollect-isaac6:accessible"


@contextmanager
def headless_simulator(output, stage):
    from run_g2_left_arm import send_code

    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    token = secrets.token_urlsafe(24)
    container = f"g2-idp3-disturbed-{os.getpid()}"
    home = output / "kit_home"
    home.mkdir(exist_ok=True)
    settings = "/exts/isaacsim.code_editor.python_server"
    command = [
        "docker", "run", "--rm", "--name", container, "--gpus", "all", "--network", "host",
        "--shm-size", "2g", "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=Y", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
        "-v", f"{home}:/home/administrator:rw", "-v", f"{ROOT.parent}:{ROOT.parent}:ro",
        "-v", f"{output}:{output}:rw", "--entrypoint", "/isaac-sim/isaac-sim.sh", SIM_IMAGE,
        "--no-window", "--no-ros-env", "--portable", "--portable-root", str(home),
        "--enable", "isaacsim.code_editor.python_server",
        "--enable", "isaacsim.robot_motion.cumotion",
        "--enable", "isaacsim.sensors.camera",
        f"--{settings}/host=127.0.0.1", f"--{settings}/port={port}",
        f"--{settings}/require_auth=true", f"--{settings}/auth_token={token}",
        "--/app/asyncRendering=false", "--/omni/replicator/asyncRendering=false",
        "--/app/player/useFixedTimeStepping=true", "--/app/runLoops/main/rateLimitFrequency=60",
        "--/app/runLoops/main/rateLimitEnabled=true",
        "--/persistent/omni/replicator/captureOnPlay=true",
        "--/physics/cooking/ujitsoCollisionCooking=false",
    ]
    log_path = output / "isaac_sim.log"
    with log_path.open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            rpc = partial(send_code, port=port, token=token)
            print(f"Starting headless Isaac Sim. Log: {log_path}", flush=True)
            for _ in range(150):
                if process.poll() is not None:
                    raise RuntimeError(f"Headless Isaac Sim exited during startup. See {log_path}.")
                try:
                    if rpc("print('ready')").strip() == "ready":
                        break
                except SystemExit as error:
                    if "not listening" not in str(error):
                        raise
                time.sleep(2)
            else:
                raise TimeoutError(f"Headless Isaac Sim did not start. See {log_path}.")
            rpc(f"""
import asyncio, omni.usd
idp3_open_stage = asyncio.ensure_future(omni.usd.get_context().open_stage_async({str(stage)!r}))
""")
            opened = """
import omni.usd
if idp3_open_stage.done():
    okay, reason = idp3_open_stage.result()
    if not okay:
        raise RuntimeError(reason)
    print(omni.usd.get_context().get_stage().GetRootLayer().realPath)
"""
            for _ in range(90):
                if rpc(opened).strip() == str(stage):
                    break
                time.sleep(1)
            else:
                raise TimeoutError(f"Headless Isaac Sim could not open {stage}. See {log_path}.")
            yield rpc
        finally:
            if process.poll() is None:
                subprocess.run(["docker", "stop", "--time", "10", container], capture_output=True)
                process.wait(timeout=20)


async def capture_head(config, output, clock, seed):
    import numpy as np
    import omni.kit.app
    import omni.usd
    from isaacsim.sensors.camera import Camera
    from pxr import UsdGeom
    from point_cloud import sample_points

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(HEAD)
    if not prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"Missing head camera {HEAD}")
    # Read each rendered frame, then select 30 Hz slots against the physics clock.
    # Kit may temporarily render at a rate that does not divide 30 Hz.
    camera = Camera(prim_path=HEAD, name="idp3_disturbed_head", resolution=(640, 400))
    try:
        camera.initialize(attach_rgb_annotator=False)
        camera.add_pointcloud_to_frame(include_unlabelled=True)
        app = omni.kit.app.get_app()
        rng = np.random.RandomState(seed % 2**32)
        last_render_time = last_slot = -1
        with (output / "head_points.f32").open("wb") as points_file, (output / "head_samples.jsonl").open("w") as meta:
            while True:
                await app.next_update_async()
                now = clock["time"]
                if now is None:
                    continue
                slot = round(now * FPS)
                # Kit 110 returns a metadata dictionary for rendering_frame.
                render_time = camera.get_current_frame().get("rendering_time", 0)
                if slot <= last_slot or render_time <= last_render_time:
                    continue
                world = np.asarray(camera.get_pointcloud(world_frame=True), dtype=np.float32)
                if world.ndim != 2 or world.shape[1] != 3 or not len(world):
                    if now > 0.5 and last_slot < 0:
                        raise RuntimeError("No native head point clouds received during pre-grasp.")
                    continue
                pose = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
                inverse = np.asarray(pose.GetInverse(), dtype=np.float64).T
                optical = (world @ inverse[:3, :3].T + inverse[:3, 3]) * [1, -1, -1]
                points = sample_points(optical, config, rng)
                points_file.write(points.tobytes())
                rotation = pose.ExtractRotationQuat()
                meta.write(json.dumps([now, *pose.ExtractTranslation(), rotation.GetReal(),
                                       *rotation.GetImaginary()]) + "\n")
                last_render_time, last_slot = render_time, slot
    finally:
        camera.destroy()


async def record_attempt(episode, stage_file, output, seed, video, config):
    import omni.kit.app
    import omni.timeline
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    if stage is None or stage.GetRootLayer().realPath != str(stage_file):
        raise RuntimeError(f"Open {stage_file} in Isaac Sim first.")
    helper = sys.modules.get("g2_planner_template")
    for name in ("_follow_task", "_playback_task"):
        task = getattr(helper, name, None)
        if task is not None and not task.done():
            raise RuntimeError("A different G2 motion is already running.")
    timeline = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    timeline.stop()
    # The prepared demo USD has no animation range. Author one in this
    # headless process so rendered sensor timestamps advance with physics.
    stage.SetTimeCodesPerSecond(60)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(60 * 120)
    for _ in range(4):
        await app.next_update_async()
    timeline.play()
    for _ in range(8):
        await app.next_update_async()
    start_in_isaac(episode, stage_file, sequence_runner=partial(
        run_demo, output, seed, video, capture_observations=partial(capture_head, config),
    ))
    await sys.modules["g2_planner_template"]._follow_task


def nearest_indices(times, grid):
    import numpy as np

    right = np.searchsorted(times, grid).clip(1, len(times) - 1)
    left = right - 1
    return np.where(abs(times[left] - grid) <= abs(times[right] - grid), left, right)


def package_episode(folder, episode, point_config):
    import h5py
    import numpy as np

    result = json.loads((folder / "result.json").read_text())
    if not result["success"]:
        raise ValueError(result.get("error", "The lift failed"))
    rows = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()]
    camera = np.array([json.loads(line) for line in (folder / "head_samples.jsonl").read_text().splitlines()])
    if camera.ndim != 2 or len(camera) < FPS or not np.isfinite(camera).all():
        raise ValueError("Incomplete head-camera recording")
    physics_times = np.array([row["timestamp"] for row in rows])
    camera_times = camera[:, 0]
    if not (np.all(np.diff(physics_times) > 0) and np.all(np.diff(camera_times) > 0)):
        raise ValueError("Non-monotonic physics or camera timestamps")
    if camera_times[0] > physics_times[0] + 0.25 or camera_times[-1] < physics_times[-1] - 0.15:
        raise ValueError("Head point clouds do not cover the full approach and hold")
    grid = np.arange(ceil(camera_times[0] * FPS - 1e-5), int(camera_times[-1] * FPS + 1e-5) + 1) / FPS
    state_rows = nearest_indices(physics_times, grid)
    cloud_rows = nearest_indices(camera_times, grid)
    alignment = abs(camera_times[cloud_rows] - grid)
    if max(alignment) > 1 / FPS + 1e-5 or max(abs(physics_times[state_rows] - grid)) > 1 / (2 * FPS):
        raise ValueError("Head capture or physics lost more than one 30 Hz frame")
    count = point_config["num_points"]
    points = np.fromfile(folder / "head_points.f32", dtype=np.float32).reshape(-1, count, 3)
    if len(points) != len(camera) or not np.isfinite(points).all() or not np.all(np.any(points, axis=(1, 2))):
        raise ValueError("Head point arrays are missing, empty, or invalid")
    joints = result["joint_names"]
    arms = [f"idx{prefix}{i}_arm_{side}_joint{i}" for prefix, side in ((2, "l"), (6, "r")) for i in range(1, 8)]
    arm_ids = [joints.index(name) for name in arms]
    grip_ids = [joints.index(name) for name in ("idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1")]
    state = np.array([rows[i]["joint_position"] for i in state_rows], dtype=np.float32)
    target = np.array([rows[i]["joint_target"] for i in state_rows], dtype=np.float32)
    text = h5py.string_dtype()
    # Export adds the same next-frame command offset as the original dataset.
    with h5py.File(folder / "motion.hdf5", "x") as motion:
        motion.create_dataset("joint_names", data=joints, dtype=text)
        motion.create_dataset("arm_joint_names", data=arms, dtype=text)
        motion.create_dataset("timestamp", data=grid - grid[0])
        motion.create_dataset("source_sim_timestamp", data=physics_times[state_rows])
        motion.create_dataset("state/joint/position", data=state)
        motion.create_dataset("action/arm_position", data=target[:, arm_ids])
        motion.create_dataset("action/gripper_velocity", data=np.where(target[:, grip_ids] > 0.375, 40., -5.))
        motion.create_dataset("state/camera/head/pose", data=camera[cloud_rows, 1:])
        motion.create_dataset("phase", data=[rows[i]["phase"] for i in state_rows], dtype=text)
    with h5py.File(folder / "episode.hdf5", "x") as data, h5py.File(folder / "motion.hdf5") as motion:
        data.attrs.update(success=True, complete=True, fps=FPS, point_cloud_frame="camera_optical")
        for key in motion:
            motion.copy(key, data)
        data.create_dataset("observation/point_cloud", data=points[cloud_rows], compression="lzf")
        data["observation/point_cloud_clean"] = data["observation/point_cloud"]
        data.create_dataset("head_render_sim_timestamp", data=camera_times[cloud_rows])
    sample = json.loads((episode / "sample.json").read_text())
    sample.update(seed=result["seed"], scenario_id="disturbed_rmpflow", pushes=result["pushes"],
                  capture_max_grid_error_s=float(max(alignment)))
    (folder / "sample.json").write_text(json.dumps(sample, indent=2) + "\n")
    (folder / "head_points.f32").unlink()
    return len(grid)


def launch_attempt(send_code, episode, stage, folder, seed, video, config):
    send_code(f"""
import asyncio, runpy, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT)!r})
if "idp3_disturbed_task" in locals() and not idp3_disturbed_task.done():
    raise RuntimeError("A disturbed collection attempt is already running.")
idp3_batch = runpy.run_path({str(Path(__file__).resolve())!r})
idp3_disturbed_task = asyncio.ensure_future(idp3_batch["record_attempt"](
    Path({str(episode)!r}), Path({str(stage)!r}), Path({str(folder)!r}), {seed!r}, {video!r}, {config!r},
))
""")
    status_check = """
import json, sys
if idp3_disturbed_task.done():
    if idp3_disturbed_task.cancelled():
        print(json.dumps(["failed", "Cancelled"]))
    else:
        error = idp3_disturbed_task.exception()
        if isinstance(error, (ImportError, PermissionError, AttributeError)):
            print(json.dumps(["fatal", f"{type(error).__name__}: {error}"]))
        else:
            print(json.dumps(["failed", str(error)] if error else ["done", ""]))
else:
    helper = sys.modules.get("g2_planner_template")
    print(json.dumps(["running", getattr(helper, "_follow_status", "Preparing")]))
"""
    last = ""
    try:
        for _ in range(360):
            status, details = json.loads(send_code(status_check))
            if status == "fatal":
                raise SystemExit(f"Isaac Sim setup failed: {details}")
            if status == "failed":
                raise RuntimeError(details)
            if status == "done":
                return
            if details != last:
                print(f"  {details}", flush=True)
                last = details
            time.sleep(1)
        raise TimeoutError("Isaac Sim did not finish this attempt within six minutes")
    except (TimeoutError, KeyboardInterrupt):
        send_code("idp3_disturbed_task.cancel()")
        raise


def collect(send_code, episode, stage, output, manifest, args, point_config):
    from configuration import save_json

    ready = send_code(f"""
import os
print(int(os.access({str(output)!r}, os.W_OK)))
""").strip()
    if ready != "1":
        raise SystemExit(f"The headless container cannot write to {output}.")
    existing = [int(p.name.split("_")[-1]) for p in (output / "attempts").glob("attempt_*")]
    first = max(existing, default=-1) + 1
    for index in range(first, first + args.num_datasample * 5):
        if len(manifest["episodes"]) == args.num_datasample:
            break
        folder = output / "attempts" / f"attempt_{index:04d}"
        folder.mkdir(parents=True)
        seed = args.seed + index
        print(f"Attempt {index + 1}, seed {seed}, accepted {len(manifest['episodes'])}/{args.num_datasample}", flush=True)
        try:
            launch_attempt(send_code, episode, stage, folder, seed, args.video, point_config)
            frames = package_episode(folder, episode, point_config)
            export_recording(folder)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            manifest["attempts"].append({"seed": seed, "status": "rejected", "error": str(error)})
            print(f"  Rejected: {error}", flush=True)
        else:
            manifest["episodes"].append(str(folder.relative_to(output)))
            manifest["attempts"].append({"seed": seed, "status": "accepted", "frames": frames})
            print(f"  Accepted {len(manifest['episodes'])}/{args.num_datasample}", flush=True)
        save_json(output / "manifest.json", manifest)


def main():
    import yaml
    from configuration import save_json
    from export import export_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-datasample", type=int, default=10)
    parser.add_argument("--video", action="store_true", help="Save a three-camera MP4 for each accepted lift")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--episode", type=Path, default=DEFAULT_EPISODE)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/disturbed_grasp_lift/idp3_finetune")
    parser.add_argument("--resume", action="store_true", help="Keep accepted samples and continue trying new seeds")
    args = parser.parse_args()
    if args.num_datasample < 1 or args.seed < 0:
        parser.error("Use a positive sample count and a nonnegative seed")
    episode, output = args.episode.resolve(), args.output.resolve()
    stage = scene_path(episode)
    if not stage.is_file():
        parser.error(f"Prepare the cuMotion scene first: {stage}")
    sys.path.insert(0, str(CUMOTION))
    manifest_path = output / "manifest.json"
    settings = {"count": args.num_datasample, "seed": args.seed, "episode": str(episode), "video": args.video}
    if args.resume:
        manifest = json.loads(manifest_path.read_text())
        if manifest["settings"] != settings:
            parser.error("Resume with the same count, seed, scene and video option")
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest = {"settings": settings, "attempts": [], "episodes": []}
        save_json(manifest_path, manifest)
    cfg = yaml.safe_load((TRAINING / "config_grouped_97.yaml").read_text())
    if len(manifest["episodes"]) < args.num_datasample:
        with headless_simulator(output, stage) as send_code:
            collect(send_code, episode, stage, output, manifest, args, cfg["point_cloud"])
    if len(manifest["episodes"]) != args.num_datasample:
        raise SystemExit(f"Collected {len(manifest['episodes'])}/{args.num_datasample} successes. Check {manifest_path}.")
    cfg["data"].update(output=str(output / "dataset.zarr"), num_episodes=args.num_datasample, validation_episodes=[])
    cfg["training"].update(learning_rate=1e-5, batch_size=16, max_steps=1000, warmup_steps=50, save_every_steps=250)
    save_json(output / "config.json", cfg)
    export_dataset(output, manifest["episodes"])
    (output / "finetune.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Dataset: {output / 'dataset.zarr'}\nFine-tuning config: {output / 'finetune.yaml'}", flush=True)


if __name__ == "__main__":
    main()
