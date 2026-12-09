"""Isaac Sim side of DP3 evaluation: measured observations -> policy -> physics.

Only initial reset restores recorded starting poses. Once the episode starts,
the robot receives DP3 joint/gripper commands and objects evolve under physics.
No expert actions, cuRobo plan, bin attachment, or trajectory replay is used.
"""
import argparse
import faulthandler
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--runtime", type=Path, required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--seconds", type=float, required=True)
args = parser.parse_args()
faulthandler.dump_traceback_later(90, repeat=True)
project = Path(__file__).resolve().parent
genie = args.source.parents[3]
sys.path.insert(0, str(args.runtime))
sys.path.insert(1, str(args.runtime/"vendor"))
# Resolve the legacy runtime namespace before Kit imports other extensions.
import common
from sim_compat import preload_ruckig
preload_ruckig()
os.chdir(args.runtime)
os.environ["LOG_DIR"] = str(args.output)

from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing",
                     "extra_args": ["--/persistent/rtx/modes/rt2/enabled=true"]})
app._carb_settings.set("/physics/cooking/ujitsoCollisionCooking", False)
app._carb_settings.set("/omni/replicator/asyncRendering", False)
app._carb_settings.set("/app/asyncRendering", False)
from isaacsim.core.utils import extensions
extensions.enable_extension("isaacsim.ros2.bridge")
saved_coverage = sys.modules.pop("coverage", None)
sys.modules["coverage"] = None
try:
    import numba
finally:
    sys.modules.pop("coverage", None)
    if saved_coverage is not None:
        sys.modules["coverage"] = saved_coverage
from common.warp_compat import add_warp_torch_namespace
add_warp_torch_namespace()
sys.path.insert(0, str(genie/"source/data_collection/synthetic_g2"))


def run():
    import cv2
    import h5py
    import numpy as np
    import omni.physx
    from isaacsim.core.utils.types import ArticulationAction
    from collect import Collector
    from geometry import parts_inside, transform
    from image_utils import resize_with_padding
    from sim_depth import make_point_cloud_sensor

    cfg = json.loads((args.output/"config.json").read_text())
    sample = json.loads((args.output/"sample.json").read_text())
    collector = Collector(args.output, cfg, sample, args.runtime, for_render=True)
    print("G2 articulation and cameras initialized", flush=True)
    world, robot = collector.world, collector.robot
    dp3_cfg=json.loads((args.output/'dp3_config.json').read_text())
    sensor=make_point_cloud_sensor(collector,dp3_cfg,args.output)
    (args.output/'point_cloud_calibration.json').write_text(json.dumps(sensor.metadata(),indent=2)+'\n')
    history_states=[];history_points=[]
    world.set_block_on_render(True)
    with h5py.File(args.source/"motion.hdf5", "r") as h:
        if h["joint_names"].asstr()[:].tolist() != collector.names:
            raise RuntimeError("Joint order differs from training")
        if h["part_names"].asstr()[:].tolist() != collector.part_names:
            raise RuntimeError("Part identifiers differ from source scene")
    initial = json.loads((args.output/"initial_state.json").read_text())
    novel_scene_path = args.output/'novel_scene.json'
    novel_scene = json.loads(novel_scene_path.read_text()) if novel_scene_path.exists() else None
    q0 = np.asarray(initial["joints"], dtype=np.float32)
    b0 = np.asarray(initial["bin_pose"], dtype=np.float32)
    p0 = np.asarray(initial["part_poses"], dtype=np.float32)
    # Initialization only. There are NO pose writes inside the policy loop.
    robot.set_joint_positions(q0)
    robot.set_joint_velocities(np.zeros(len(q0)))
    robot.apply_action(ArticulationAction(joint_positions=q0))
    collector.bin.set_world_poses(positions=b0[None, :3], orientations=b0[None, 3:])
    collector.bin.set_velocities(np.zeros((1, 6)))
    collector.parts.set_world_poses(positions=p0[:, :3], orientations=p0[:, 3:])
    collector.parts.set_velocities(np.zeros((len(p0), 6)))
    for right in [False, True]:
        robot.apply_action(collector.ctrl._get_gripper_action("open", right))
    if novel_scene:
        for _ in range(novel_scene['settle_physics_steps']):
            world.step(render=False)
    for _ in range(6):
        world.step(render=True)
    print("Initial camera warm-up complete", flush=True)
    start_bin = collector.bin_pose().copy()
    def contained(pose, parts):
        if not novel_scene:
            return parts_inside(pose,parts,collector.part_boundary,cfg['validation']['part_containment_tolerance_m'])
        inverse = np.linalg.inv(transform(pose[:3],pose[3:]))
        low,high = np.array(novel_scene['cavity_low_m']),np.array(novel_scene['cavity_high_m'])
        tolerance = cfg['validation']['part_containment_tolerance_m']
        for part in parts:
            points = (inverse@transform(part[:3],part[3:])@collector.part_boundary.T).T[:,:3]
            if not (np.all(points>=low-tolerance) and np.all(points<=high+tolerance)):
                return False
        return True
    initial_inside = contained(start_bin,collector.part_poses())
    if not initial_inside:
        raise RuntimeError('Parts are not inside the novel bin after physical settling')
    if novel_scene:
        (args.output/'settled_scene.json').write_text(json.dumps({
            'bin_pose':start_bin.tolist(),'part_poses':collector.part_poses().tolist(),
            'parts_inside':bool(initial_inside),'bin_linear_velocity':collector.bin.get_velocities().tolist()},indent=2)+'\n')
    gripper_indices = [collector.names.index(n) for n in
                       ["idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1"]]
    properties = robot.dof_properties
    low, high = properties["lower"][collector.arm_idx], properties["upper"][collector.arm_idx]
    last_target = q0[collector.arm_idx].copy()
    smoothing=dp3_cfg.get('control_smoothing')
    smoother=None
    if smoothing:
        from action_smoothing import ActionSmoother
        smoother=ActionSmoother(last_target,low,high,weight=smoothing['new_prediction_weight'],acceleration=smoothing['max_acceleration_rad_s2'])
    encoders = {}

    def encoder(name, width, height):
        return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
            "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output/f"{name}.mp4")],
            stdin=subprocess.PIPE)

    for name, camera in collector.cameras.items():
        width, height = camera.get_resolution()
        encoders[name] = encoder(name, width, height)
    encoders["preview"] = encoder("preview", 960, 350)
    rows = {key: [] for key in ["state", "point_cloud", "camera_pose", "action", "raw_action", "bin_pose", "part_pose", "contact", "lift", "tilt", "parts_inside"]}
    queue, clipping_count, queries, inference_total = [], 0, 0, 0.
    started = time.monotonic()
    try:
        for frame_index in range(round(args.seconds*30)):
            world.physics_sim_view.update_articulations_kinematic()
            omni.physx.get_physx_interface().update_transformations(True, True, False)
            world.render()
            joints = np.asarray(robot.get_joint_positions())
            state = np.r_[joints[collector.arm_idx], np.clip(joints[gripper_indices]/(np.pi/4), 0, 1)].astype(np.float32)
            cloud=sensor.read()
            history_states.append(state);history_points.append(cloud)
            while len(history_states)<dp3_cfg['policy']['observation_steps']:
                history_states.insert(0,state);history_points.insert(0,cloud)
            history_states=history_states[-dp3_cfg['policy']['observation_steps']:]
            history_points=history_points[-dp3_cfg['policy']['observation_steps']:]
            cameras = {}
            for name, camera in collector.cameras.items():
                rgba = camera.get_rgba()
                width, height = camera.get_resolution()
                if rgba is None or rgba.shape != (height, width, 4):
                    raise RuntimeError(f"Missing camera frame: {name}")
                rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
                if frame_index == 0 and np.std(rgb) < 1:
                    raise RuntimeError(f"Empty camera: {name}")
                encoders[name].stdin.write(rgb.tobytes())
                cameras[name] = resize_with_padding(rgb, (320, 320))
            if not queue:
                payload = io.BytesIO()
                np.savez_compressed(payload, state=np.asarray(history_states),point_cloud=np.asarray(history_points))
                request = urllib.request.Request(f"http://127.0.0.1:{args.port}/dp3", data=payload.getvalue(),
                    headers={"Content-Type": "application/octet-stream"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    prediction = json.load(response)
                queue = prediction["actions"]
                if smoother:smoother.add_prediction(frame_index,prediction['future_actions'])
                queries += 1
                inference_total += prediction["inference_seconds"]
            raw_action = np.asarray(queue.pop(0), dtype=np.float32)
            # Enforce joint bounds and a 0.06-rad/frame target slew limit. Record
            # BOTH raw model outputs and applied commands so clipping is visible.
            target = np.clip(raw_action[:14], low, high)
            target = np.clip(target, last_target-.06, last_target+.06)
            if smoother:target,_=smoother.apply(frame_index,raw_action)
            if np.max(np.abs(target-raw_action[:14])) > 1e-5:
                clipping_count += 1
            last_target = target.copy()
            robot.apply_action(ArticulationAction(joint_positions=target,
                joint_velocities=np.zeros(14), joint_indices=collector.arm_idx))
            for i, right in enumerate([False, True]):
                robot.apply_action(collector.ctrl._get_gripper_action("open" if raw_action[14+i] >= .5 else "close", right))
            pose = collector.bin_pose()
            part_poses = collector.part_poses()
            lift = float(pose[2]-start_bin[2])
            normal = transform(pose[:3], pose[3:])[:3, 2]
            tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1, 1))))
            inside = contained(pose,part_poses)
            contact = collector.contacts()
            for key, value in [("state", state), ('point_cloud',cloud), ('camera_pose',collector.camera_pose('head')), ("action", np.r_[target, raw_action[14:]]),
                ("raw_action", raw_action), ("bin_pose", pose), ("part_pose", part_poses),
                ("contact", contact), ("lift", lift), ("tilt", tilt), ("parts_inside", inside)]:
                rows[key].append(value)
            preview = np.zeros((350, 960, 3), dtype=np.uint8)
            for i, name in enumerate(["head", "wrist_left", "wrist_right"]):
                preview[30:, i*320:(i+1)*320] = cameras[name]
                cv2.putText(preview, name, (i*320+8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            cv2.putText(preview, f"DP3 {frame_index/30:.1f}s  lift {lift*100:.1f}cm", (8, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            encoders["preview"].stdin.write(preview.tobytes())
            if frame_index % 30 == 0:
                print(f"DP3 frame {frame_index}/{round(args.seconds*30)}: lift={lift:.3f}m tilt={tilt:.2f}deg contact={contact.tolist()} elapsed={time.monotonic()-started:.1f}s", flush=True)
            if pose[2] < start_bin[2]-.2 or tilt > 45:
                print("Stopping: bin fell or tilted excessively", flush=True)
                break
            for _ in range(2):
                world.step(render=False)
    finally:
        for process in encoders.values():
            process.stdin.close()
        for name, process in encoders.items():
            if process.wait(timeout=60):
                raise RuntimeError(f"Video encoding failed: {name}")
    arrays = {key: np.asarray(values) for key, values in rows.items()}
    arrays['timestamp']=np.arange(len(arrays['state']),dtype=np.float64)/30
    np.savez_compressed(args.output/"rollout.npz", **arrays)
    hold = arrays["lift"][-60:]
    contact_fraction = (arrays["contact"][-60:] > 1.).mean(0)
    success = bool(.19 <= hold.mean() <= .215 and np.ptp(hold) < .005
                   and arrays["tilt"][-60:].max() < 5 and arrays["parts_inside"].all()
                   and np.all(contact_fraction > .8))
    result = {"success": success, "frames": len(hold) if not len(arrays["lift"]) else len(arrays["lift"]),
              "maximum_lift_m": float(arrays["lift"].max()), "final_hold_mean_lift_m": float(hold.mean()),
              "final_hold_drift_m": float(np.ptp(hold)), "final_hold_max_tilt_deg": float(arrays["tilt"][-60:].max()),
              "parts_stayed_inside": bool(arrays["parts_inside"].all()),
              "final_contact_fraction": contact_fraction.tolist(), "clipped_command_frames": clipping_count,
              "policy_queries": queries, "average_inference_seconds": inference_total/queries,
              "wall_seconds": time.monotonic()-started, "controller": f"DP3 closed loop, 30Hz simulation time, replan every {dp3_cfg['policy']['action_steps']} frames",
              "renderer": str(app._carb_settings.get("/rtx/rendermode")),
              "scene_variant":'nvidia-klt' if novel_scene else 'original',
              "initial_parts_inside":bool(initial_inside)}
    result['control_smoothing']=smoothing
    (args.output/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)


try:
    run()
except BaseException as error:
    traceback.print_exc()
    (args.output/"failure.json").write_text(json.dumps({"error": str(error)}))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
app.close()
