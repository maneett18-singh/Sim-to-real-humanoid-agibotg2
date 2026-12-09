"""Run the G2 policy in live headless Isaac Sim and record its observations."""

import argparse
from collections import deque
from contextlib import ExitStack
import io
import json
from multiprocessing.connection import Client
from pathlib import Path
import sys
import time
import tomllib

import numpy as np

from pi05_policy import RGB_KEYS
from record_lift import BIN, CONTROLLER, FPS, HOLD_S, JOINTS, measure_hold


def rollout(sim, episode, scene, seed, args):
    import carb.settings
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from PIL import Image
    from pxr import PhysxSchema, UsdGeom, UsdRender

    from both_arm_follow import GRIPPER_OPEN_RAD
    from both_arm_grasp_lift import BinContacts, read_pose
    from domain_randomization.visual_domain_randomization import augment_rgb

    settings = json.loads(scene.with_name("randomization.json").read_text())
    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Could not open {scene}")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    for _ in range(8):
        sim.update()
    physics = stage.GetPrimAtPath("/World/PhysicsScene")
    PhysxSchema.PhysxSceneAPI.Apply(physics).CreateTimeStepsPerSecondAttr().Set(2 * FPS)
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    SimulationManager.enable_fabric(False)
    rep.orchestrator.set_capture_on_play(False)
    bin_prim = stage.GetPrimAtPath(BIN)
    captures = {}

    with ExitStack() as cleanup:
        contacts = cleanup.enter_context(BinContacts(stage, bin_prim))
        SimulationManager.initialize_physics()
        cleanup.callback(SimulationManager.invalidate_physics)
        SimulationManager.step()
        robot = Articulation("/genie")
        bin_body = RigidPrim(BIN)
        if not robot.is_physics_tensor_entity_valid():
            raise RuntimeError("The live G2 articulation did not initialize.")
        indices = robot.get_dof_indices(list(JOINTS))
        low, high = (value.numpy().reshape(-1) for value in robot.get_dof_limits(dof_indices=indices))
        # Match the generated scene's authored starting pose and open grippers.
        joint_targets = [np.deg2rad(stage.GetAttributeAtPath(
            f"/genie/joints/{name}.drive:angular:physics:targetPosition").Get()) for name in JOINTS]
        joint_targets[-2:] = [GRIPPER_OPEN_RAD] * 2
        initial = np.asarray(joint_targets, dtype=np.float32)
        robot.set_dof_positions(initial, dof_indices=indices)
        robot.set_dof_velocities(np.zeros_like(initial), dof_indices=indices)
        robot.set_dof_position_targets(initial, dof_indices=indices)
        SimulationManager.step(steps=2 * FPS)
        initial_bin_z = read_pose(bin_body)[0][2]
        previous_arm = initial[:14].copy()

        for key in RGB_KEYS:
            spec = UsdRender.Product.Get(stage, f"/Render/G2RGB/{key}")
            camera, = spec.GetCameraRel().GetTargets()
            width, height = (value // 2 for value in spec.GetResolutionAttr().Get())
            product = rep.create.render_product(str(camera), (width, height), name=f"Policy_{key}")
            cleanup.callback(product.destroy)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            cleanup.callback(annotator.detach, product)
            folder = args.socket.parent / settings["scenario"] / episode.name / key
            folder.mkdir(parents=True)
            captures[key] = (annotator, (height, width), folder)

        def capture():
            # Physics advances explicitly between actions. Rendering reads the
            # same paused state as the joint and contact observations.
            rep.orchestrator.step(delta_time=0.0, pause_timeline=True, rt_subframes=1)
            return {key: np.asarray(annotator.get_data()) for key, (annotator, _, _) in captures.items()}

        for _ in range(12):
            images = capture()
            if all(image.ndim == 3 and image.shape[:2] == captures[key][1]
                   and image.shape[2] >= 3 and np.ptp(image[..., :3]) > 2
                   for key, image in images.items()):
                break
        else:
            raise RuntimeError("RGB products did not return valid images during warm-up.")

        client = None if args.smoke_test else cleanup.enter_context(Client(str(args.socket), family="AF_UNIX"))
        rows = {key: [] for key in ("state", "action", "raw_action", "bin_pose", "contact_n", "lift_m")}
        actions = deque()
        seconds_per_query = []
        stop_reason = "time_limit"
        start_time = SimulationManager.get_simulation_time()
        for frame in range(round(args.seconds * FPS)):
            if frame:
                SimulationManager.step(steps=2)
                images = capture()
            sim_time = SimulationManager.get_simulation_time() - start_time
            if not np.isclose(sim_time, frame / FPS, atol=1e-4):
                raise RuntimeError(f"Expected {frame / FPS:.4f}s at frame {frame}, got {sim_time:.4f}s.")
            state = robot.get_dof_positions(dof_indices=indices).numpy().reshape(-1).copy()
            state[-2:] = np.clip(state[-2:] / GRIPPER_OPEN_RAD, 0, 1)
            bin_pos, bin_quat = read_pose(bin_body)
            usd_pos = UsdGeom.XformCache().GetLocalToWorldTransform(bin_prim).ExtractTranslation()
            if not np.allclose(usd_pos, bin_pos, atol=2e-4):
                raise RuntimeError("Rendered USD bin pose differs from the measured physics pose.")
            pose = np.r_[bin_pos, bin_quat]
            contact = contacts.force_per_hand(1 / (2 * FPS))
            lift = float(bin_pos[2] - initial_bin_z)
            tilt = measure_hold(pose[None, :])["hold_max_tilt_deg"]
            rgb = {}
            for key, image in images.items():
                folder = captures[key][2]
                if image.dtype != np.uint8 or image.shape[:2] != captures[key][1]:
                    raise RuntimeError(f"Invalid frame from {key} at index {frame}.")
                rgb[key] = augment_rgb(image[..., :3], settings, key, frame)
                Image.fromarray(rgb[key]).save(folder / f"{frame:06}.jpg", quality=94)

            if client is None:
                raw = np.r_[initial[:14], [1., 1.]]
            else:
                if not actions:
                    payload = io.BytesIO()
                    np.savez(payload, state=state, seed=seed, **rgb)
                    client.send_bytes(payload.getvalue())
                    if not client.poll(180):
                        raise TimeoutError("Timed out waiting for a pi05 action chunk.")
                    prediction = json.loads(client.recv_bytes())
                    if "error" in prediction:
                        raise RuntimeError(prediction["error"])
                    actions.extend(prediction["action"])
                    seconds_per_query.append(prediction["seconds"])
                raw = np.asarray(actions.popleft(), dtype=np.float32)

            command = raw.copy()
            command[:14] = np.clip(command[:14], previous_arm - args.arm_step_rad,
                                   previous_arm + args.arm_step_rad)
            command[:14] = np.clip(command[:14], low[:14], high[:14])
            command[-2:] = np.clip(command[-2:], 0, 1)
            previous_arm = command[:14].copy()
            drives = command.copy()
            drives[-2:] *= GRIPPER_OPEN_RAD
            robot.set_dof_position_targets(drives.astype(np.float32), dof_indices=indices)

            for key, row in zip(rows, (state, command, raw, pose, contact, lift), strict=True):
                rows[key].append(row)
            if frame % FPS == 0:
                print(f"{episode.name} frame {frame}: lift {100 * lift:.1f} cm, tilt {tilt:.1f}°", flush=True)
            if lift < -.15 or tilt > 45:
                stop_reason = "bin_fell_or_tipped"
                break

    data = {key: np.asarray(rows[key]) for key in rows}
    frames = len(data["lift_m"])
    np.savez_compressed(episode / "rollout.npz", **data, joint_names=JOINTS,
                        timestamp=np.arange(frames) / FPS, inference_seconds=seconds_per_query)
    end = slice(-round(HOLD_S * FPS), None)
    hold = measure_hold(data["bin_pose"][end])
    heights = data["lift_m"][end]
    fraction = (data["contact_n"][end] > .25).mean(axis=0)
    success = bool(not args.smoke_test and stop_reason == "time_limit" and len(heights) >= FPS
                   and heights.min() >= .19 and heights.max() <= .215
                   and hold["hold_height_drift_m"] < .005 and hold["hold_max_tilt_deg"] < 5
                   and np.all(fraction > .80))
    result = dict(success=success, frames=frames, fps=FPS, seed=seed, scenario=settings["scenario"],
                  stop_reason=stop_reason, maximum_lift_m=float(data["lift_m"].max()),
                  final_hold_mean_lift_m=float(heights.mean()), final_hold_contact_fraction=fraction.tolist(),
                  clipped_frames=int(np.count_nonzero(np.any(
                      abs(data["action"] - data["raw_action"]) > 1e-5, axis=1))),
                  smoke_test=args.smoke_test, policy_queries=len(seconds_per_query), **hold)
    (episode / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    request = json.loads((args.output / "request.json").read_text())
    args.seconds = request["seconds"]
    args.arm_step_rad = request["arm_step_rad"]

    from isaacsim import SimulationApp

    sim = SimulationApp({"headless": True, "extra_args": [
        "--/app/settings/persistent=false", "--/app/window/enabled=false",
        "--/app/asyncRendering=false", "--/omni/replicator/asyncRendering=false",
        "--/physics/cooking/ujitsoCollisionCooking=false",
    ]})
    try:
        from eval_scene import make_scene

        sys.path.insert(0, str(CONTROLLER))
        config = tomllib.loads((args.output / "dataset_randomization.toml").read_text())
        for kind in request["scenarios"]:
            for seed in request["seeds"]:
                episode = args.output / kind / f"seed_{seed}"
                base_scene = Path(request["scene"]) if "scene" in request else None
                scene = make_scene(kind, config, seed, episode / "scene", base_scene=base_scene)
                start = time.monotonic()
                rollout(sim, episode, scene, seed, args)
                print(f"{kind} seed {seed} finished in {time.monotonic() - start:.1f}s", flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
