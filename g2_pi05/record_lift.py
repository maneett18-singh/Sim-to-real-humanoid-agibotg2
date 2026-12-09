"""Record a simulated bimanual bin lift using the shared G2 cuMotion controller."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parent
CONTROLLER = ROOT.parent / "g2_cumotion"
BIN = "/World/Bin"
FPS = 30
LIFT_M = 0.20
HOLD_S = 1.0
TASK = "Lift the empty bin with both hands and hold it level."
ARMS = tuple(f"idx{prefix}{i}_arm_{side}_joint{i}"
             for prefix, side in ((2, "l"), (6, "r")) for i in range(1, 8))
GRIPPERS = ("idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1")
JOINTS = ARMS + GRIPPERS


def pose_matrix(position, quaternion):
    from pxr import Gf

    return Gf.Matrix4d(Gf.Rotation(Gf.Quatd(*map(float, quaternion))),
                       Gf.Vec3d(*map(float, position)))


def measure_hold(bin_poses):
    tilt = np.degrees(np.arccos(np.clip(1 - 2*np.sum(bin_poses[:, 4:6]**2, axis=1), -1, 1)))
    return {"hold_max_tilt_deg": float(tilt.max()),
            "hold_height_drift_m": float(np.ptp(bin_poses[:, 2]))}


def make_goals(stage, bin_pose, models, grasp_x=-0.06, grasp_span=0.2895, grasp_world_z=None):
    from isaacsim.core.experimental.prims import XformPrim
    from pxr import Gf, UsdGeom

    # The original CAD bin is turned 90 degrees in this scene. The known
    # working grasp is 3 cm below its 22 cm rim. Make both targets bin-local.
    bin_world = pose_matrix(*bin_pose)
    inverse_nominal_yaw = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), -90))
    pitch = Gf.Matrix4d(1).SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), -5))
    targets = []
    for (model, tool, _), sign, side in zip(models, (1, -1), ("left", "right"), strict=True):
        rotation = Gf.Matrix4d(0, -sign, 0, 0, -sign, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1)
        local = (rotation * pitch).SetTranslateOnly(Gf.Vec3d(grasp_x, sign * grasp_span, 0.19))
        local = local * inverse_nominal_yaw
        if grasp_world_z is not None:
            # Adjust the local vertical offset after settling, including a slight bin tilt.
            world_z = (local * bin_world).ExtractTranslation()[2]
            local_dz = (grasp_world_z - world_z) / bin_world.TransformDir(Gf.Vec3d.ZAxis())[2]
            local.SetTranslateOnly(local.ExtractTranslation() + Gf.Vec3d(0, 0, local_dz))
        path = f"{BIN}/pi05_{side}_goal"
        marker = UsdGeom.Xform.Define(stage, path)
        authored_bin = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(BIN))
        # Author the marker relative to the live settled pose. Both bin and
        # marker then move together when the grippers lift the bin.
        marker.MakeMatrixXform().Set(local * bin_world * authored_bin.GetInverse())
        targets.append((model, tool, XformPrim(path)))
    return targets


class RecordedArticulation:
    """Forward commands to Isaac and pair each sampled state with its next action."""

    def __init__(self, articulation, joint_ids, rows):
        self.articulation = articulation
        self.joint_ids = joint_ids
        self.rows = rows
        self.pending = None

    def __getattr__(self, name):
        return getattr(self.articulation, name)

    def set_dof_position_targets(self, *args, **kwargs):
        self.articulation.set_dof_position_targets(*args, **kwargs)
        if self.pending is not None:
            action = self.articulation.get_dof_position_targets(dof_indices=self.joint_ids)
            self.rows.append((*self.pending, action.numpy().reshape(-1).copy()))
            self.pending = None


async def collect(app, scene, output):
    import omni.timeline
    import omni.usd
    from isaacsim.core.experimental.prims import RigidPrim
    from pxr import PhysxSchema, Usd, UsdPhysics

    sys.path.insert(0, str(CONTROLLER))
    import both_arm_follow as arms
    import both_arm_grasp_lift as lift
    from run_g2_wall_plan import follow_goals, load_idle_helper

    context = omni.usd.get_context()
    opened, error = await context.open_stage_async(str(scene))
    if not opened:
        raise RuntimeError(f"Could not open {scene}: {error}")
    stage = context.get_stage()
    timeline = omni.timeline.get_timeline_interface()
    timeline.stop()
    for _ in range(8):
        await app.next_update_async()
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetTimeCodesPerSecond(60)
    stage.SetEndTimeCode(60 * 90)
    physics = stage.GetPrimAtPath("/World/PhysicsScene")
    PhysxSchema.PhysxSceneAPI.Apply(physics).CreateTimeStepsPerSecondAttr().Set(60)
    for _ in range(4):
        await app.next_update_async()
    timeline.play()
    for _ in range(8):
        await app.next_update_async()

    helper = load_idle_helper()
    articulation, base, binding = helper.setup_robot_world()
    robot = stage.GetPrimAtPath("/genie")
    from pxr import UsdGeom

    # Collision-only cubes may be invisible in the visual variant. Bounds
    # still matter to the motion planner.
    import warp as wp

    obstacles = [stage.GetPrimAtPath(f"/World/Table/{name}") for name in
                 ("Top", "Leg1", "Leg2", "Leg3", "Leg4")]
    obstacles += [p for p in Usd.PrimRange(stage.GetPrimAtPath(BIN))
                  if p.HasAPI(UsdPhysics.CollisionAPI)
                  and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True)
    world = binding.get_world_interface()
    for obstacle in obstacles:
        bounds = bbox.ComputeWorldBound(obstacle).ComputeAlignedRange()
        if bounds.IsEmpty():
            raise RuntimeError(f"Missing collision bounds for {obstacle.GetPath()}")
        world.add_cubes(prim_paths=[str(obstacle.GetPath())],
                        sizes=wp.array([[1.]], dtype=wp.float32),
                        scales=wp.array([list(bounds.GetSize())], dtype=wp.float32),
                        safety_tolerances=wp.array([[.02]], dtype=wp.float32),
                        poses=(wp.array([list(bounds.GetMidpoint())], dtype=wp.float32),
                               wp.array([[1., 0., 0., 0.]], dtype=wp.float32)),
                        enabled_array=wp.array([[True]], dtype=wp.bool))
    initial = {}
    for joint in stage.GetPrimAtPath("/genie/joints").GetChildren():
        name = joint.GetName()
        if name in ARMS or "_body_joint" in name or "_head_joint" in name:
            target = joint.GetAttribute("drive:angular:physics:targetPosition").Get()
            initial[name] = math.radians(target)
    common = vars(arms)
    models = arms.load_arm_models(CONTROLLER, articulation, initial_positions=initial)
    bin_body = RigidPrim(BIN)
    grasp_attr = stage.GetPrimAtPath(BIN).GetAttribute("pi05:graspHeightAboveTableM")
    grasp_offset = grasp_attr.Get() if grasp_attr else None
    grasp_world_z = None
    grasp_below_rim = 0.03
    if grasp_offset is not None:
        table_z = bbox.ComputeWorldBound(obstacles[0]).ComputeAlignedRange().GetMax()[2]
        bin_rim_z = bbox.ComputeWorldBound(stage.GetPrimAtPath(f"{BIN}/Visual")).ComputeAlignedRange().GetMax()[2]
        grasp_world_z = table_z + grasp_offset
        grasp_below_rim = bin_rim_z - grasp_world_z
        if not math.isfinite(grasp_offset) or grasp_offset <= 0 or grasp_below_rim < 0:
            raise ValueError(f"Grasp height {grasp_world_z:.3f} m must be above the tabletop and at or below the bin rim.")
        print(f"Calibrated grip target {grasp_world_z:.3f} m above floor.", flush=True)
    goals = make_goals(stage, (array.numpy().reshape(-1) for array in bin_body.get_world_poses()), models,
                       grasp_world_z=grasp_world_z)
    link_paths = [str(p.GetPath()) for p in robot.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    link_view = RigidPrim(link_paths + [BIN])
    joint_ids = articulation.get_dof_indices(list(JOINTS))
    rows = []
    lift.LIFT_M = LIFT_M

    async def record(sequence, follower, helper, robot_view, base, binding, goals, current):
        recorder = RecordedArticulation(robot_view, joint_ids, rows)
        step_count = 0
        finished = False
        hold_start = None
        last_phase = None

        def extra_targets(elapsed, dt):
            nonlocal step_count, finished, hold_start, last_phase
            target = sequence.step(elapsed, dt)
            if sequence.phase != last_phase:
                print(f"PHASE {elapsed:.2f}s {sequence.phase}: {helper._follow_status}", flush=True)
                last_phase = sequence.phase
            if step_count % 2 == 0:
                joints = robot_view.get_dof_positions(dof_indices=joint_ids).numpy().reshape(-1).copy()
                positions, quaternions = (x.numpy() for x in link_view.get_world_poses())
                recorder.pending = (elapsed, sequence.phase, joints,
                                    np.concatenate([positions, quaternions], axis=1))
            step_count += 1
            if sequence.phase == "hold":
                if hold_start is None:
                    hold_start = elapsed
                finished = elapsed - hold_start >= HOLD_S
            return target

        await follower(helper, recorder, base, binding, goals, True,
                       lambda: not finished and current(), target_pose=sequence.target_pose,
                       extra_targets=extra_targets)
        if not finished:
            raise RuntimeError("The simulation stopped before the lift and hold completed.")
        return sequence.bin_height() - sequence.initial_bin_height

    runner = lift.setup_sequence(common, stage, obstacles, container_path=BIN,
                                 grasp_below_rim_m=grasp_below_rim, sequence_runner=record)
    height = await arms.prepare_and_follow(follow_goals, helper, articulation, base, binding, goals,
                                          lambda: context.get_stage() == stage, initial, False, runner)
    if height is None or abs(height - LIFT_M) > 0.015 or not rows:
        raise RuntimeError(f"No validated lift. Measured height: {height}")
    times, phases, states, poses, actions = map(np.asarray, zip(*rows, strict=True))
    if not np.allclose(np.diff(times), 1/FPS, atol=1e-4):
        raise RuntimeError("Simulation steps did not match the requested dataset cadence.")
    if link_view.paths[-1] != BIN:
        raise RuntimeError("Unexpected rigid-body ordering")
    hold = measure_hold(poses[phases == "hold", -1])
    if hold["hold_max_tilt_deg"] >= 5 or hold["hold_height_drift_m"] >= .005:
        raise RuntimeError(f"The bin did not stay level and steady during the hold: {hold}")
    states[:, -2:] = np.clip(states[:, -2:] / arms.GRIPPER_OPEN_RAD, 0, 1)
    actions[:, -2:] = np.clip(actions[:, -2:] / arms.GRIPPER_OPEN_RAD, 0, 1)
    np.savez_compressed(output / "motion.npz", state=states, action=actions, poses=poses,
                        link_paths=link_view.paths, phase=phases, timestamp=times-times[0],
                        joint_names=JOINTS, fps=FPS)
    print(f"COLLECTED {len(rows)} frames; held the bin {100*height:.1f} cm above its start.", flush=True)
    (output / "result.json").write_text(json.dumps({
        "task": TASK, "lift_m": height, "frames": len(rows), "fps": FPS, **hold,
    }, indent=2) + "\n")
    timeline.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from isaacsim import SimulationApp

    simulation = SimulationApp({"headless": True, "disable_viewport_updates": True, "extra_args": [
        "--/app/settings/persistent=false", "--/app/window/enabled=false",
        "--enable", "isaacsim.robot_motion.cumotion",
        "--/app/player/useFixedTimeStepping=true", "--/app/runLoops/main/rateLimitFrequency=60",
        "--/physics/cooking/ujitsoCollisionCooking=false",
    ]})
    try:
        import omni.kit.app
        task = asyncio.ensure_future(collect(omni.kit.app.get_app(), args.scene, args.output))
        while not task.done() and simulation.is_running():
            simulation.update()
        task.result()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation.close()


if __name__ == "__main__":
    main()
