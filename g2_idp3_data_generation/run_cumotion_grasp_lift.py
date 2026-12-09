"""Run the separate cuMotion grasp-and-lift demo on a saved iDP3 scene."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
CUMOTION = ROOT.parent / "g2_cumotion"
ROBOT = ROOT.parent / "GenieSimAssets/robot/G2_omnipicker/robot_fix.usda"
BIN_PATH = "/World/LoadedBin"
MARKER_NAMES = {"gripper_l_center_link": "left", "gripper_r_center_link": "right"}


def scene_path(episode):
    return ROOT / "outputs/cumotion_grasp_lift" / episode.parent.parent.name / episode.name / "scene.usda"


def build_stage(episode, destination):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    grasps = json.loads((episode / "grasps.json").read_text())
    # Build in memory so a composition error cannot leave a partial output.
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths.append(str(episode / "scene.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)

    robot = UsdGeom.Xform.Define(stage, "/genie")
    robot.GetPrim().GetReferences().AddReference(str(ROBOT))
    # Match Collector's base translation. Move the fixed joint's world anchor too.
    robot.GetTranslateOp().Set(Gf.Vec3d(-0.71, 0, 0))
    cache = UsdGeom.XformCache()
    base = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/genie/base_link"))
    anchor = UsdPhysics.FixedJoint.Get(stage, "/genie/base_link/FixedJoint")
    anchor.CreateLocalPos0Attr(Gf.Vec3f(base.ExtractTranslation()))
    anchor.CreateLocalRot0Attr(Gf.Quatf(base.ExtractRotationQuat()))

    bin_prim = stage.GetPrimAtPath(BIN_PATH)
    if not bin_prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"The referenced episode has no bin rigid body at {BIN_PATH}.")
    x, y, z, w, qx, qy, qz = grasps["bin_start_pose"]
    settled_bin = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(w, qx, qy, qz)), Gf.Vec3d(x, y, z))
    # Grasp matrices refer to the settled bin and contain rigid rotations.
    # USD multiplies row vectors, so transpose and remove the bin scale from
    # the marker's local transform. Its world pose still follows the bin.
    scale = bin_prim.GetAttribute("xformOp:scale").Get()
    bin_scale = Gf.Matrix4d(1).SetScale(Gf.Vec3d(*scale))
    for side in MARKER_NAMES.values():
        goal_world = Gf.Matrix4d(grasps[f"world_{side}"]).GetTranspose()
        local = goal_world * settled_bin.GetInverse() * bin_scale.GetInverse()
        marker = UsdGeom.Xform.Define(stage, f"{BIN_PATH}/{side}_arm_goal")
        marker.AddTransformOp().Set(local)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as output:
        output.write(stage.GetRootLayer().ExportToString())


def load_arm_start(path):
    angles = json.loads(path.read_text())
    arms = {f"idx{prefix}{i}_arm_{side}_joint{i}"
            for prefix, side in ((2, "l"), (6, "r")) for i in range(1, 8)}
    torso = {f"idx0{i}_body_joint{i}" for i in range(1, 6)}
    head = {f"idx1{i}_head_joint{i}" for i in range(1, 4)}
    if not isinstance(angles, dict) or not arms <= angles.keys() <= arms | torso | head:
        raise ValueError("The start-pose file needs all 14 named arm joints and accepts torso and head joints.")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in angles.values()):
        raise ValueError("All start angles must be finite numbers in radians.")
    return angles


def start_in_isaac(episode, destination, *, start_pose=False, arm_start=None, sequence_runner=None):
    import omni.usd
    from isaacsim.core.experimental.prims import XformPrim
    from pxr import Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    if stage is None or Path(stage.GetRootLayer().realPath) != destination:
        raise RuntimeError(f"Open {destination} in Isaac Sim, then press Play.")
    common = runpy.run_path(str(CUMOTION / "both_arm_follow.py"))
    grasp_lift = runpy.run_path(str(CUMOTION / "both_arm_grasp_lift.py"))
    wall_plan = runpy.run_path(str(CUMOTION / "run_g2_wall_plan.py"))
    helper = wall_plan["load_idle_helper"]()
    articulation, base_link, binding = helper.setup_robot_world()

    sample = json.loads((episode / "sample.json").read_text())
    # The shared startup opens the grippers separately.
    initial = {name: value for name, value in sample["initial_joints"].items()
               if name not in common["GRIPPER_JOINTS"]}
    if start_pose:
        initial.update(common["START_ARM_RAD"])
        print("Using the saved G2 start pose for both arms.")
    if arm_start is not None:
        initial.update(arm_start)
        print(f"Using {len(arm_start)} measured G2 joint angles in simulation.")
    goals = []
    for robot, tool, _ in common["load_arm_models"](CUMOTION, articulation, initial_positions=initial):
        marker = XformPrim(f"{BIN_PATH}/{MARKER_NAMES[tool]}_arm_goal")
        goals.append((robot, tool, marker))

    world = binding.get_world_interface()
    obstacles = []
    for obj in json.loads((episode / "obstacles.json").read_text()):
        # The fixed base rests on the ground. Loose parts keep their physics.
        if obj["name"] != "Ground":
            obstacles.append(stage.GetPrimAtPath(f'/World/{obj["name"]}'))
    for prim in Usd.PrimRange(stage.GetPrimAtPath(BIN_PATH), Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            obstacles.append(prim)
    for obstacle in obstacles:
        wall_plan["register_static_wall"](obstacle, world)

    def stage_is_current():
        return omni.usd.get_context().get_stage() == stage and all(prim.IsValid() for prim in obstacles)

    task = json.loads((episode / "config.json").read_text())["task"]
    sequence = grasp_lift["setup_sequence"](
        common, stage, obstacles, container_path=BIN_PATH, grasp_below_rim_m=task["grasp_below_rim_m"],
        sequence_runner=sequence_runner,
    )
    helper._follow_status = f'Loaded {sample["family"]} bin from {episode.name}.'
    helper._follow_task = asyncio.ensure_future(common["prepare_and_follow"](
        wall_plan["follow_goals"], helper, articulation, base_link, binding, goals, stage_is_current,
        start_pose=initial, smooth=False, sequence=sequence,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Saved episode directory with scene.usda and grasps.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Create the standalone USD to open in Isaac Sim")
    mode.add_argument("--start-pose", action="store_true", help="Start both arms at the saved START_ARM_RAD angles")
    mode.add_argument("--start-pose-file", type=Path, help="Use named JSON arm, torso and head angles in radians")
    parser.add_argument("--export-arm-trajectory", type=Path, help="Save the arm path after a successful simulated lift")
    args = parser.parse_args()
    try:
        arm_start = load_arm_start(args.start_pose_file) if args.start_pose_file is not None else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    episode = args.episode.resolve()
    for name in ("scene.usda", "sample.json", "grasps.json", "obstacles.json", "config.json"):
        if not (episode / name).is_file():
            parser.error(f"Episode is missing {name}: {episode}")
    destination = scene_path(episode)
    if args.prepare:
        if args.export_arm_trajectory:
            parser.error("--export-arm-trajectory requires running the simulation")
        if not destination.exists():
            build_stage(episode, destination)
        print(f"Open in Isaac Sim 6.2: {destination}")
        return
    if not destination.is_file():
        parser.error("Run with --prepare to create the Isaac Sim stage first.")
    export_path = args.export_arm_trajectory.resolve() if args.export_arm_trajectory else None
    if export_path and (export_path.exists() or not export_path.parent.is_dir()):
        parser.error("Choose a new trajectory file in an existing directory")

    sys.path.insert(0, str(CUMOTION))
    from run_g2_left_arm import send_code
    from run_g2_wall_plan import wait_for_follow

    print(send_code(f"""
import runpy
from pathlib import Path
scope = runpy.run_path({str(Path(__file__).resolve())!r})
runner = None
if {export_path is not None!r}:
    exporter = runpy.run_path({str(Path(__file__).resolve().with_name("arm_trajectory_export.py"))!r})
    runner = exporter["record_arm_trajectory"]
scope["start_in_isaac"](Path({str(episode)!r}), Path({str(destination)!r}),
                        start_pose={args.start_pose!r}, arm_start={arm_start!r}, sequence_runner=runner)
import g2_planner_template
trajectory_task = g2_planner_template._follow_task
"""), end="", flush=True)
    wait_for_follow(send_code, "iDP3 scene grasp-and-lift running in Isaac Sim. Press Ctrl+C to stop.")
    if export_path:
        trajectory = json.loads(send_code("""
import json
data = trajectory_task.result() if trajectory_task.done() and not trajectory_task.cancelled() else None
print(json.dumps(data, allow_nan=False))
"""))
        if trajectory is None:
            print("No completed trajectory to save.")
            return
        with export_path.open("x") as stream:
            json.dump(trajectory, stream, allow_nan=False)
            stream.write("\n")
        print(f"Saved {len(trajectory['waypoints'])} measured arm waypoints to {export_path}.")


if __name__ == "__main__":
    main()
