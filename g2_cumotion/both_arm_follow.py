"""Follow two independent gripper pose markers on the simulated G2."""

import argparse
from pathlib import Path

TABLE_PATH = "/genie/packing_table"
CONTAINER_PATH = f"{TABLE_PATH}/container_h20"
COLLIDER_GROUP = f"{CONTAINER_PATH}/container_h20_inst/colliders"
GOALS = (
    ("l", "gripper_l_center_link", f"{COLLIDER_GROUP}/Cube_04/left_arm_goal"),
    ("r", "gripper_r_center_link", f"{COLLIDER_GROUP}/Cube_03/right_arm_goal"),
)
CONTINUOUS_WHEEL_JOINTS = (
    "idx112_chassis_lwheel_front_joint2",
    "idx122_chassis_lwheel_rear_joint2",
    "idx132_chassis_rwheel_front_joint2",
    "idx142_chassis_rwheel_rear_joint2",
)
START_ARM_RAD = {
    "idx21_arm_l_joint1": -0.5527,
    "idx22_arm_l_joint2": -1.0389,
    "idx23_arm_l_joint3": 0.7402,
    "idx24_arm_l_joint4": -0.8935,
    "idx25_arm_l_joint5": -0.5664,
    "idx26_arm_l_joint6": 0.1619,
    "idx27_arm_l_joint7": -0.8455,
    "idx61_arm_r_joint1": 0.2850,
    "idx62_arm_r_joint2": -1.0805,
    "idx63_arm_r_joint3": -0.2324,
    "idx64_arm_r_joint4": -0.9118,
    "idx65_arm_r_joint5": 0.3001,
    "idx66_arm_r_joint6": 0.4272,
    "idx67_arm_r_joint7": 0.8229,
}
GRIPPER_JOINTS = ("idx41_gripper_l_outer_joint1", "idx81_gripper_r_outer_joint1")
GRIPPER_OPEN_RAD = 0.75  # Positive opens the simulated gripper's revolute drive.
SMOOTH_APPROACH_S = 8.0  # Simulation seconds, shared by both arms.


def arm_description(description, side, tool):
    # Each RMPflow controller controls one tool. Keep only its arm joints
    # active while retaining the exported robot geometry and fixed defaults.
    source = description["cspace"]
    names = source["joint_names"]
    joint_prefix = 2 if side == "l" else 6
    expected = {f"idx{joint_prefix}{i}_arm_{side}_joint{i}" for i in range(1, 8)}
    selected = [i for i, name in enumerate(names) if name in expected]
    if len(selected) != 7 or {names[i] for i in selected} != expected:
        raise ValueError(f"Expected seven active joints for {tool} in both_hand_arm.xrdf.")
    cspace = dict(source)
    for field in ("joint_names", "acceleration_limits", "jerk_limits"):
        values = source[field]
        if len(values) != len(names):
            raise ValueError(f"Invalid {field} length in both_hand_arm.xrdf.")
        cspace[field] = [values[i] for i in selected]
    # Match the working single-arm XRDF. The cuMotion loader rejects explicit
    # fixed defaults on the continuous wheel joints in this G2 URDF.
    defaults = dict(description["default_joint_positions"])
    for name in CONTINUOUS_WHEEL_JOINTS:
        defaults.pop(name, None)
    defaults.update(dict.fromkeys(GRIPPER_JOINTS, GRIPPER_OPEN_RAD))
    return {
        **description,
        "cspace": cspace,
        "tool_frames": [tool],
        "default_joint_positions": defaults,
    }


def goal_marker(stage, path, robot, tool, articulation, base_link, start_pose):
    import numpy as np
    from isaacsim.core.experimental.prims import XformPrim
    from isaacsim.robot_motion.cumotion.impl.utils import cumotion_to_isaac_sim_pose
    from pxr import UsdGeom

    if stage.GetPrimAtPath(path).IsValid():
        return XformPrim(path)

    # Create a missing marker at the tool pose for this launch. FK is relative to base_link,
    # while the marker and controller inputs use Isaac Sim world coordinates.
    joints = robot.controlled_joint_names
    if start_pose:
        angles = np.array([START_ARM_RAD[name] for name in joints], dtype=np.float64)
    else:
        indices = articulation.get_dof_indices(joints)
        angles = articulation.get_dof_positions(dof_indices=indices).numpy().reshape(-1).astype(np.float64)
    tool_in_base = robot.kinematics.pose(angles, tool)
    base_xyz, base_quat = base_link.get_world_poses()
    xyz, quat = cumotion_to_isaac_sim_pose(tool_in_base, base_xyz.numpy()[0], base_quat.numpy()[0])
    UsdGeom.Xform.Define(stage, path)
    marker = XformPrim(path, reset_xform_op_properties=True)
    marker.set_world_poses(positions=xyz.numpy().reshape(1, 3), orientations=quat.numpy().reshape(1, 4))
    print(f"Created {path} at {tool}.")
    return marker


def load_arm_models(folder, articulation=None, initial_positions=None):
    from tempfile import TemporaryDirectory

    import yaml
    from isaacsim.robot_motion.cumotion import load_cumotion_robot

    folder = Path(folder)
    description = yaml.safe_load((folder / "both_hand_arm.xrdf").read_text())
    if articulation is not None:
        import numpy as np

        # The lift sequence compares measured and planned tool poses.
        defaults = description["default_joint_positions"]
        fixed_names = [name for name in defaults if "_body_joint" in name]
        if initial_positions is not None:
            fixed_names.extend(name for name in defaults if "_head_joint" in name and name in initial_positions)
        indices = articulation.get_dof_indices(fixed_names)
        positions = articulation.get_dof_positions(dof_indices=indices).numpy()[0]
        if initial_positions is not None:
            positions = np.array([initial_positions.get(name, value) for name, value in zip(fixed_names, positions)])
        lower, upper = articulation.get_dof_limits(dof_indices=indices)
        defaults.update(zip(fixed_names, np.clip(positions, lower.numpy()[0], upper.numpy()[0]).tolist()))
    models = []
    # The loader reads the derived XRDFs into memory before this folder is removed.
    with TemporaryDirectory(prefix="g2_arm_follow_") as temporary:
        for side, tool, path in GOALS:
            model = Path(temporary) / f"{side}.xrdf"
            model.write_text(yaml.safe_dump(arm_description(description, side, tool), sort_keys=False))
            robot = load_cumotion_robot(
                directory=folder,
                urdf_filename="left_arm/robot_fix.urdf",
                xrdf_filename=model,
            )
            models.append((robot, tool, path))
    return models


def register_scene_obstacles(stage, world, register_static_wall):
    import warp as wp
    from isaacsim.core.experimental.objects import Cube
    from pxr import Sdf, Usd, UsdPhysics

    table = stage.GetPrimAtPath(TABLE_PATH)
    if not table.IsValid():
        wall = stage.GetPrimAtPath("/World/Cube")
        if wall.IsValid():
            register_static_wall(wall, world)
            return [wall]
        return []

    container = Sdf.Path(CONTAINER_PATH)
    proxy_group = stage.GetPrimAtPath(COLLIDER_GROUP)
    obstacles = []
    for prim in Usd.PrimRange(table, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        path = prim.GetPath()
        if proxy_group.IsValid() and path.HasPrefix(container):
            # Use the bin's floor and wall proxies. A box around the visual
            # mesh would fill the empty space inside the bin.
            if not path.HasPrefix(proxy_group.GetPath()) or prim.GetTypeName() != "Cube":
                continue
        if prim.GetTypeName() == "Cube":
            # Reading an existing collider must leave its authored transform
            # intact. Resetting its xform ops invalidates live PhysX handles.
            cube = Cube(paths=str(path), reset_xform_op_properties=False)
            world.add_cubes(
                prim_paths=[str(path)],
                sizes=cube.get_sizes(),
                scales=cube.get_world_scales(),
                safety_tolerances=wp.array([[0.005]], dtype=wp.float32),
                poses=cube.get_world_poses(),
                enabled_array=wp.array([[True]], dtype=wp.bool),
            )
        else:
            register_static_wall(prim, world)
        obstacles.append(prim)
    print(f"Registered {len(obstacles)} enabled colliders under {TABLE_PATH}.")
    return obstacles


def set_open_grippers(articulation):
    import numpy as np

    indices = articulation.get_dof_indices(list(GRIPPER_JOINTS))
    targets = np.full(len(GRIPPER_JOINTS), GRIPPER_OPEN_RAD, dtype=np.float32)
    articulation.set_dof_position_targets(targets, dof_indices=indices)
    return indices


def open_grippers_in_sim():
    import omni.timeline
    from isaacsim.core.experimental.prims import Articulation

    if not omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("Press Play in Isaac Sim before opening the grippers.")
    articulation = Articulation("/genie")
    if not articulation.is_physics_tensor_entity_valid():
        raise RuntimeError("The G2 physics articulation is not ready at /genie.")
    set_open_grippers(articulation)
    print(f"Sent {GRIPPER_OPEN_RAD:.2f} rad open targets to both simulated grippers.")


def blend_orientation(start, goal, fraction):
    import numpy as np

    start = start / np.linalg.norm(start)
    goal = goal / np.linalg.norm(goal)
    dot = float(np.dot(start, goal))
    if dot < 0.0:
        goal, dot = -goal, -dot  # q and -q represent the same orientation.
    if dot > 0.9995:
        mixed = (1.0 - fraction) * start + fraction * goal
        return mixed / np.linalg.norm(mixed)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1.0 - fraction) * angle) * start
            + np.sin(fraction * angle) * goal) / np.sin(angle)


def smooth_approach(goals):
    import warp as wp
    from isaacsim.core.experimental.prims import XformPrim

    starts = {
        tool: tuple(value.numpy().copy() for value in XformPrim(f"/genie/{tool}").get_world_poses())
        for _, tool, _ in goals
    }

    def target_pose(tool, marker, elapsed):
        goal_xyz, goal_quat = marker.get_world_poses()
        if elapsed >= SMOOTH_APPROACH_S:
            return goal_xyz, goal_quat
        start_xyz, start_quat = starts[tool]
        progress = elapsed / SMOOTH_APPROACH_S
        # Ease both hand targets in and out, using the same simulation clock.
        fraction = progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)
        xyz = start_xyz + fraction * (goal_xyz.numpy() - start_xyz)
        quat = blend_orientation(start_quat.reshape(4), goal_quat.numpy().reshape(4), fraction)
        return wp.array(xyz, dtype=wp.float32), wp.array(quat.reshape(1, 4), dtype=wp.float32)

    return target_pose


async def prepare_and_follow(
    follow_goals, helper, articulation, base_link, binding, goals, stage_is_current, start_pose, smooth,
    sequence=None,
):
    import time

    import numpy as np
    import omni.kit.app
    import omni.timeline

    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing() or not stage_is_current():
        return

    if start_pose:
        initial = START_ARM_RAD if start_pose is True else start_pose
        arm_indices = articulation.get_dof_indices(list(initial))
        start = np.array(list(initial.values()), dtype=np.float32)
        lower, upper = articulation.get_dof_limits(dof_indices=arm_indices)
        if np.any(start < lower.numpy()[0]) or np.any(start > upper.numpy()[0]):
            raise RuntimeError("The requested starting pose exceeds a simulated joint limit.")
        # Reset the simulated joints and hold them while the grippers open.
        articulation.set_dof_positions(start, dof_indices=arm_indices)
        articulation.set_dof_velocities(np.zeros_like(start), dof_indices=arm_indices)
        articulation.set_dof_position_targets(start, dof_indices=arm_indices)
    grip_indices = set_open_grippers(articulation)
    helper._follow_status = "Waiting for both grippers to open."
    if start_pose:
        helper._follow_status = "Arms reset to the starting pose. " + helper._follow_status

    app = omni.kit.app.get_app()
    deadline = time.monotonic() + 10.0
    while timeline.is_playing() and stage_is_current():
        await app.next_update_async()
        if not timeline.is_playing() or not stage_is_current():
            break
        measured = articulation.get_dof_positions(dof_indices=grip_indices).numpy()[0]
        arm_error = 0.0
        if start_pose:
            arm_angles = articulation.get_dof_positions(dof_indices=arm_indices).numpy()[0]
            arm_error = np.max(np.abs(arm_angles - start))
        if np.all(np.abs(measured - GRIPPER_OPEN_RAD) <= 0.04) and arm_error <= 0.04:
            if sequence is not None:
                return await sequence(follow_goals, helper, articulation, base_link, binding, goals, stage_is_current)
            target_pose = smooth_approach(goals) if smooth else None
            await follow_goals(
                helper, articulation, base_link, binding, goals, True, stage_is_current, target_pose=target_pose,
            )
            return
        if time.monotonic() >= deadline:
            details = f"Grippers measured {measured.tolist()} rad, target {GRIPPER_OPEN_RAD:.2f} rad."
            if start_pose:
                details = f"Arm error {arm_error:.3f} rad. " + details
            raise RuntimeError(f"Startup did not settle. {details}")
    helper._follow_status = "Startup stopped because playback or the scene changed."


def start_follow(folder, start_pose=False, smooth=False, sequence_factory=None):
    import asyncio
    import runpy

    import omni.usd

    # Kit's Python server persists across launches. Read the helper from disk
    # so edits take effect without restarting the simulator.
    wall_plan = runpy.run_path(str(Path(folder) / "run_g2_wall_plan.py"))
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("Open the G2 stage before starting both-arm follow.")
    helper = wall_plan["load_idle_helper"]()
    articulation, base_link, binding = helper.setup_robot_world()
    has_table = stage.GetPrimAtPath(TABLE_PATH).IsValid()
    goals = []
    goal_paths = []
    for robot, tool, path in load_arm_models(folder, articulation if sequence_factory else None):
        if has_table and not stage.GetPrimAtPath(path).IsValid():
            raise RuntimeError(f"Expected the {tool} goal at {path}. Update GOALS if you moved it.")
        if not has_table:
            path = f"/World/{Path(path).name}"
        marker = goal_marker(stage, path, robot, tool, articulation, base_link, start_pose)
        goals.append((robot, tool, marker))
        goal_paths.append(path)
        print(f"{tool} follows {path}.")

    obstacles = register_scene_obstacles(
        stage, binding.get_world_interface(), wall_plan["register_static_wall"],
    )
    sequence = sequence_factory(stage, obstacles) if sequence_factory is not None else None
    def stage_is_current():
        return (omni.usd.get_context().get_stage() == stage
                and all(stage.GetPrimAtPath(path).IsValid() for path in goal_paths)
                and all(prim.IsValid() for prim in obstacles))

    helper._follow_status = "Initializing left and right RMPflow controllers."
    helper._follow_task = asyncio.ensure_future(prepare_and_follow(
        wall_plan["follow_goals"], helper, articulation, base_link, binding, goals, stage_is_current, start_pose, smooth,
        sequence=sequence,
    ))


def main():
    from run_g2_left_arm import send_code
    from run_g2_wall_plan import wait_for_follow

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--open-grippers", action="store_true", help="Open both grippers without starting follow.")
    mode.add_argument("--start_pose", action="store_true", help="Reset the simulated arms to the saved pose before follow.")
    parser.add_argument("--smooth", action="store_true", help="Ease both hands into their goals over 8 simulation seconds.")
    args = parser.parse_args()
    if args.open_grippers and args.smooth:
        parser.error("--smooth requires arm following.")
    script = Path(__file__).resolve()
    if args.open_grippers:
        action = 'scope["open_grippers_in_sim"]()'
    else:
        action = f'scope["start_follow"]({str(script.parent)!r}, start_pose={args.start_pose!r}, smooth={args.smooth!r})'
    output = send_code(f"""
import runpy

scope = runpy.run_path({str(script)!r})
{action}
""")
    if output:
        print(output, flush=True)
    if not args.open_grippers:
        wait_for_follow(send_code, "Move either arm goal in Isaac Sim. Press Ctrl+C to stop.")


if __name__ == "__main__":
    main()
