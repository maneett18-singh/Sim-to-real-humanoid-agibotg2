"""Plan a G2 move or follow a marker with RMPflow in Isaac Sim."""

import argparse
import json
import time
from pathlib import Path


def plan_in_isaac_sim(execute=False, follow=False, pose=False, robot_endpoint=False):
    import numpy as np
    import omni.usd
    from isaacsim.core.experimental.prims import XformPrim

    # Edit these paths if your Stage uses different names.
    goal_path = "/World/Goal"
    wall_path = "/World/Cube"

    stage = omni.usd.get_context().get_stage()
    if stage is None or not stage.GetPrimAtPath(goal_path).IsValid():
        raise RuntimeError(f"Create an Xform at {goal_path} and move it to the gripper target.")
    wall = stage.GetPrimAtPath(wall_path)
    if robot_endpoint and wall.IsValid():
        raise RuntimeError(f"Remove {wall_path} from the test stage before planning a clear-space G2 endpoint.")
    use_wall = not robot_endpoint and wall.IsValid()
    if not use_wall and not robot_endpoint and not follow:
        raise RuntimeError(f"Use the path of the wall prim with the Collision property: {wall_path}.")

    helper = load_idle_helper()
    articulation, robot, base_link, binding, planner = helper.setup_planner()
    world = binding.get_world_interface()
    if use_wall:
        register_static_wall(wall, world)
    marker = XformPrim(goal_path)
    joint_names = robot.controlled_joint_names

    if follow:
        import asyncio

        helper._follow_status = "Initializing RMPflow."
        helper._follow_task = asyncio.ensure_future(follow_goals(
            helper, articulation, base_link, binding,
            [(robot, "gripper_l_center_link", marker)], pose,
            lambda: (omni.usd.get_context().get_stage() == stage
                     and stage.GetPrimAtPath(goal_path).IsValid()
                     and (not use_wall or wall.IsValid())),
        ))
        return

    def read_goal():
        position, orientation = marker.get_world_poses()
        return position.numpy()[0], orientation.numpy()[0]

    def plan(goal_xyz, quaternion):
        start = helper.read_arm(articulation, robot)
        world.update_world_to_robot_root_transforms(base_link.get_world_poses())
        if pose:
            path = planner.plan_to_pose_target(start, goal_xyz, quaternion)
        else:
            path = planner.plan_to_translation_target(start, goal_xyz)
        if path is None or path.get_waypoints_count() < 2:
            return None
        # Add timing to the collision-checked waypoints, using slow drive limits.
        trajectory = path.to_minimal_time_joint_trajectory(
            max_velocities=np.full(len(joint_names), 0.15),
            max_accelerations=np.full(len(joint_names), 0.3),
            robot_joint_space=articulation.dof_names,
            active_joints=joint_names,
        )
        count = path.get_waypoints_count()
        return trajectory, start, path.get_waypoint_by_index(count - 1), count

    goal_xyz, quaternion = read_goal()
    result = plan(goal_xyz, quaternion)
    if robot_endpoint:
        if result is None:
            raise RuntimeError("cuMotion found no move to the goal. Try a nearby goal in clear space.")
        _, start, goal, _ = result
        return {"start_rad": dict(zip(joint_names, start.tolist())),
                "goal_rad": dict(zip(joint_names, goal.tolist()))}
    print(f"Goal XYZ: {goal_xyz.tolist()}.")
    if result is None:
        if execute:
            raise RuntimeError("No move found with the wall registered. Check the goal.")
        print("No move found with the wall registered.")
        return
    trajectory, start, goal, count = result
    print(f"Found a path with {count} joint-space waypoints.")
    print(f"Trajectory duration: {trajectory.duration:.2f} simulation seconds.")
    if execute:
        helper.start_playback(articulation, robot, trajectory, start, goal)


def load_idle_helper():
    import importlib.util
    import sys

    # Share playback state across launchers so only one session can drive the G2.
    previous = sys.modules.get("g2_planner_template")
    for name in ("_playback_task", "_follow_task"):
        task = getattr(previous, name, None)
        if task is not None and not task.done():
            raise RuntimeError("A G2 move or follow session is already running.")
    helper_path = Path(__file__).with_name("g2_planner_template.py")
    spec = importlib.util.spec_from_file_location("g2_planner_template", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    sys.modules[spec.name] = helper
    return helper


def register_static_wall(wall, world):
    import numpy as np
    import warp as wp
    from pxr import Usd, UsdGeom, UsdPhysics

    wall_path = str(wall.GetPath())
    if not wall.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"Apply the Collision property to {wall_path}.")
    if not UsdPhysics.CollisionAPI(wall).GetCollisionEnabledAttr().Get():
        raise RuntimeError(f"Enable collision on {wall_path} before following.")
    # The world-aligned box conservatively encloses the obstacle mesh.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bounds = cache.ComputeWorldBound(wall).ComputeAlignedRange()
    dimensions = np.asarray(bounds.GetSize())
    if bounds.IsEmpty() or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise RuntimeError(f"Wall {wall_path} needs a nonempty, three-dimensional bound.")
    center = list(bounds.GetMidpoint())
    world.add_cubes(
        prim_paths=[wall_path],
        sizes=wp.array([[1.0]], dtype=wp.float32),
        scales=wp.array([dimensions.tolist()], dtype=wp.float32),
        safety_tolerances=wp.array([[0.02]], dtype=wp.float32),
        poses=(wp.array([center], dtype=wp.float32),
               wp.array([[1.0, 0.0, 0.0, 0.0]], dtype=wp.float32)),
        enabled_array=wp.array([[True]], dtype=wp.bool),
    )
    print(f"Checking {wall_path} as a {dimensions.round(3).tolist()} m box at {center}.")


def sync_simulated_arms(positions):
    import sys

    import numpy as np
    import omni.timeline
    from isaacsim.core.experimental.prims import Articulation

    if not omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("Press Play in Isaac Sim before syncing the arms.")
    helper = sys.modules.get("g2_planner_template")
    for name in ("_playback_task", "_follow_task"):
        task = getattr(helper, name, None)
        if task is not None and not task.done():
            raise RuntimeError("Stop ongoing simulated motion before syncing the arms.")

    articulation = Articulation("/genie")
    if not articulation.is_physics_tensor_entity_valid():
        raise RuntimeError("The G2 physics articulation is not ready at /genie.")
    names = list(positions)
    indices = articulation.get_dof_indices(names)
    target = np.array([positions[name] for name in names])
    low, high = articulation.get_dof_limits(dof_indices=indices)
    if not np.isfinite(target).all() or np.any(target < low.numpy()[0]) or np.any(target > high.numpy()[0]):
        raise RuntimeError("Readback angles fall outside the simulated arm limits.")
    articulation.set_dof_positions(target, dof_indices=indices)
    articulation.set_dof_velocities(np.zeros_like(target), dof_indices=indices)
    articulation.set_dof_position_targets(target, dof_indices=indices)
    measured = articulation.get_dof_positions(dof_indices=indices).numpy().reshape(-1)
    error = float(np.rad2deg(np.max(np.abs(measured - target))))
    if error > 0.1:
        raise RuntimeError(f"Sim pose sync did not take effect. Largest error: {error:.2f}°.")
    print(f"Synced both simulated arms to the real G2. Largest initial error: {error:.2f}°.")


async def follow_goals(helper, articulation, base_link, binding, goals, pose, stage_is_current, *,
                       target_pose=None, extra_targets=None):
    import omni.kit.app
    import omni.timeline
    from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
    from isaacsim.robot_motion.cumotion import RmpFlowController
    from isaacsim.robot_motion.experimental import motion_generation as mg

    timeline = omni.timeline.get_timeline_interface()
    world = binding.get_world_interface()
    joint_space = articulation.dof_names
    controllers = []
    active_joints = []
    for robot, tool, marker in goals:
        tool_frames = robot.robot_description.tool_frame_names()
        controller = RmpFlowController(
            cumotion_robot=robot,
            cumotion_world_interface=world,
            robot_joint_space=joint_space,
            robot_site_space=tool_frames,
            tool_frame=tool,
            rmp_flow_configuration_filename="rmp_flow.yaml",
        )
        controllers.append((controller, tool_frames, tool, marker))
        active_joints.extend(robot.controlled_joint_names)
    if len(active_joints) != len(set(active_joints)):
        raise RuntimeError("RMPflow controllers must have disjoint active joints.")
    elapsed = 0.0
    step_error = None

    def read_state():
        world.update_world_to_robot_root_transforms(base_link.get_world_poses())
        binding.synchronize_transforms()
        return mg.RobotState(joints=mg.JointState.from_name(
            robot_joint_space=joint_space,
            positions=(joint_space, articulation.get_dof_positions()),
            velocities=(joint_space, articulation.get_dof_velocities()),
        ))
    def read_target(tool_frames, tool, marker):
        if target_pose is None:
            xyz, quaternion = marker.get_world_poses()
        else:
            xyz, quaternion = target_pose(tool, marker, elapsed)
        return mg.RobotState(sites=mg.SpatialState.from_name(
            spatial_space=tool_frames,
            positions=([tool], xyz),
            orientations=([tool], quaternion) if pose else None,
        ))

    def on_physics_step(dt, _context):
        nonlocal elapsed, step_error
        if step_error is not None or not timeline.is_playing() or not stage_is_current():
            return
        try:
            elapsed += dt
            measured = read_state()
            commands = []
            if extra_targets is not None:
                extra = extra_targets(elapsed, dt)
                if extra is not None:
                    commands.append(extra)
            for controller, tool_frames, tool, marker in controllers:
                target = read_target(tool_frames, tool, marker)
                command = controller.forward(measured, target, t=elapsed)
                if command is not None and command.joints is not None and command.joints.positions is not None:
                    if extra_targets is None:
                        articulation.set_dof_position_targets(
                            command.joints.positions, dof_indices=command.joints.position_indices,
                        )
                    else:
                        commands.append((command.joints.positions, command.joints.position_indices))
            if commands:
                import numpy as np

                # Submit both arms and the finger targets in one physics write.
                values, indices = zip(*commands)
                articulation.set_dof_position_targets(
                    np.concatenate([np.asarray(a.numpy() if hasattr(a, "numpy") else a).reshape(-1) for a in values]),
                    dof_indices=np.concatenate([a.numpy() if hasattr(a, "numpy") else a for a in indices]),
                )
        except Exception as error:
            # Report callback failures through the task polled by the terminal.
            step_error = error

    measured = read_state()
    for controller, tool_frames, tool, marker in controllers:
        if not controller.reset(measured, read_target(tool_frames, tool, marker), t=elapsed):
            raise RuntimeError(f"RMPflow could not initialize {tool} from the current G2 joint state.")

    callback = SimulationManager.register_callback(on_physics_step, event=IsaacEvents.PRE_PHYSICS_STEP)
    try:
        target_label = "pose" if pose else "position"
        if extra_targets is None:
            helper._follow_status = f"RMPflow is tracking {len(goals)} goal(s) in {target_label} mode."
        app = omni.kit.app.get_app()
        while timeline.is_playing() and stage_is_current():
            if step_error is not None:
                raise step_error
            await app.next_update_async()
        helper._follow_status = "RMPflow stopped because playback or the scene changed."
    finally:
        SimulationManager.deregister_callback(callback)
        if timeline.is_playing() and articulation.is_physics_tensor_entity_valid():
            indices = articulation.get_dof_indices(active_joints)
            articulation.set_dof_position_targets(
                articulation.get_dof_positions(dof_indices=indices), dof_indices=indices,
            )


def wait_for_follow(send_code, instructions):
    print(instructions, flush=True)
    previous_status = None
    try:
        while True:
            status, done = json.loads(send_code("""
import json
import g2_planner_template as helper

task = helper._follow_task
if task.done():
    task.result()
print(json.dumps([helper._follow_status, task.done()]))
"""))
            if status != previous_status:
                print(status, flush=True)
                previous_status = status
            if done:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        send_code("import g2_planner_template as helper\nhelper._follow_task.cancel()")
        print("Follow stop requested.")


def main():
    from run_g2_left_arm import check_tracking, send_code, wait_for_playback

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Play one trajectory in the current simulation.")
    mode.add_argument("--follow", action="store_true", help="Track the goal marker continuously with RMPflow.")
    mode.add_argument("--g2-sync", action="store_true", help="Read the real G2 pose and copy it to the simulated arms.")
    mode.add_argument("--g2-preview", action="store_true", help="Check one clear-space endpoint on the real G2.")
    mode.add_argument("--g2-execute", action="store_true", help="After confirmation, send one clear-space endpoint to the G2.")
    parser.add_argument("--pose", action="store_true", help="Constrain the tool orientation to the goal marker.")
    args = parser.parse_args()
    if args.g2_sync:
        from gdk_scripts.send_endpoint import read_robot_arms

        positions = read_robot_arms()
        script = Path(__file__).resolve()
        print(send_code(f"""
from pathlib import Path

script = Path({str(script)!r})
scope = {{"__file__": str(script), "__name__": "g2_wall_plan_remote"}}
exec(compile(script.read_text(), str(script), "exec"), scope)
scope["sync_simulated_arms"]({positions!r})
"""))
        return
    robot_endpoint = args.g2_preview or args.g2_execute
    script = Path(__file__).resolve()
    # Run the planning function inside Kit, using the stage already open there.
    output = send_code(f"""
from pathlib import Path

script = Path({str(script)!r})
scope = {{"__file__": str(script), "__name__": "g2_wall_plan_remote"}}
exec(compile(script.read_text(), str(script), "exec"), scope)
result = scope["plan_in_isaac_sim"](
    execute={args.execute!r}, follow={args.follow!r}, pose={args.pose!r},
    robot_endpoint={robot_endpoint!r},
)
if result is not None:
    import json
    print("G2_ENDPOINT " + json.dumps(result, allow_nan=False))
""")
    if robot_endpoint:
        from gdk_scripts.send_endpoint import send_endpoint

        prefix = "G2_ENDPOINT "
        endpoint = next((json.loads(line[len(prefix):]) for line in output.splitlines()
                         if line.startswith(prefix)), None)
        if endpoint is None:
            raise SystemExit("Isaac Sim did not return a joint endpoint.")
        send_endpoint(endpoint, execute=args.g2_execute)
        return
    if output:
        print(output)
    if args.execute:
        print("Watch the left arm. Waiting for measured motion...", flush=True)
        measured = wait_for_playback(timeout=180)
        error = measured["max_error_deg"]
        print(f"Playback finished. Largest measured joint error: {error:.2f}°.")
        check_tracking(measured)
    if args.follow:
        wait_for_follow(send_code, "Drag /World/Goal in Isaac Sim. Press Ctrl+C to stop following.")


if __name__ == "__main__":
    main()
