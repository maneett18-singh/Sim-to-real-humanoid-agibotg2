"""Reusable cuMotion planning helpers for the G2's left arm in Isaac Sim 6.2."""

import asyncio
import time
from pathlib import Path

import numpy as np
import omni.kit.app
import omni.timeline
from isaacsim.core.experimental.prims import Articulation, XformPrim
from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
from isaacsim.robot_motion.cumotion import (
    CumotionWorldInterface,
    GraphBasedMotionPlanner,
    load_cumotion_robot,
)
from isaacsim.robot_motion.experimental.motion_generation import (
    ObstacleStrategy,
    TrackableApi,
    WorldBinding,
)

ROBOT_DIRECTORY = Path("/home/administrator/Maneet/physical_ai/g2_cumotion")
ARTICULATION_PATH = "/genie"
BASE_LINK_PATH = "/genie/base_link"

# Prevent multiple copies of the example from driving the same arm.
_playback_task = None


def setup_robot_world(articulation_path=ARTICULATION_PATH, base_link_path=BASE_LINK_PATH,
                      obstacle_paths=()):
    """Bind the simulated G2 and its obstacle world. Press Play first."""
    if not omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("Press Play in Isaac Sim and wait for physics to start.")

    articulation = Articulation(articulation_path)
    if not articulation.is_physics_tensor_entity_valid():
        raise RuntimeError(f"Physics is not ready for {articulation_path}. Check the prim path.")

    world = CumotionWorldInterface()
    world_binding = WorldBinding(
        world_interface=world,
        obstacle_strategy=ObstacleStrategy(),
        # Add paths to the actual USD collision prims when planning around props.
        tracked_prims=list(obstacle_paths),
        tracked_collision_api=TrackableApi.PHYSICS_COLLISION,
    )
    world_binding.initialize()
    base_link = XformPrim(base_link_path)
    return articulation, base_link, world_binding


def setup_planner(articulation_path=ARTICULATION_PATH, base_link_path=BASE_LINK_PATH,
                  obstacle_paths=()):
    """Bind the left-arm robot configuration to a graph planner."""
    articulation, base_link, world_binding = setup_robot_world(
        articulation_path, base_link_path, obstacle_paths,
    )
    robot = load_cumotion_robot(
        directory=ROBOT_DIRECTORY,
        urdf_filename="left_arm/robot_fix.urdf",
        xrdf_filename="left_arm.xrdf",
    )
    planner = GraphBasedMotionPlanner(robot, world_binding.get_world_interface())
    return articulation, robot, base_link, world_binding, planner


def read_arm(articulation, robot):
    """Read measured joint positions in the XRDF order, in radians."""
    indices = articulation.get_dof_indices(robot.controlled_joint_names)
    return articulation.get_dof_positions(dof_indices=indices).numpy().flatten()


def plan_arm(setup, target_changes_rad):
    """Plan relative joint changes and return a time-parameterized trajectory."""
    articulation, robot, base_link, world_binding, planner = setup
    names = robot.controlled_joint_names
    start = read_arm(articulation, robot)
    goal = start.copy()
    for joint_name, delta_rad in target_changes_rad.items():
        goal[names.index(joint_name)] += delta_rad

    # Check the goal against the live articulation limits before calling cuMotion.
    indices = articulation.get_dof_indices(names)
    lower, upper = articulation.get_dof_limits(dof_indices=indices)
    if not np.isfinite(goal).all() or np.any(goal < lower.numpy()[0]) or np.any(goal > upper.numpy()[0]):
        raise ValueError("The requested goal is outside the arm's joint limits.")

    # Refresh this before each plan, especially after moving a prop or the G2 base.
    world_binding.get_world_interface().update_world_to_robot_root_transforms(base_link.get_world_poses())
    world_binding.synchronize_transforms()
    path = planner.plan_to_cspace_target(start, goal)
    if path is None:
        raise RuntimeError("cuMotion found no path. Check the start pose, sphere coverage, and clearance.")

    trajectory = path.to_minimal_time_joint_trajectory(
        # Slow limits for the first simulated example.
        max_velocities=np.full(len(names), 0.15),     # rad/s
        max_accelerations=np.full(len(names), 0.3),   # rad/s²
        robot_joint_space=articulation.dof_names,
        active_joints=names,
    )
    print(f"Planned {path.get_waypoints_count()} waypoints, {trajectory.duration:.2f} s.")
    return trajectory, start, goal


def start_playback(articulation, robot, trajectory, start, goal):
    """Apply drive targets during physics steps. Call only after reviewing the plan."""
    global _playback_task
    if _playback_task is not None and not _playback_task.done():
        raise RuntimeError("A G2 planner example is already executing.")
    _playback_task = asyncio.ensure_future(_play_trajectory(articulation, robot, trajectory, start, goal))
    return _playback_task


async def _play_trajectory(articulation, robot, trajectory, start, goal):
    timeline = omni.timeline.get_timeline_interface()
    if not timeline.is_playing() or np.max(np.abs(read_arm(articulation, robot) - start)) > 0.01:
        raise RuntimeError("The arm has moved since planning or the simulation stopped. Plan again.")

    elapsed = 0.0

    def on_physics_step(dt, _context):
        nonlocal elapsed
        elapsed += dt
        # Sample the trajectory at simulation time, including the final target.
        state = trajectory.get_target_state(min(elapsed, trajectory.duration))
        if state is not None and state.joints.positions is not None:
            articulation.set_dof_position_targets(state.joints.positions, dof_indices=state.joints.position_indices)

    callback = SimulationManager.register_callback(on_physics_step, event=IsaacEvents.PRE_PHYSICS_STEP)
    try:
        # Keep the final target briefly so the drives can settle.
        app = omni.kit.app.get_app()
        timeout = max(20.0, 3 * trajectory.duration + 5.0)
        deadline = time.monotonic() + timeout
        while timeline.is_playing() and elapsed < trajectory.duration + 0.5:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Motion did not complete within {timeout:.0f} seconds. "
                                   "Check that physics is stepping.")
            await app.next_update_async()
    finally:
        SimulationManager.deregister_callback(callback)

    if not timeline.is_playing():
        raise RuntimeError("The simulation stopped before the motion completed.")
    measured = read_arm(articulation, robot)
    error_deg = np.rad2deg(np.max(np.abs(measured - goal)))
    print(f"Playback finished. Largest measured joint error: {error_deg:.2f} degrees.")
    return {
        "positions_rad": dict(zip(robot.controlled_joint_names, measured.tolist())),
        "max_error_deg": float(error_deg),
    }


# Example use from the Script Editor (once this directory is on sys.path):
# setup = setup_planner()
# trajectory, start, goal = plan_arm(setup, {"idx24_arm_l_joint4": np.deg2rad(-5)})
# start_playback(setup[0], setup[1], trajectory, start, goal)
#
# To expand the task, pass obstacle_paths=("/World/table/collision",) to
# setup_planner using your actual collision prim paths. For a pose goal, use
# setup[-1].plan_to_pose_target(start, position_world, quaternion_wxyz).
# Replan from a fresh measured state for each move. Add XRDF collision coverage
# for the torso and parked right arm before planning in their vicinity.
