from isaacsim.core.experimental.prims import XformPrim
from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
from isaacsim.robot_motion.cumotion import RmpFlowController
from isaacsim.robot_motion.experimental import motion_generation as mg

import g2_planner_template as helper

arm, robot, base_link, binding, _ = helper.setup_planner()
goal = XformPrim("/World/Goal")
world = binding.get_world_interface()
joints = arm.dof_names
sites = robot.robot_description.tool_frame_names()
tool = "gripper_l_center_link"

controller = RmpFlowController(
    cumotion_robot=robot,
    cumotion_world_interface=world,
    robot_joint_space=joints,
    robot_site_space=sites,
    tool_frame=tool,
    rmp_flow_configuration_filename="rmp_flow.yaml",
)


def read_state_and_goal():
    # Keep the world and robot base transforms current.
    world.update_world_to_robot_root_transforms(base_link.get_world_poses())
    binding.synchronize_transforms()

    measured = mg.RobotState(
        joints=mg.JointState.from_name(
            robot_joint_space=joints,
            positions=(joints, arm.get_dof_positions()),
            velocities=(joints, arm.get_dof_velocities()),
        )
    )
    position, orientation = goal.get_world_poses()
    target = mg.RobotState(
        sites=mg.SpatialState.from_name(
            spatial_space=sites,
            positions=([tool], position),
            orientations=([tool], orientation),
        )
    )
    return measured, target


measured, target = read_state_and_goal()
if not controller.reset(measured, target, t=0.0):
    raise RuntimeError("RMPflow could not initialize from the current G2 state.")

sim_time = 0.0


def step(dt, _context):
    global sim_time
    sim_time += dt
    measured, target = read_state_and_goal()
    command = controller.forward(measured, target, t=sim_time)
    if command is not None and command.joints is not None:
        if command.joints.positions is not None:
            arm.set_dof_position_targets(
                command.joints.positions,
                dof_indices=command.joints.position_indices,
            )


callback = SimulationManager.register_callback(
    step, event=IsaacEvents.PRE_PHYSICS_STEP
)


def stop():
    SimulationManager.deregister_callback(callback)