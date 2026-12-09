"""Record the measured two-arm path from a completed simulated lift."""

async def record_arm_trajectory(sequence, follow_goals, helper, articulation,
                                base_link, binding, goals, stage_is_current):
    names = [name for robot, _, _ in goals for name in robot.controlled_joint_names]
    fixed_names = [name for name in articulation.dof_names if "_body_joint" in name or "_head_joint" in name]
    arm_ids = articulation.get_dof_indices(names)
    fixed_ids = articulation.get_dof_indices(fixed_names)
    fixed_angles = articulation.get_dof_positions(dof_indices=fixed_ids).numpy().reshape(-1).tolist()
    waypoints = []
    completed = False

    def step(elapsed, dt):
        nonlocal completed
        angles = articulation.get_dof_positions(dof_indices=arm_ids).numpy().reshape(-1).tolist()
        waypoints.append({"time_s": elapsed, "phase": sequence.phase, "radians": angles})
        targets = sequence.step(elapsed, dt)
        completed = sequence.phase == "hold"
        return targets

    await follow_goals(helper, articulation, base_link, binding, goals, True,
                       lambda: not completed and stage_is_current(),
                       target_pose=sequence.target_pose, extra_targets=step)
    if not completed:
        raise RuntimeError("The simulated lift ended before hold. No trajectory was exported.")
    helper._follow_status = f"Recorded {len(waypoints)} measured arm waypoints."
    return {"joint_names": names, "fixed_joints_rad": dict(zip(fixed_names, fixed_angles)),
            "waypoints": waypoints}
