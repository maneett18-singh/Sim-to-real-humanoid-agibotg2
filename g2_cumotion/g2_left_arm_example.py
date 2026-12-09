"""Plan a visible left-elbow move from the G2's current pose in Isaac Sim."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

# Load by file path. The Isaac Sim user can traverse this folder and read the file.
helper_file = Path("/home/administrator/Maneet/physical_ai/g2_cumotion/g2_planner_template.py")
previous_helper = sys.modules.get("g2_planner_template")
for task_name in ("_playback_task", "_follow_task"):
    previous_task = getattr(previous_helper, task_name, None)
    if previous_task is not None and not previous_task.done():
        raise RuntimeError("The previous G2 move or follow session is still running.")
# Reload the helper so edits take effect in the open Isaac Sim session.
spec = importlib.util.spec_from_file_location("g2_planner_template", helper_file)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
sys.modules[spec.name] = helper

ARTICULATION_PATH = "/genie"         # Change this if your Stage shows a different path.
BASE_LINK_PATH = f"{ARTICULATION_PATH}/base_link"
ELBOW = "idx24_arm_l_joint4"
TARGET_DEG = -35                    # Absolute elbow target, in degrees.
RETURN_DEG = 0                      # Run again from the target to return here.
EXECUTE = False                    # Run once to plan. Set True to plan and play back.

# Use a robot-only stage with room around the left arm. The empty obstacle
# list leaves the planning world empty for this first test.
setup = helper.setup_planner(articulation_path=ARTICULATION_PATH, base_link_path=BASE_LINK_PATH)
articulation, robot, *_ = setup
elbow_index = robot.controlled_joint_names.index(ELBOW)
current = helper.read_arm(articulation, robot)[elbow_index]
target = RETURN_DEG if abs(np.rad2deg(current) - TARGET_DEG) < 5 else TARGET_DEG
trajectory, start, goal = helper.plan_arm(setup, {ELBOW: np.deg2rad(target) - current})

print(f"{ELBOW}: {np.rad2deg(start[elbow_index]):.1f}° → {np.rad2deg(goal[elbow_index]):.1f}°")
start_playback = helper.start_playback
if EXECUTE:
    start_playback(articulation, robot, trajectory, start, goal)
