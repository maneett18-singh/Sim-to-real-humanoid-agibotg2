"""Preview or replay a simulated two-arm path on a G2 with an empty workspace."""

import argparse
import json
import math
from pathlib import Path
import time


ARMS = [f"idx{prefix}{i}_arm_{side}_joint{i}"
        for prefix, side in ((2, "l"), (6, "r")) for i in range(1, 8)]
FIXED = [f"idx0{i}_body_joint{i}" for i in range(1, 6)] + [f"idx1{i}_head_joint{i}" for i in range(1, 4)]
START_TOLERANCE = math.radians(1)
TRACK_TOLERANCE = math.radians(0.75)
MAX_STEP = math.radians(5)
WAYPOINT_SPACING = math.radians(1.5)
JOINT_SPEED = 0.1  # rad/s, as used in the existing GDK endpoint bridge.


def max_error(first, second):
    return max(abs(a - b) for a, b in zip(first, second))


def load_trajectory(path):
    data = json.loads(path.read_text())
    names = data["joint_names"]
    if len(names) != 14 or set(names) != set(ARMS):
        raise ValueError("Expected 14 named arm joints.")
    fixed = data["fixed_joints_rad"]
    if set(fixed) != set(FIXED) or not all(math.isfinite(value) for value in fixed.values()):
        raise ValueError("Expected finite torso and head starting positions.")
    order = [names.index(name) for name in ARMS]
    samples = data["waypoints"]
    if len(samples) < 2:
        raise ValueError("Trajectory has no motion samples.")
    waypoints = []
    previous_time = -math.inf
    for row in samples:
        timestamp = row["time_s"]
        if not math.isfinite(timestamp) or timestamp <= previous_time:
            raise ValueError("Trajectory timestamps must be finite and increasing.")
        previous_time = timestamp
        positions = row["radians"]
        if len(positions) != 14 or not all(math.isfinite(value) for value in positions):
            raise ValueError("Waypoint must contain 14 finite joint angles.")
        ordered = [positions[i] for i in order]
        if not waypoints or max_error(ordered, waypoints[-1][1]) >= WAYPOINT_SPACING:
            waypoints.append((row["phase"], ordered))
    final = [samples[-1]["radians"][i] for i in order]
    if max_error(final, waypoints[-1][1]) > 1e-6:
        waypoints.append((samples[-1]["phase"], final))
    if len(waypoints) < 2 or any(max_error(a[1], b[1]) > MAX_STEP for a, b in zip(waypoints, waypoints[1:])):
        raise ValueError("Trajectory needs motion and adjacent waypoints no more than 5° apart.")
    return fixed, waypoints


def read_positions(robot):
    status = robot.get_whole_body_status()
    for side in ("left", "right"):
        if status[f"{side}_arm_estop"] or status[f"{side}_arm_error"]:
            raise RuntimeError(f"The {side} arm reports an E-stop or fault.")
    joints = robot.get_joint_states()["states"]
    current = {joint["name"]: float(joint["position"]) for joint in joints}
    if any(name not in current or not math.isfinite(current[name]) for name in ARMS + FIXED):
        raise RuntimeError("Missing or invalid arm, torso, or head feedback.")
    return current


def check_fixed(current, fixed):
    worst = max(fixed, key=lambda name: abs(current[name] - fixed[name]))
    error = abs(current[worst] - fixed[worst])
    if error > START_TOLERANCE:
        raise RuntimeError(f"{worst} differs from the simulated reference by {math.degrees(error):.2f}°.")


def replay(robot, fixed, waypoints):
    for index, (phase, target) in enumerate(waypoints[1:], 1):
        current = read_positions(robot)
        check_fixed(current, fixed)
        if max_error([current[name] for name in ARMS], target) > MAX_STEP:
            raise RuntimeError(f"Waypoint {index} exceeds the 5° measured step limit.")
        if robot.move_arm_joint(target, [JOINT_SPEED] * len(ARMS), 2) != 0:
            raise RuntimeError(f"GDK rejected waypoint {index}.")
        deadline = time.monotonic() + 5.0
        while True:
            current = read_positions(robot)
            check_fixed(current, fixed)
            error = max_error([current[name] for name in ARMS], target)
            if error <= TRACK_TOLERANCE:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Waypoint {index} tracking timed out at {math.degrees(error):.2f}° error.")
            time.sleep(0.05)
        print(f"Waypoint {index}/{len(waypoints) - 1} ({phase})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--execute", action="store_true", help="Send arm waypoints after a local confirmation")
    args = parser.parse_args()
    fixed, waypoints = load_trajectory(args.trajectory)

    import agibot_gdk as gdk

    if gdk.gdk_init() != gdk.GDKRes.kSuccess:
        raise SystemExit("GDK initialization failed.")
    try:
        robot = gdk.Robot()
        time.sleep(2)
        current = read_positions(robot)
        check_fixed(current, fixed)
        start_error = max_error([current[name] for name in ARMS], waypoints[0][1])
        print(f"{len(waypoints) - 1} moves. Maximum arm start error {math.degrees(start_error):.2f}°.", flush=True)
        if start_error > START_TOLERANCE:
            raise RuntimeError("Match the measured arm start pose within 1° before playback.")
        if not args.execute:
            print("Preview passed. Read-only mode.")
            return
        if input("Confirm empty workspace, open grippers and accessible E-stop. Type MOVE: ").strip() != "MOVE":
            return
        current = read_positions(robot)
        check_fixed(current, fixed)
        if max_error([current[name] for name in ARMS], waypoints[0][1]) > START_TOLERANCE:
            raise RuntimeError("The arm start pose changed during confirmation.")
        replay(robot, fixed, waypoints)
    except KeyboardInterrupt:
        raise SystemExit("Playback interrupted. Use the physical E-stop if the last commanded move is still active.")
    finally:
        gdk.gdk_release()


if __name__ == "__main__":
    main()
