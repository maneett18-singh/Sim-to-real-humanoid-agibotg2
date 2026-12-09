"""Robot-side one-shot endpoint executor. Receives one request over SSH."""

import json
import math
import runpy
import sys
import time
from pathlib import Path

LEFT = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
RIGHT = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
MAX_STEP = math.radians(5)
START_TOLERANCE = math.radians(2)


def left_angles(values):
    if set(values) != set(LEFT):
        raise SystemExit("Expected exactly the seven named G2 left-arm joints.")
    result = {name: float(values[name]) for name in LEFT}
    if not all(math.isfinite(value) for value in result.values()):
        raise SystemExit("The endpoint contains a nonfinite joint position.")
    return result


def motion_checks(robot, current, start, target):
    status = robot.get_whole_body_status()
    for side in ("left", "right"):
        if status[f"{side}_arm_estop"] or status[f"{side}_arm_error"]:
            raise SystemExit(f"The {side} arm reports an E-stop or fault.")
    start_error = max(abs(current[name] - start[name]) for name in LEFT)
    if start_error > START_TOLERANCE:
        raise SystemExit(f"Real and simulated left-arm start poses differ by {math.degrees(start_error):.1f}°. "
                         "Match the start poses and plan again.")
    max_step = max(abs(target[name] - current[name]) for name in LEFT)
    if max_step > MAX_STEP:
        raise SystemExit(f"The largest joint change is {math.degrees(max_step):.1f}°. "
                         "Choose a closer goal for the first move. The limit is 5° per joint.")


def main():
    request = json.loads(sys.stdin.readline())
    state_only = request.get("state_only") is True
    if not state_only:
        start = left_angles(request["start_rad"])
        target = left_angles(request["goal_rad"])
        execute = request["execute"] is True

    # Reuse the robot's installed script to read joint feedback by name.
    source = Path.home() / "workspace/my_scripts/move_arms_to_pose.py"
    existing = runpy.run_path(str(source))
    gdk = existing["gdk"]
    read_arm_positions = existing["read_arm_positions"]

    if gdk.gdk_init() != gdk.GDKRes.kSuccess:
        raise SystemExit("GDK initialization failed.")
    try:
        robot = gdk.Robot()
        time.sleep(2)
        current = read_arm_positions(robot)
        if state_only:
            positions = {name: float(current[name]) for name in LEFT + RIGHT}
            print("G2_ARM_STATE " + json.dumps(positions, allow_nan=False), flush=True)
            return
        print("Joint                    Real now     Sim start    Target       Change")
        for name in LEFT:
            change = math.degrees(target[name] - current[name])
            print(f"{name:23s}  {current[name]:+8.4f}    {start[name]:+8.4f}    "
                  f"{target[name]:+8.4f}    {change:+6.1f}°")
        print("Angles are in radians. Changes are in degrees.")
        motion_checks(robot, current, start, target)
        if not execute:
            print("Preview passed the start-pose, fault, and 5° step checks.")
            return

        print("G2_WAIT_FOR_CONFIRMATION", flush=True)
        if sys.stdin.readline().strip() != "MOVE":
            print("Cancelled.")
            return
        # Read both arms again immediately before the request. Group 2 takes
        # 14 angles. The right-arm targets are its live measured pose.
        current = read_arm_positions(robot)
        motion_checks(robot, current, start, target)
        positions = [target[name] for name in LEFT] + [current[name] for name in RIGHT]
        result = robot.move_arm_joint(positions, [0.1] * len(positions), 2)
        if result != 0:
            raise SystemExit(f"GDK arm move returned {result}.")

        deadline = time.monotonic() + 10
        while True:
            measured = read_arm_positions(robot)
            error = max(abs(measured[name] - target[name]) for name in LEFT)
            if error <= 0.02:
                print(f"Left arm reached target. Largest measured error: {error:.4f} rad.")
                break
            if time.monotonic() >= deadline:
                raise SystemExit(f"Left arm target was not confirmed. Latest error: {error:.4f} rad.")
            time.sleep(0.1)
    finally:
        gdk.gdk_release()


if __name__ == "__main__":
    main()
