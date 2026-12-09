"""Preview or execute the saved G2 arm pose from the robot's GDK shell."""

import argparse
import math
import time

import agibot_gdk as gdk


TARGET = {
    "idx21_arm_l_joint1": -0.2734,
    "idx22_arm_l_joint2": -1.0131,
    "idx23_arm_l_joint3": 0.1811,
    "idx24_arm_l_joint4": -0.8359,
    "idx25_arm_l_joint5": -0.1213,
    "idx26_arm_l_joint6": 0.0880,
    "idx27_arm_l_joint7": -1.0889,
    "idx61_arm_r_joint1": 0.0488,
    "idx62_arm_r_joint2": -1.1641,
    "idx63_arm_r_joint3": 0.6402,
    "idx64_arm_r_joint4": -0.6174,
    "idx65_arm_r_joint5": -0.6092,
    "idx66_arm_r_joint6": 0.0653,
    "idx67_arm_r_joint7": 1.2942,
}
 

def read_arm_positions(robot):
    snapshot = robot.get_joint_states() or {}
    positions = {joint["name"]: joint["position"] for joint in snapshot.get("states", [])}
    missing = [name for name in TARGET if name not in positions or not math.isfinite(positions[name])]
    if missing:
        raise SystemExit(f"Missing or invalid position feedback: {', '.join(missing)}")
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Send the pose to the physical G2.")
    args = parser.parse_args()
    if gdk.gdk_init() != gdk.GDKRes.kSuccess:
        raise SystemExit("GDK initialization failed.")

    try:
        robot = gdk.Robot()
        time.sleep(2)
        current = read_arm_positions(robot)
        for name, target in TARGET.items():
            print(f"{name}: {current[name]:+.4f} -> {target:+.4f} rad")
        if not args.execute:
            return

        status = robot.get_whole_body_status()
        for side in ("left", "right"):
            if status[f"{side}_arm_estop"] or status[f"{side}_arm_error"]:
                raise SystemExit(f"{side.capitalize()} arm reports an E-stop or fault.")

        # GDK expects left joints 1–7, then right joints 1–7. Group 2 selects both arms.
        result = robot.move_arm_joint(list(TARGET.values()), [0.1] * len(TARGET), 2)
        if result != 0:
            raise SystemExit(f"GDK arm move returned {result}.")

        time.sleep(0.25)
        measured = read_arm_positions(robot)
        max_error = max(abs(measured[name] - target) for name, target in TARGET.items())
        print(f"Largest measured joint error: {max_error:.4f} rad")
        if max_error > 0.02:
            raise SystemExit("Measured pose is outside the 0.02 rad tolerance.")
    finally:
        gdk.gdk_release()


if __name__ == "__main__":
    main()
