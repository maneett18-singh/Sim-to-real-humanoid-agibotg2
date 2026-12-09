"""Plan to the saved left-arm joint pose in the open Isaac Sim session."""

import argparse
import math
from pathlib import Path

def read_pick_pose(path):
    """Read the seven left-arm angles from the robot's named pose snapshot."""
    from gdk_scripts.g2_endpoint import LEFT

    angles = {}
    for line in path.read_text().splitlines():
        name, _, value = line.partition(":")
        name = name.strip()
        if name not in LEFT:
            continue
        angle, units = value.split()
        angle = float(angle)
        if name in angles or units != "rad" or not math.isfinite(angle):
            raise ValueError(f"Expected one finite angle in radians for {name}.")
        angles[name] = angle
    missing = set(LEFT) - angles.keys()
    if missing:
        raise ValueError(f"Missing left-arm joints: {', '.join(sorted(missing))}")
    return angles


def plan_pick_pose(helper_path, target, execute):
    import importlib.util
    import sys

    previous = sys.modules.get("g2_planner_template")
    for name in ("_playback_task", "_follow_task"):
        task = getattr(previous, name, None)
        if task is not None and not task.done():
            raise RuntimeError("A G2 move or follow session is already running.")

    spec = importlib.util.spec_from_file_location("g2_planner_template", helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    sys.modules[spec.name] = helper

    setup = helper.setup_planner()
    articulation, robot, *_ = setup
    current = helper.read_arm(articulation, robot)
    names = robot.controlled_joint_names
    if set(names) != set(target):
        raise RuntimeError("The planner must be configured for the seven left-arm joints.")

    # The file contains absolute angles. The existing helper expects changes
    # relative to the arm's measured starting angles, in radians.
    changes = {name: target[name] - angle for name, angle in zip(names, current)}
    for name, angle in zip(names, current):
        print(f"{name}: {angle:+.4f} → {target[name]:+.4f} rad ({math.degrees(changes[name]):+.2f}°)")
    if max(abs(delta) for delta in changes.values()) < math.radians(0.05):
        print("The left arm is already at the saved pick pose (within 0.05°).")
        return

    trajectory, start, goal = helper.plan_arm(setup, changes)
    if execute:
        helper.start_playback(articulation, robot, trajectory, start, goal)
        print("Pick-pose playback started.")


def main():
    from run_g2_left_arm import check_tracking, send_code, wait_for_playback

    script = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-file", type=Path, default=script.parent / "gdk_scripts/pick_pose.txt")
    parser.add_argument("--execute", action="store_true", help="Play the planned motion in Isaac Sim.")
    args = parser.parse_args()
    try:
        target = read_pick_pose(args.pose_file)
    except (OSError, ValueError) as error:
        parser.error(f"{args.pose_file}: {error}")

    helper_path = script.with_name("g2_planner_template.py")
    output = send_code(f"""
from pathlib import Path

script = Path({str(script)!r})
scope = {{"__name__": "g2_pick_pose_remote"}}
exec(compile(script.read_text(), str(script), "exec"), scope)
scope["plan_pick_pose"]({str(helper_path)!r}, {target!r}, {args.execute!r})
""")
    print(output, end="", flush=True)
    if args.execute and "Pick-pose playback started." in output.splitlines():
        measured = wait_for_playback(timeout=180)
        print(f"Largest measured left-arm error: {measured['max_error_deg']:.2f}°.")
        check_tracking(measured)


if __name__ == "__main__":
    main()
