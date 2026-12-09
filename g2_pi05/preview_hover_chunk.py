"""Plot ten predicted G2 tool positions from a saved read-only observation."""

import argparse
import csv
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from record_lift import ARMS, JOINTS


ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "outputs/table_715cm_preview/table_715cm.usda"
URDF = ROOT.parent / "GenieSimAssets/robot/curobo_robot/assets/robot/G2/G2_omnipicker_fixed_dual.urdf"
RIM_POSE = ROOT / "real_rim_pose_rad.json"
STEPS = 10


def build_chain(joints, link):
    """Build the fixed transforms and axes from the G2 base to a jaw center."""
    chain = []
    while link != "base_link":
        joint = joints[link]
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        axis = None
        if joint.get("type") in ("revolute", "continuous", "prismatic"):
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
        chain.append((joint.get("name"), joint.get("type"), transform, axis))
        link = joint.find("parent").get("link")
    return list(reversed(chain))


def tool_position(chain, joints):
    pose = np.eye(4)
    for name, kind, origin, axis in chain:
        pose = pose @ origin
        if kind in ("revolute", "continuous"):
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * joints[name]).as_matrix()
        elif kind == "prismatic":
            pose[:3, 3] += pose[:3, :3] @ (axis * joints[name])
    return pose[:3, 3]


def write_scene(path, scene, paths):
    # Each path is expressed relative to that hand's taught grip point.
    # Anchor it at the matching 92 cm measurement marker in the scene.
    def vector(point):
        return "(" + ", ".join(f"{value:.6f}" for value in point) + ")"

    layer = os.path.relpath(scene.resolve(), path.parent)
    with path.open("w") as out:
        print(f'''#usda 1.0
(
    defaultPrim = "World"
    subLayers = [@{layer}@]
    metersPerUnit = 1
    upAxis = "Z"
)

# The modeled trajectory is referenced to each measured rim pose.
# Hover markers and paths are visual only.
over "World"
{{
    over "HeightCalibration"
    {{''', file=out)
        colors = ((0.15, 0.85, 0.25), (0.25, 0.65, 1.0))
        for side, points, color in zip(("Left", "Right"), paths, colors, strict=True):
            print(f'''        over "Real{side}Grip"
        {{
            def BasisCurves "PredictedPath"
            {{
                uniform token type = "linear"
                int[] curveVertexCounts = [{len(points)}]
                point3f[] points = [{", ".join(map(vector, points))}]
                float[] widths = [0.004] (interpolation = "constant")
                color3f[] primvars:displayColor = [{vector(color)}]
            }}''', file=out)
            for step, xyz in enumerate(points):
                name = "Hover" if step == 0 else f"Target{step:02d}"
                radius = 0.008 if step in (0, len(points) - 1) else 0.004
                print(f'''            def Sphere "{name}"
            {{
                double radius = {radius}
                color3f[] primvars:displayColor = [{vector(color)}]
                double3 xformOp:translate = {vector(xyz)}
                uniform token[] xformOpOrder = ["xformOp:translate"]
            }}''', file=out)
            print("        }", file=out)
        print("    }\n}", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_log", type=Path, help="predictions.jsonl from predict_real_g2.py")
    parser.add_argument("--rim-pose", type=Path, default=RIM_POSE)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.prediction_log.is_file() or args.prediction_log.stat().st_size == 0:
        parser.error(f"No saved predictions at {args.prediction_log}. "
                     "Run predict_real_g2.py successfully before opening the preview.")
    if not args.scene.is_file():
        parser.error(f"Calibration USD not found at {args.scene}.")
    lines = args.prediction_log.read_text().splitlines()
    row = json.loads(lines[-1])
    actions = np.asarray(row["predicted_actions"], dtype=float)[:STEPS]
    if tuple(row["action_names"]) != JOINTS or actions.shape != (STEPS, len(JOINTS)) or not np.isfinite(actions).all():
        parser.error("The prediction must have at least ten finite G2 action rows in the expected joint order.")
    hover = row["measured_joints_rad"]
    rim = json.loads(args.rim_pose.read_text())
    if set(rim) != set(ARMS) or not np.isfinite(list(rim.values())).all():
        parser.error("The rim pose must contain the 14 named arm angles in radians.")

    local_poses = [hover] + [{**hover, **dict(zip(ARMS, action[:len(ARMS)], strict=True))} for action in actions]
    model = ET.parse(URDF).getroot()
    joints = {joint.find("child").get("link"): joint for joint in model.findall("joint")}
    paths = []
    for side in ("l", "r"):
        chain = build_chain(joints, f"gripper_{side}_center_link")
        rim_xyz = tool_position(chain, {**hover, **rim})
        paths.append(np.array([tool_position(chain, pose) - rim_xyz for pose in local_poses]))
    if not np.isfinite(paths).all():
        parser.error("A measured joint angle is nonfinite.")

    args.output.mkdir(parents=True, exist_ok=False)
    write_scene(args.output / "hover_chunk.usda", args.scene, paths)
    with (args.output / "targets.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["step", "left_above_grip_cm", "right_above_grip_cm",
                         "left_drop_from_hover_cm", "right_drop_from_hover_cm"])
        print("Step    Left above grip    Right above grip")
        hover_gaps = np.array([points[0, 2] for points in paths]) * 100
        for step, (left, right) in enumerate(zip(paths[0], paths[1], strict=True)):
            gaps = np.array([left[2], right[2]]) * 100
            writer.writerow([step, *np.round(gaps, 4), *np.round(hover_gaps - gaps, 4)])
            print(f"{step:>4} {gaps[0]:>15.2f} cm {gaps[1]:>15.2f} cm")
    print(f"Step 0 is the measured hover pose. Open {args.output / 'hover_chunk.usda'} in Isaac Sim.")


if __name__ == "__main__":
    main()
