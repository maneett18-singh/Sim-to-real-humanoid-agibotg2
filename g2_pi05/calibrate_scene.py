"""Fit the π₀.₅ warehouse scene to the measured starting heights."""

import argparse
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from domain_randomization.visual_domain_randomization import (
    BIN, TABLE, _bounds, _set_box, rotate_about_joint, set_arm_start,
)


ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "warehouse_scene.usda"
TOOLS = ("/genie/gripper_l_center_link", "/genie/gripper_r_center_link")
TABLE_HEIGHT_M = 0.715
GRIP_HEIGHT_M = 0.920
JAW_START_HEIGHTS_M = (1.210, 1.220)


def set_table_height(stage):
    offset = TABLE_HEIGHT_M - _bounds(stage, f"{TABLE}/Top").GetMax()[2]
    top = stage.GetPrimAtPath(f"{TABLE}/Top")
    position = top.GetAttribute("xformOp:translate")
    position.Set(position.Get() + Gf.Vec3d(0, 0, offset))
    for index in range(1, 5):
        leg = stage.GetPrimAtPath(f"{TABLE}/Leg{index}")
        center = np.array(leg.GetAttribute("xformOp:translate").Get())
        dimensions = np.array(leg.GetAttribute("xformOp:scale").Get())
        center[2] += offset / 2
        dimensions[2] += offset
        _set_box(leg, center, dimensions)
    position = stage.GetPrimAtPath(BIN).GetAttribute("xformOp:translate")
    position.Set(position.Get() + Gf.Vec3d(0, 0, offset))


def rotation(matrix):
    # Gf matrices use row vectors and SciPy uses column vectors.
    return Rotation.from_matrix(np.asarray(matrix)[:3, :3].T)


def fit_arm(stage, joint_by_child, tool, height_m):
    cache = UsdGeom.XformCache()
    tool_pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(tool))
    tool_rotation_inverse = rotation(tool_pose).inv()
    goal = np.asarray(tool_pose.ExtractTranslation()).copy()
    goal[2] = height_m
    chain = []
    limits = []
    child = Sdf.Path(tool)
    while child in joint_by_child:
        joint = joint_by_child[child]
        parent, = joint.GetBody0Rel().GetTargets()
        parent_pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))
        child_pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))
        local_pose = child_pose * parent_pose.GetInverse()
        prim = joint.GetPrim()
        name = prim.GetName()
        arm_joint = prim.IsA(UsdPhysics.RevoluteJoint) and "_arm_" in name
        if arm_joint:
            revolute = UsdPhysics.RevoluteJoint(prim)
            limits.append((name, prim.GetAttribute("drive:angular:physics:targetPosition").Get(),
                           revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get()))
        chain.append((joint, local_pose, name if arm_joint else None))
        child = parent
    base_pose = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(child))
    if len(limits) != 7:
        raise RuntimeError(f"Expected seven controlled joints in the chain for {tool}.")
    names, start, lower, upper = zip(*limits, strict=True)
    start = np.array(start)

    def residual(offset_deg):
        offsets = dict(zip(names, offset_deg, strict=True))
        pose = base_pose
        for joint, local_pose, name in reversed(chain):
            local = rotate_about_joint(local_pose, joint, float(offsets[name])) if name else local_pose
            pose = local * pose
        xyz_error = np.asarray(pose.ExtractTranslation()) - goal
        orientation_error = (tool_rotation_inverse * rotation(pose)).as_rotvec()
        # Preserve XY and orientation while keeping the result near the original joint pose.
        return np.r_[xyz_error, 0.1 * orientation_error, 0.001 * np.deg2rad(offset_deg)]

    offset = least_squares(residual, np.zeros(len(start)), bounds=(lower - start, upper - start),
                           diff_step=1e-4, max_nfev=200).x
    if np.linalg.norm(residual(offset)[:3]) > 0.001:
        raise RuntimeError(f"Could not fit the requested starting height for {tool} within 1 mm.")
    return dict(zip(names, start + offset, strict=True))


def calibrate(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Use a new scene path: {output}")
    baseline = Usd.Stage.Open(str(SCENE))
    stage = Usd.Stage.CreateInMemory()
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [str(SCENE)]
    layer.customLayerData = baseline.GetRootLayer().customLayerData
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    set_table_height(stage)

    table_z = _bounds(stage, f"{TABLE}/Top").GetMax()[2]
    rim_z = _bounds(stage, f"{BIN}/Visual").GetMax()[2]
    if not np.isclose(table_z, TABLE_HEIGHT_M, atol=1e-6) or not table_z < GRIP_HEIGHT_M <= rim_z:
        raise RuntimeError(f"Expected a 71.5 cm table and a 92 cm target within the bin. "
                           f"Got tabletop {table_z:.3f} m and CAD rim {rim_z:.3f} m.")
    stage.GetPrimAtPath(BIN).CreateAttribute(
        "pi05:graspHeightAboveTableM", Sdf.ValueTypeNames.Double
    ).Set(GRIP_HEIGHT_M - table_z)

    joint_by_child = {}
    for prim in stage.GetPrimAtPath("/genie/joints").GetChildren():
        joint = UsdPhysics.Joint(prim)
        if joint:
            child, = joint.GetBody1Rel().GetTargets()
            joint_by_child[child] = joint
    targets = {}
    for tool, height in zip(TOOLS, JAW_START_HEIGHTS_M, strict=True):
        targets.update(fit_arm(stage, joint_by_child, tool, height))
    set_arm_start(stage, lambda name, nominal: targets.get(name, nominal))
    cache = UsdGeom.XformCache()
    for tool, height in zip(TOOLS, JAW_START_HEIGHTS_M, strict=True):
        actual = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(tool)).ExtractTranslation()[2]
        if abs(actual - height) > 0.001:
            raise RuntimeError(f"The composed jaw height for {tool} is {actual:.4f} m, expected {height:.4f} m.")
        print(f"{tool}: {actual * 100:.2f} cm")

    # Keep the exported scene relative to its original assets.
    layer.subLayerPaths = [os.path.relpath(SCENE, output.parent)]
    layer.Export(str(output))
    print(f"Tabletop {table_z * 100:.2f} cm. Planned grip {GRIP_HEIGHT_M * 100:.2f} cm.")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "warehouse_real_matched.usda")
    calibrate(parser.parse_args().output.resolve())
