"""Generate a seeded warehouse USD variant and settings for RGB capture."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdRender, UsdShade, Vt


HERE = Path(__file__).resolve().parent
TABLE = "/World/Table"
BIN = "/World/Bin"
FENCE = "/World/Fence"
CAMERAS = ("kHeadColor", "kHandLeftColor", "kHandRightColor")


def randomize_lighting(stage, config, rng):
    """Keep the original fixtures and HDRI, changing the overhead key lights."""
    settings = {}
    for name in ("Overhead1", "Overhead2"):
        light = UsdLux.RectLight.Get(stage, f"/World/Lights/{name}")
        intensity = float(light.GetIntensityAttr().Get() * rng.uniform(*config["intensity_scale"]))
        temperature = float(rng.uniform(*config["temperature_k"]))
        tilt = float(rng.uniform(0, config["tilt_max_deg"]))
        azimuth = float(rng.uniform(0, 360))
        size = float(rng.uniform(*config["size_scale"]))
        radians = np.deg2rad(azimuth)
        rotation = Gf.Rotation(Gf.Vec3d(float(np.cos(radians)), float(np.sin(radians)), 0), tilt)
        light.GetIntensityAttr().Set(intensity)
        light.GetEnableColorTemperatureAttr().Set(True)
        light.GetColorTemperatureAttr().Set(temperature)
        light.GetWidthAttr().Set(light.GetWidthAttr().Get() * size)
        light.GetHeightAttr().Set(light.GetHeightAttr().Get() * size)
        UsdGeom.Xformable(light).AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "visualDR").Set(rotation.GetQuat())
        settings[name] = dict(intensity=intensity, temperature_k=temperature,
                              tilt_deg=tilt, azimuth_deg=azimuth, size_scale=size)
    return settings


def _bounds(stage, path):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"],
                             False, True)
    return cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()


def _set_box(prim, translation, scale):
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, translation)))
    prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(*map(float, scale)))


def rotate_about_joint(local_pose, joint, delta_deg):
    """Apply a revolute joint offset in its parent link frame."""
    axis = joint.GetPrim().GetAttribute("physics:axis").Get()
    direction = {"X": Gf.Vec3d.XAxis(), "Y": Gf.Vec3d.YAxis(), "Z": Gf.Vec3d.ZAxis()}[axis]
    pivot = Gf.Matrix4d().SetRotate(Gf.Quatd(joint.GetLocalRot0Attr().Get()).GetNormalized())
    pivot.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
    return local_pose * pivot.GetInverse() * Gf.Matrix4d().SetRotate(Gf.Rotation(direction, delta_deg)) * pivot


def set_arm_start(stage, choose_angle):
    """Update both the drive targets and the link poses displayed before Play."""
    cache = UsdGeom.XformCache()
    joints = {}
    arm_offsets = {}
    for prim in stage.GetPrimAtPath("/genie/joints").GetChildren():
        joint = UsdPhysics.Joint(prim)
        if not joint:
            continue
        parent, = joint.GetBody0Rel().GetTargets()
        child, = joint.GetBody1Rel().GetTargets()
        joints.setdefault(parent, []).append((joint, child))
        name = prim.GetName()
        if "_arm_l_joint" not in name and "_arm_r_joint" not in name:
            continue
        target = prim.GetAttribute("drive:angular:physics:targetPosition")
        nominal = target.Get()
        revolute = UsdPhysics.RevoluteJoint(prim)
        angle = float(np.clip(choose_angle(name, nominal), revolute.GetLowerLimitAttr().Get(),
                              revolute.GetUpperLimitAttr().Get()))
        arm_offsets[name] = angle - nominal
        target.Set(angle)
        prim.GetAttribute("state:angular:physics:position").Set(angle)
        prim.GetAttribute("state:angular:physics:velocity").Set(0.0)

    def adjust(parent_path, parent_pose, inherited=False):
        old_parent = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent_path))
        for joint, child_path in joints.get(parent_path, ()):
            prim = joint.GetPrim()
            delta = arm_offsets.get(prim.GetName(), 0.0)
            moved = inherited or delta != 0
            child = stage.GetPrimAtPath(child_path)
            old_child = cache.GetLocalToWorldTransform(child)
            local = old_child * old_parent.GetInverse()
            if delta:
                local = rotate_about_joint(local, joint, delta)
            new_pose = local * parent_pose if moved else old_child
            if moved:
                container = cache.GetLocalToWorldTransform(child.GetParent())
                child.GetAttribute("xformOp:transform:startPose").Set(new_pose * container.GetInverse())
            adjust(child_path, new_pose, moved)

    base = stage.GetPrimAtPath("/genie/base_link")
    adjust(base.GetPath(), cache.GetLocalToWorldTransform(base))
    return arm_offsets


def randomize_spatial(stage, config, rng):
    """Perturb placement and the nominal joint start configuration."""
    bin_x, bin_y, yaw, base_x, base_y = (float(rng.uniform(*config[key])) for key in (
        "bin_x_offset_m", "bin_y_offset_m", "bin_yaw_offset_deg",
        "robot_base_x_offset_m", "robot_base_y_offset_m",
    ))
    bin_prim = stage.GetPrimAtPath(BIN)
    position = bin_prim.GetAttribute("xformOp:translate")
    position.Set(position.Get() + Gf.Vec3d(bin_x, bin_y, 0.0))
    rotation = bin_prim.GetAttribute("xformOp:rotateZ")
    rotation.Set(rotation.Get() + yaw)

    base_delta = Gf.Vec3d(base_x, base_y, 0.0)
    robot_position = stage.GetAttributeAtPath("/genie.xformOp:translate")
    robot_position.Set(robot_position.Get() + base_delta)
    # Move the fixed anchor too, otherwise PhysX pulls the base to its old pose.
    anchor = stage.GetAttributeAtPath("/genie/base_link/FixedJoint.physics:localPos0")
    anchor.Set(anchor.Get() + Gf.Vec3f(base_delta))
    arm_offsets = set_arm_start(stage, lambda _, nominal: nominal + rng.uniform(*config["arm_joint_offset_deg"]))
    return dict(bin_xy_offset_m=[bin_x, bin_y], bin_yaw_offset_deg=yaw, bin_yaw_deg=rotation.Get(),
                robot_base_xy_offset_m=[base_x, base_y], robot_base_position_m=list(robot_position.Get()),
                arm_joint_offsets_deg=arm_offsets)


def randomize_layout(stage, config, rng):
    """Update visual and collision geometry together within the same workcell."""
    top = stage.GetPrimAtPath(f"{TABLE}/Top")
    old_dimensions = np.array(top.GetAttribute("xformOp:scale").Get())
    center = np.array(top.GetAttribute("xformOp:translate").Get())
    # X is depth and Y is width. Keep slab thickness and XY center.
    dimensions = old_dimensions.copy()
    dimensions[:2] *= rng.uniform(*config["table_xy_scale"], size=2)
    height_offset = float(rng.uniform(*config["table_height_offset_m"]))
    center[2] += height_offset
    _set_box(top, center, dimensions)
    for index in range(1, 5):
        leg = stage.GetPrimAtPath(f"{TABLE}/Leg{index}")
        pos = np.array(leg.GetAttribute("xformOp:translate").Get())
        size = np.array(leg.GetAttribute("xformOp:scale").Get())
        # Preserve the inset from the nearest tabletop edges.
        pos[:2] += np.sign(pos[:2] - center[:2]) * (dimensions[:2] - old_dimensions[:2]) / 2
        pos[2] += height_offset / 2
        size[2] += height_offset
        if size[2] <= 0 or np.any(abs(pos[:2] - center[:2]) + size[:2]/2 > dimensions[:2]/2):
            raise ValueError("The sampled tabletop dimensions do not support all four legs.")
        _set_box(leg, pos, size)
    tabletop = _bounds(stage, f"{TABLE}/Top")

    bin_prim = stage.GetPrimAtPath(BIN)
    scale_attr = bin_prim.GetAttribute("xformOp:scale")
    if not scale_attr:
        scale_attr = UsdGeom.Xformable(bin_prim).AddScaleOp().GetAttr()
        scale_attr.Set(Gf.Vec3f(1))
    scale = np.array(scale_attr.Get()) * [
        *rng.uniform(*config["bin_xy_scale"], size=2), rng.uniform(*config["bin_z_scale"])
    ]
    if np.any(scale <= 0):
        raise ValueError("Bin dimensions must be positive.")
    scale_attr.Set(Gf.Vec3f(*map(float, scale)))
    translate = bin_prim.GetAttribute("xformOp:translate")
    bin_position = Gf.Vec3d(translate.Get())
    bin_position[2] += (tabletop.GetMax()[2] + config["bin_clearance_m"]
                        - _bounds(stage, f"{BIN}/Colliders/Base").GetMin()[2])
    translate.Set(bin_position)
    grip_offsets = config.get("grasp_height_offset_m")
    grip_height = bin_prim.GetAttribute("pi05:graspHeightAboveTableM")
    if grip_offsets is not None and grip_height:
        grip_height.Set(grip_height.Get() + float(rng.uniform(*grip_offsets)))
    visual = _bounds(stage, f"{BIN}/Visual")
    if any(visual.GetMin()[i] < tabletop.GetMin()[i] or visual.GetMax()[i] > tabletop.GetMax()[i]
           for i in range(2)):
        raise ValueError("The sampled bin footprint extends past the tabletop.")

    fence = stage.GetPrimAtPath(FENCE)
    posts = [p for p in fence.GetChildren() if p.GetName().startswith("Post")]
    positions = np.array([p.GetAttribute("xformOp:translate").Get() for p in posts])
    old_low, old_high = positions[:, :2].min(axis=0), positions[:, :2].max(axis=0)
    front_rear_range = config["fence_gap_offset_m"]
    left_right_range = config.get("fence_side_gap_offset_m", front_rear_range)
    # X is front/rear and Y is left/right. Sample each panel independently.
    minimum, maximum = zip(front_rear_range, left_right_range, strict=True)
    low = old_low - rng.uniform(minimum, maximum)
    high = old_high + rng.uniform(minimum, maximum)
    robot = _bounds(stage, "/genie")
    clearance = config["fence_min_clearance_m"] + max(
        p.GetAttribute("xformOp:scale").Get()[0] / 2 for p in posts
    )
    low = np.minimum(low, np.minimum(list(robot.GetMin())[:2], list(tabletop.GetMin())[:2]) - clearance)
    high = np.maximum(high, np.maximum(list(robot.GetMax())[:2], list(tabletop.GetMax())[:2]) + clearance)
    stretch = (high - low) / (old_high - old_low)

    def move(point):
        xy = low + (np.array(point)[:2] - old_low) * stretch
        return (float(xy[0]), float(xy[1]), point[2])

    for prim in fence.GetChildren():
        if prim.IsA(UsdGeom.Cube):
            size = np.array(prim.GetAttribute("xformOp:scale").Get())
            if prim.GetName().endswith("Rail"):
                axis = np.argmax(size[:2])
                size[axis] *= stretch[axis]
            _set_box(prim, move(prim.GetAttribute("xformOp:translate").Get()), size)
        elif prim.IsA(UsdGeom.BasisCurves):
            points = UsdGeom.BasisCurves(prim).GetPointsAttr()
            points.Set(Vt.Vec3fArray([move(point) for point in points.Get()]))

    return dict(tabletop_dimensions_m=dimensions.tolist(), tabletop_height_m=tabletop.GetMax()[2],
                bin_scale=scale.tolist(), bin_position_m=list(bin_position), bin_visual_dimensions_m=list(visual.GetSize()),
                grip_height_m=float(tabletop.GetMax()[2] + grip_height.Get()) if grip_height else None,
                fence_low_xy_m=low.tolist(), fence_high_xy_m=high.tolist())


def _texture_tile(folder, name, strength, rng):
    """Create a small, subtle finish texture without external assets."""
    grain = rng.uniform(0, 1, (128, 128))
    if name.startswith("satin_steel"):
        grain = 0.8 * grain[:, :1] + 0.2 * grain
    pixels = np.rint(255 * (1 - strength * grain)).astype(np.uint8)
    Image.fromarray(pixels).convert("RGB").save(folder / f"{name}.png")
    return f"./{name}.png"


def _box_visual(stage, cube):
    """Give a cube mesh UVs while preserving any collision on the original."""
    original = UsdGeom.Cube(cube)
    name = f"{cube.GetPath()}Surface"
    mesh = UsdGeom.Mesh.Define(stage, name)
    corners = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
               (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    half = original.GetSizeAttr().Get() / 2
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) * half for p in corners]))
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                                      1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
    mesh.CreateSubdivisionSchemeAttr("none")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
    uv.Set(Vt.Vec2fArray([(0, 0), (1, 0), (1, 1), (0, 1)] * 6))
    mesh.AddTransformOp().Set(original.GetLocalTransformation())
    original.MakeInvisible()
    return mesh.GetPrim()


def _surface(stage, name, color, roughness, metallic, tile):
    path = f"/World/Materials/{name}"
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    uv = UsdShade.Shader.Define(stage, f"{path}/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, f"{path}/ColorTexture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(tile))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, color), 1))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    return material


def set_gray_metal_finish(stage, path, tint=1.0):
    """Keep the texture detail while giving the metal a lighter gray finish."""
    color = UsdShade.Shader.Get(stage, f"{path}/diffuseColor")
    color.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.85*tint, 0.85*tint, 0.85*tint, 1))
    color.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.27, 0.27, 0.27, 0))
    metallic = UsdShade.Shader.Get(stage, f"{path}/metallic")
    metallic.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.65, 0.65, 0.65, 1))


def _import_ambientcg_material(stage, name, asset, tint=1.0, roughness=1.0):
    """Reference the supplied ambientCG PBR material and vary its map strengths."""
    if not asset.is_file():
        raise FileNotFoundError(asset)
    path = f"/World/Materials/{name}"
    material = UsdShade.Material.Define(stage, path)
    relative = os.path.relpath(asset, Path(stage.GetRootLayer().realPath).parent)
    material.GetPrim().GetReferences().AddReference(relative)
    set_gray_metal_finish(stage, path, tint)
    shader = UsdShade.Shader.Get(stage, f"{path}/roughness")
    shader.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(roughness, roughness, roughness, 1))
    # Keep the original table profile. The normal map supplies surface detail.
    UsdShade.Shader.Get(stage, f"{path}/PBRShader").GetInput("displacement").DisconnectSource()
    return material, relative


def randomize_materials(stage, config, rng, folder):
    """Change table and bin finishes while keeping physics materials intact."""
    settings = {}
    tabletop_finishes = config["table_finishes"]
    leg_finishes = config.get("leg_finishes", tabletop_finishes)
    for index, (role, names, finishes) in enumerate((
        ("Tabletop", ("Top",), tabletop_finishes),
        ("Legs", ("Leg1", "Leg2", "Leg3", "Leg4"), leg_finishes),
    )):
        finish = str(rng.choice(finishes))
        preset = config["finishes"][finish]
        tint = float(rng.uniform(*config["tint_scale"]))
        roughness_scale = float(rng.uniform(*config["roughness_scale"]))
        if "usd_asset" in preset:
            asset = HERE / preset["usd_asset"]
            material, relative = _import_ambientcg_material(stage, f"DR{role}", asset, tint, roughness_scale)
            settings[role.lower()] = dict(finish=finish, usd_asset=relative,
                                           tint_scale=tint, roughness_scale=roughness_scale)
        else:
            color = np.clip(np.array(preset["colors"][index]) * tint, 0, 1)
            roughness = float(np.clip(preset["roughness"] * roughness_scale, 0, 1))
            tile = _texture_tile(folder, f"{finish}_{role.lower()}", preset["texture_strength"], rng)
            material = _surface(stage, f"DR{role}", color, roughness, preset["metallic"], tile)
            settings[role.lower()] = dict(finish=finish, color=color.tolist(), roughness=roughness,
                                           metallic=preset["metallic"], texture=tile)
        for name in names:
            mesh = _box_visual(stage, stage.GetPrimAtPath(f"{TABLE}/{name}"))
            UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material)
    shader = UsdShade.Shader.Get(stage, "/World/Materials/DustySlateGrayPlastic/Surface")
    color_hex = config.get("bin_color_hex", "")
    if color_hex:
        if not color_hex.startswith("#") or len(color_hex) != 7:
            raise ValueError("bin_color_hex must use the format #RRGGBB.")
        srgb = np.array([int(color_hex[i:i+2], 16) for i in (1, 3, 5)]) / 255
        # USD Preview Surface expects scene-linear RGB values.
        color = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055)**2.4)
    else:
        color = np.clip(rng.choice(config["bin_colors"]) * rng.uniform(*config["tint_scale"]), 0, 1)
    roughness = float(np.clip(shader.GetInput("roughness").Get() * rng.uniform(*config["roughness_scale"]), 0, 1))
    shader.GetInput("diffuseColor").Set(Gf.Vec3f(*map(float, color)))
    shader.GetInput("roughness").Set(roughness)
    settings["bin"] = dict(color=color.tolist(), roughness=roughness)
    if color_hex:
        settings["bin"]["color_srgb_hex"] = color_hex
    if config.get("fence_usd_asset"):
        material, relative = _import_ambientcg_material(stage, "DRFence", HERE / config["fence_usd_asset"])
        for prim in list(stage.GetPrimAtPath(FENCE).GetChildren()):
            if prim.IsA(UsdGeom.Cube):
                prim = _box_visual(stage, prim)
            elif prim.IsA(UsdGeom.BasisCurves):
                # Project each wire panel onto its own horizontal and vertical axes.
                points = np.asarray(UsdGeom.BasisCurves(prim).GetPointsAttr().Get())
                axis = int(np.argmax(np.ptp(points[:, :2], axis=0)))
                uv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
                uv.Set(Vt.Vec2fArray(points[:, [axis, 2]].tolist()))
            else:
                continue
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        settings["fence"] = {"usd_asset": relative}
    return settings


def _direction(rng):
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def randomize_cameras(stage, config, rng):
    """Perturb only the local mounting poses of the three calibrated RGB views."""
    settings = {}
    cone_deg = config.get("mount_offset_cone_deg", 20)
    if not 0 <= cone_deg < 90 or min(config["mount_offset_m"]) < 0:
        raise ValueError("Camera offset cone must be below 90° and offset distances nonnegative.")
    min_forward = np.cos(np.deg2rad(cone_deg))
    targets = config.get("mount_targets", CAMERAS)
    if not set(targets) <= set(CAMERAS) or len(targets) != len(set(targets)):
        raise ValueError("mount_targets must list distinct G2 RGB camera keys.")
    for key in targets:
        product = UsdRender.Product.Get(stage, f"/Render/G2RGB/{key}")
        path, = product.GetCameraRel().GetTargets()
        camera = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        # Map a uniform sphere sample to a cone. USD cameras look along local
        # -Z, so a forward offset keeps the lens from moving into its housing.
        direction = _direction(rng)
        azimuth = np.arctan2(direction[1], direction[0])
        forward = 1 - (1 - min_forward) * (direction[2] + 1) / 2
        lateral = np.sqrt(1 - forward**2)
        offset = np.array([lateral*np.cos(azimuth), lateral*np.sin(azimuth), -forward])
        offset *= rng.uniform(*config["mount_offset_m"])
        axis = _direction(rng)
        angle = float(rng.uniform(0, config["mount_rotation_max_deg"]))
        nominal = camera.GetLocalTransformation()
        rotation = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(*map(float, axis)), angle))
        pose = rotation * nominal
        pose.SetTranslateOnly(nominal.Transform(Gf.Vec3d(*map(float, offset))))
        camera.MakeMatrixXform().Set(pose)
        settings[key] = dict(local_offset_m=offset.tolist(), local_axis=axis.tolist(), angle_deg=angle)
    return settings


def augment_rgb(image, manifest, camera, frame_index=0):
    """Apply saved, reproducible appearance effects to one uint8 RGB image."""
    parameters = manifest["rgb"].get(camera)
    if not parameters:
        return image
    key = f"{manifest['seed']}:{camera}:{frame_index}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    rgb = np.asarray(image, dtype=np.float32) / 255
    rgb = (rgb - 0.5) * parameters["contrast_scale"] + 0.5
    rgb *= parameters["brightness_scale"]
    length = parameters["blur_length_px"]
    if length > 1 and rng.random() < parameters["blur_probability"]:
        # Approximate mild motion with an image-space line kernel.
        height, width = rgb.shape[:2]
        radius = length // 2
        angle = rng.uniform(0, np.pi)
        cos, sin = np.cos(angle), np.sin(angle)
        padded = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
        blurred = np.zeros_like(rgb)
        for step in range(-radius, radius+1):
            y, x = radius + round(step*sin), radius + round(step*cos)
            blurred += padded[y:y+height, x:x+width]
        rgb = blurred / length
    noise = parameters["noise_std"]
    if noise:
        rgb += rng.normal(0, noise, rgb.shape).astype(np.float32)
    return np.rint(255 * np.clip(rgb, 0, 1)).astype(np.uint8)


def generate_variant(scene, config, seed, output):
    rng = np.random.default_rng(seed)
    baseline = Usd.Stage.Open(str(scene))
    if baseline.GetCompositionErrors():
        raise ValueError(f"Warehouse USD has unresolved dependencies: {scene}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new preview folder: {output}")
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        stage = Usd.Stage.CreateNew(str(folder / "warehouse_variant.usda"))
        root = stage.GetRootLayer()
        root.subLayerPaths = [os.path.relpath(scene, folder)]
        root.customLayerData = baseline.GetRootLayer().customLayerData
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(baseline))
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(baseline))
        layout, lights, materials, cameras, rgb = (
            config[key] for key in ("layout", "lighting", "materials", "cameras", "rgb")
        )
        spatial = config.get("spatial", {})
        spatial_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        manifest = {
            "seed": seed,
            "source_scene": os.path.relpath(scene, folder),
            "spatial": randomize_spatial(stage, spatial, spatial_rng) if spatial.get("enabled") else {},
            "layout": randomize_layout(stage, layout, rng) if layout["enabled"] else {},
            "lighting": randomize_lighting(stage, lights, rng) if lights["enabled"] else {},
            "materials": randomize_materials(stage, materials, rng, folder) if materials["enabled"] else {},
            "cameras": randomize_cameras(stage, cameras, rng) if cameras["enabled"] else {},
            "rgb": {},
        }
        if rgb["enabled"]:
            blur_length = rgb["blur_length_px"]
            if blur_length < 1 or blur_length % 2 != 1 or not 0 <= rgb["blur_probability"] <= 1:
                raise ValueError("RGB blur needs a positive odd pixel length and probability between 0 and 1.")
            for camera in CAMERAS:
                manifest["rgb"][camera] = {
                    **{key: float(rng.uniform(*rgb[key])) for key in
                       ("brightness_scale", "contrast_scale", "noise_std")},
                    "blur_probability": rgb["blur_probability"],
                    "blur_length_px": blur_length,
                }
        root.Save()
        (folder / "randomization.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # The Isaac Sim container runs as a different user and reads the preview.
        folder.chmod(0o755)
        folder.rename(output)
    return output / "warehouse_variant.usda"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=HERE.parent / "warehouse_scene.usda")
    parser.add_argument("--config", type=Path, default=HERE / "config.toml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = tomllib.loads(args.config.read_text())
        variant = generate_variant(args.scene.resolve(), config, args.seed, args.output.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(variant)


if __name__ == "__main__":
    main()
