"""Build fresh warehouse and out-of-distribution validation scenes."""

import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

from domain_randomization.visual_domain_randomization import (
    _box_visual, _surface, generate_variant,
)

ROOT = Path(__file__).resolve().parent


def different_scene(config, rng):
    """Keep the original bin geometry, optics, and physics materials."""
    config = copy.deepcopy(config)

    def offset(low, high):
        return [low, high] if rng.integers(2) else [-high, -low]

    config["spatial"].update(
        bin_x_offset_m=offset(.023, .045), bin_y_offset_m=offset(.022, .042),
        bin_yaw_offset_deg=offset(4, 7), robot_base_x_offset_m=offset(.03, .048),
        robot_base_y_offset_m=offset(.03, .048), arm_joint_offset_deg=offset(1.5, 2.5),
    )
    config["layout"].update(table_xy_scale=[1.06, 1.11], table_height_offset_m=offset(.025, .04),
                            fence_gap_offset_m=[.30, .45], fence_side_gap_offset_m=[.30, .45])
    config["lighting"].update(intensity_scale=[.48, .64], temperature_k=[2850, 3600],
                              size_scale=[.48, .70])
    colors = ("#ab3929", "#145abc", "#17865d")
    materials = config["materials"]
    materials.update(bin_color_hex=str(rng.choice(colors)), table_finishes=["wood_grain"],
                     leg_finishes=["safety_yellow"], fence_usd_asset="", roughness_scale=[.62, .77])
    materials["finishes"].update(
        wood_grain=dict(colors=[[.52, .26, .10], [.28, .12, .06]], roughness=.66,
                        metallic=0, texture_strength=.18),
        safety_yellow=dict(colors=[[.66, .35, .02], [.76, .46, .025]], roughness=.34,
                           metallic=.12, texture_strength=.28),
    )
    return config


def add_room(scene, rng):
    stage = Usd.Stage.Open(str(scene))
    stage.GetPrimAtPath("/World/Lights/WarehouseHDRI").SetActive(False)
    fill = UsdLux.DomeLight.Define(stage, "/World/Lights/OodFill")
    fill.CreateIntensityAttr().Set(300)
    fill.CreateColorAttr().Set(Gf.Vec3f(.90, .95, 1))
    # This backdrop is outside the workcell. It adds RGB geometry without
    # adding collision surfaces or moving either wrist or the head camera.
    UsdGeom.Xform.Define(stage, "/World/OodRoom")
    x, y = np.meshgrid(np.arange(128), np.arange(128))
    rng_noise = rng.normal(0, .04, (128, 128))
    room = {
        "Floor": ((0, 0, -.045), (9, 9, .06), (.28, .36, .44),
                  .74 + .14 * ((x//16 + y//16) % 2)),
        "BackWall": ((3, 0, 1.6), (.08, 8, 3.2), (.20, .37, .39),
                     np.where(y % 16 < 2, .38, .92)),
        "LeftWall": ((0, 3.5, 1.6), (7, .08, 3.2), (.36, .25, .16),
                     np.where(y % 16 < 2, .38, .92)),
        "RightWall": ((0, -3.5, 1.6), (7, .08, 3.2), (.36, .25, .16),
                      np.where(y % 16 < 2, .38, .92)),
    }
    for name, (position, dimensions, color, pattern) in room.items():
        tile = f"ood_{name.lower()}.png"
        Image.fromarray((255 * np.clip(pattern + rng_noise, 0, 1)).astype(np.uint8)).convert(
            "RGB").save(scene.parent / tile)
        cube = UsdGeom.Cube.Define(stage, f"/World/OodRoom/{name}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*position))
        cube.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        material = _surface(stage, f"Ood{name}", color, .86, 0, f"./{tile}")
        UsdShade.MaterialBindingAPI.Apply(_box_visual(stage, cube.GetPrim())).Bind(material)

    grain = .68 + .18 * np.sin(.6 * y + 3 * np.sin(.05 * x)) + rng_noise
    Image.fromarray((255 * np.clip(grain, 0, 1)).astype(np.uint8)).convert("RGB").save(
        scene.parent / "wood_grain_tabletop.png")
    fence = UsdShade.Shader.Get(stage, "/World/Materials/FenceWire/Surface")
    fence.GetInput("diffuseColor").Set(Gf.Vec3f(.055, .27, .23))
    fence.GetInput("metallic").Set(.15)
    stage.GetRootLayer().Save()


def make_scene(kind, config, seed, folder, *, base_scene=None):
    if config["cameras"]["enabled"]:
        raise ValueError("Validation requires the original calibrated camera mounts.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
    selected = different_scene(config, rng) if kind == "ood" else config
    scene = generate_variant(base_scene or ROOT / "warehouse_scene.usda", selected, seed, folder)
    if kind == "ood":
        add_room(scene, rng)
    manifest_path = folder / "randomization.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["scenario"] = kind
    (folder / "validation_config.json").write_text(json.dumps(selected, indent=2) + "\n")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return scene
