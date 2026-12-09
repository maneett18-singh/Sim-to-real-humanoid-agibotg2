"""Apply materials and lighting from an ACT training episode to a cuMotion USD."""

import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


ROOT = Path(__file__).resolve().parent
ACT_SPLIT = ROOT.parent / "g2_act_training/outputs/act_g2_54_v1/dataset_split.json"
DEFAULT_SCENE = ROOT / "outputs/cumotion_grasp_lift/grouped_100/episode_000000/scene.usda"
LOOK_LAYER = "act_appearance.usda"
MATERIAL_PATH = "/World/Materials"
LOOK_PATHS = [f"{MATERIAL_PATH}/{name}" for name in ("Table", "Frame", "Floor", "Wall", "Bin")]
LOOK_PATHS += ["/World/Dome", "/World/AreaLight"]


def apply_appearance(scene_path, source_path, episode, tiled_floor):
    scene = Usd.Stage.Open(str(scene_path))
    source = Usd.Stage.Open(str(source_path))
    look = Usd.Stage.CreateInMemory()
    layer = look.GetRootLayer()
    layer.customLayerData = {"actTrainingEpisode": episode, "sourceScene": str(source_path)}

    # Copy only appearance prims. The source and target share these material
    # paths, so the existing USD mesh bindings pick up the new looks directly.
    Sdf.CreatePrimInLayer(layer, MATERIAL_PATH)
    for path in LOOK_PATHS:
        for prim in Usd.PrimRange(source.GetPrimAtPath(path)):
            for attr in prim.GetAttributes():
                asset = attr.Get()
                if isinstance(asset, Sdf.AssetPath) and asset.path and not asset.resolvedPath:
                    raise FileNotFoundError(f"Missing image for {attr.GetPath()}: {asset.path}")
        if not Sdf.CopySpec(source.GetRootLayer(), path, layer, path):
            raise RuntimeError(f"Could not copy {path} from {source_path}")

    if tiled_floor:
        floor = f"{MATERIAL_PATH}/Floor"
        tint = UsdShade.Shader.Get(source, f"{floor}/Surface").GetInput("diffuseColor").Get()
        # ACT floors used solid colours. Reuse its cached plaster PBR maps
        # with the donor floor colour for this optional textured variant.
        Sdf.CopySpec(source.GetRootLayer(), f"{MATERIAL_PATH}/Wall", layer, floor)
        UsdShade.Shader.Get(look, f"{floor}/diff").GetInput("scale").Set(Gf.Vec4f(*tint, 1))
        ground = scene.GetPrimAtPath("/World/Ground")
        original_uv = UsdGeom.PrimvarsAPI(ground).GetPrimvar("st")
        uv = original_uv.Get()
        u_max, v_max = max(u for u, _ in uv), max(v for _, v in uv)
        # The ground mesh spans ten metres. Eight repeats keep the texture
        # from stretching across it. Normalize so repeated runs don't accumulate.
        tiled_uv = Vt.Vec2fArray([(8 * u / u_max, 8 * v / v_max) for u, v in uv])
        primvar = UsdGeom.PrimvarsAPI(look.OverridePrim("/World/Ground"))
        primvar.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, original_uv.GetInterpolation()).Set(tiled_uv)

    target = scene_path.with_name(LOOK_LAYER)
    with TemporaryDirectory(dir=scene_path.parent) as temporary:
        pending = Path(temporary) / LOOK_LAYER
        if not layer.Export(str(pending)):
            raise RuntimeError(f"Could not write {pending}")
        pending.replace(target)

    root_layer = scene.GetRootLayer()
    if LOOK_LAYER not in root_layer.subLayerPaths:
        root_layer.subLayerPaths.insert(0, LOOK_LAYER)
        if not root_layer.Save():
            raise RuntimeError(f"Could not update {scene_path}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE,
                        help="Target USD. Defaults to the original-bin cuMotion scene.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--act-episode", type=int, help="Copy the look from this ACT training episode.")
    selection.add_argument("--seed", type=int, help="Select a reproducible look from the ACT training split.")
    parser.add_argument("--plain-floor", action="store_true", help="Use the ACT episode's original solid floor.")
    args = parser.parse_args()
    scene = args.scene.resolve()
    if not scene.is_file():
        parser.error(f"Target scene does not exist: {scene}")
    split = json.loads(ACT_SPLIT.read_text())
    training = split["train_episodes"]
    episode = args.act_episode
    if args.seed is not None:
        episode = random.Random(args.seed).choice(training)
    if episode is None:
        episode = 5  # Wood tabletop and warehouse HDR lighting.
    if episode not in training:
        parser.error(f"Episode {episode} is outside the ACT training split.")
    source = Path(split["source_episodes"][episode])
    sample = json.loads((source / "sample.json").read_text())
    layer = apply_appearance(scene, source / "scene.usda", episode, not args.plain_floor)
    print(f'ACT episode {episode}: {sample["table_surface"]} tabletop, {sample["hdri_id"]} lighting')
    print(f"Appearance layer: {layer}")
    print(f"Reopen in Isaac Sim: {scene}")


if __name__ == "__main__":
    main()
