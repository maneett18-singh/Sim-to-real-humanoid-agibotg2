"""Replay recorded body poses and render synchronized RGB frames."""

import argparse
import json
from pathlib import Path
import traceback

import numpy as np

from record_lift import BIN, pose_matrix

CAMERAS = ("kHeadColor", "kHandLeftColor", "kHandRightColor")


def render(app, scene, episode, stride=1, *, rgb_episode=None):
    import carb.settings
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from isaacsim.core.simulation_manager import SimulationManager
    from PIL import Image
    from pxr import Sdf, UsdGeom, UsdRender

    from domain_randomization.visual_domain_randomization import augment_rgb

    raw = episode / "motion.npz"
    rgb_episode = episode if rgb_episode is None else rgb_episode
    with np.load(raw) as motion:
        poses, paths = motion["poses"], motion["link_paths"]
    if stride < 1:
        raise ValueError("Frame stride must be at least one.")
    frame_indices = range(0, len(poses), stride)
    settings_path = scene.with_name("randomization.json")
    settings = json.loads(settings_path.read_text()) if settings_path.is_file() else None
    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Could not open {scene}")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetEndTimeCode(max(stage.GetEndTimeCode(), 240))
    cache = UsdGeom.XformCache()
    ops = []
    for path in paths:
        prim = stage.GetPrimAtPath(str(path))
        parent_inverse = cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
        ops.append((UsdGeom.Xformable(prim).MakeMatrixXform(), parent_inverse))
    cameras = []
    timeline = omni.timeline.get_timeline_interface()
    try:
        for key in CAMERAS:
            spec = UsdRender.Product.Get(stage, f"/Render/G2RGB/{key}")
            camera, = spec.GetCameraRel().GetTargets()
            width, height = spec.GetResolutionAttr().Get()
            # Half-resolution preserves calibrated aspect ratios for the pilot.
            width, height = width//2, height//2
            product = rep.create.render_product(str(camera), (width, height), name=f"Lift_{key}")
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            output = rgb_episode / "frames" / key
            output.mkdir(parents=True, exist_ok=True)
            cameras.append((key, output, height, width, product, annotator))

        def place(frame_poses):
            for (op, parent_inverse), pose in zip(ops, frame_poses, strict=True):
                op.Set(pose_matrix(pose[:3], pose[3:]) * parent_inverse)

        rep.orchestrator.set_capture_on_play(False)
        carb.settings.get_settings().set_bool("/omni/replicator/asyncRendering", False)
        SimulationManager.enable_fabric(False)
        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
        place(poses[0])
        timeline.play()
        for _ in range(12):
            app.update()
        for output_index, index in enumerate(frame_indices):
            frame_poses = poses[index]
            place(frame_poses)
            for _ in range(10 if index == 0 else 1):
                rep.orchestrator.step(delta_time=0.0, rt_subframes=1, pause_timeline=False)
                frames = [np.asarray(c[-1].get_data()).copy() for c in cameras]
                if all(frame.ndim == 3 and frame.shape[:2] == (height, width)
                       and np.ptp(frame[..., :3]) > 2
                       for frame, (_, _, height, width, _, _) in zip(frames, cameras, strict=True)):
                    break
                app.update()
            else:
                raise RuntimeError(f"Missing RGB data at frame {index}: {[a.shape for a in frames]}")
            actual_bin = UsdGeom.XformCache().GetLocalToWorldTransform(
                stage.GetPrimAtPath(Sdf.Path(BIN))
            ).ExtractTranslation()
            if not np.allclose(list(actual_bin), frame_poses[-1, :3], atol=1e-5):
                raise RuntimeError(f"Bin pose changed during RGB capture at frame {index}.")
            for (key, output, *_), frame in zip(cameras, frames, strict=True):
                rgb = frame[..., :3]
                if settings:
                    rgb = augment_rgb(rgb, settings, key, index)
                Image.fromarray(rgb).save(output / f"{output_index:06d}.jpg", quality=94)
            if output_index % 120 == 0:
                print(f"RENDERED {output_index+1}/{len(frame_indices)} frames", flush=True)
        (rgb_episode / "render_complete").write_text(f"{len(frame_indices)}\n")
    finally:
        timeline.stop()
        for _, _, _, _, product, annotator in cameras:
            annotator.detach(product)
            product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=1, help="Render every Nth frame for video previews.")
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "extra_args": [
        "--/app/settings/persistent=false", "--/app/window/enabled=false",
        "--/app/asyncRendering=false", "--/omni/replicator/asyncRendering=false",
    ]})
    try:
        render(app, args.scene, args.episode, args.stride)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
