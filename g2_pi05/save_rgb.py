"""Save the warehouse scene's three calibrated RGB views from Isaac Sim."""

import argparse
import json
import traceback
from pathlib import Path

from isaacsim import SimulationApp


def save_rgb(app, scene, output, randomization=None):
    import carb.settings
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from isaacsim.core.simulation_manager import SimulationManager
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdRender

    context = omni.usd.get_context()
    if not context.open_stage(str(scene)):
        raise RuntimeError(f"Could not open {scene}")
    stage = context.get_stage()
    if stage.GetEndTimeCode() <= stage.GetStartTimeCode():
        # A static USD still needs a nonzero timeline range for RTX sensors.
        # This is an in-memory change in the separate capture process.
        stage.SetEndTimeCode(stage.GetStartTimeCode() + 240)
    timeline = omni.timeline.get_timeline_interface()
    rep.orchestrator.set_capture_on_play(False)
    captures = []
    try:
        for key in ("kHeadColor", "kHandLeftColor", "kHandRightColor"):
            spec = UsdRender.Product.Get(stage, f"/Render/G2RGB/{key}")
            camera, = spec.GetCameraRel().GetTargets()
            width, height = spec.GetResolutionAttr().Get()
            product = rep.create.render_product(str(camera), (width, height), name=f"Snapshot_{key}")
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach(product)
            captures.append((key, camera, width, height, product, annotator))

        def capture_poses():
            cache = UsdGeom.XformCache()
            paths = [camera for _, camera, *_ in captures] + ["/World/Bin"]
            return [cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) for path in paths]

        expected_poses = capture_poses()
        # Keep the render scene on the authored transforms while Kit ticks.
        SimulationManager.enable_fabric(False)
        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
        timeline.play()
        for _ in range(12):
            app.update()
        for _ in range(12):
            rep.orchestrator.step(delta_time=1/30, rt_subframes=4, pause_timeline=False)
            app.update()
            frames = [
                np.asarray(annotator.get_data()).copy()
                for _, _, _, _, _, annotator in captures
            ]
            if all(frame.shape in ((height, width, 3), (height, width, 4)) and
                   np.ptp(frame[..., :3]) > 2
                   for (_, _, width, height, _, _), frame in zip(captures, frames)):
                break
        else:
            raise RuntimeError(f"Incomplete RGB capture at {timeline.get_current_time():.3f}s: "
                               f"{[frame.shape for frame in frames]}")
        if any(not Gf.IsClose(actual, expected, 1e-7)
               for actual, expected in zip(capture_poses(), expected_poses)):
            raise RuntimeError("The camera or bin pose moved during capture.")

        output.mkdir(parents=True, exist_ok=True)
        for (key, _, _, _, _, _), frame in zip(captures, frames):
            rgb = frame[..., :3]
            if randomization is not None:
                from domain_randomization.visual_domain_randomization import augment_rgb

                rgb = augment_rgb(rgb, randomization, key)
            Image.fromarray(rgb).save(output / f"{key}.png")
    finally:
        timeline.stop()
        for _, _, _, _, product, annotator in captures:
            annotator.detach(product)
            product.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("warehouse_scene.usda"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--randomization", type=Path, help="Apply the preview's saved RGB settings.")
    args = parser.parse_args()
    randomization = json.loads(args.randomization.read_text()) if args.randomization else None
    simulation = SimulationApp({"headless": True, "extra_args": [
        "--/app/settings/persistent=false", "--/app/window/enabled=false",
    ]})
    try:
        save_rgb(simulation, args.scene, args.output, randomization)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation.close()
