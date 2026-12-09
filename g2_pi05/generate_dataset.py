"""Collect or render a group of pi0.5 episodes in one headless Isaac Sim session."""

import argparse
import asyncio
from pathlib import Path
import shutil
import tomllib
import traceback

from record_lift import collect
from render_lift import render

ROOT = Path(__file__).resolve().parent


def collect_group(simulation, args):
    import omni.kit.app
    import omni.timeline
    from domain_randomization.visual_domain_randomization import generate_variant

    config = tomllib.loads((args.output / "config.toml").read_text())
    if config["cameras"]["enabled"]:
        raise ValueError("This dataset uses the original camera mounts. Set cameras.enabled = false.")
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    attempts = args.output / "attempts"
    attempts.mkdir(exist_ok=True)
    completed = sum(1 for path in attempts.glob("seed_*/result.json")
                    if path.with_name("motion.npz").is_file())
    pending = min(args.count - completed, args.group_size)
    for seed in range(args.seed, args.seed + args.count * 5):
        if pending == 0:
            return
        episode = attempts / f"seed_{seed:06d}"
        if (episode / "failure.txt").exists() or (episode / "result.json").exists():
            continue
        episode.mkdir(exist_ok=True)
        scene = episode / "scene/warehouse_variant.usda"
        if not scene.is_file():
            generate_variant(args.scene, config, seed, scene.parent)
        print(f"Collecting seed {seed} ({completed}/{args.count} successful lifts)", flush=True)
        task = asyncio.ensure_future(collect(app, scene, episode))
        try:
            while not task.done():
                if not simulation.is_running():
                    raise SystemExit("Isaac Sim stopped during motion collection.")
                simulation.update()
            task.result()
        except RuntimeError as error:
            (episode / "failure.txt").write_text(traceback.format_exc())
            print(f"Rejected seed {seed}: {error}", flush=True)
        finally:
            timeline.stop()
            for _ in range(8):
                simulation.update()
        if (episode / "result.json").is_file():
            completed += 1
            pending -= 1
            print(f"Validated lift {completed}/{args.count}", flush=True)
    if pending:
        raise RuntimeError(f"Attempt limit reached after {completed} successful lifts.")


def render_group(simulation, args):
    for result in sorted(args.output.glob("attempts/seed_*/result.json")):
        episode = result.parent
        rgb_episode = args.frames_dir / episode.name
        if (rgb_episode / "render_complete").exists():
            continue
        if shutil.disk_usage(args.frames_dir).free < 6 * 1024**3:
            raise RuntimeError(f"Less than 6 GiB free in {args.frames_dir}. Free space before resuming the render.")
        print(f"Rendering {episode.name}", flush=True)
        render(simulation, episode / "scene/warehouse_variant.usda", episode, rgb_episode=rgb_episode)
        print(f"Rendered {episode.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "render"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--group-size", type=int, required=True)
    parser.add_argument("--scene", type=Path, default=ROOT / "warehouse_scene.usda")
    parser.add_argument("--frames-dir", type=Path)
    args = parser.parse_args()
    if args.frames_dir is None:
        args.frames_dir = args.output / "attempts"

    from isaacsim import SimulationApp

    extra_args = ["--/app/settings/persistent=false", "--/app/window/enabled=false"]
    collecting = args.stage == "collect"
    if collecting:
        extra_args += [
            "--enable", "isaacsim.robot_motion.cumotion",
            "--/app/player/useFixedTimeStepping=true", "--/app/runLoops/main/rateLimitFrequency=60",
            "--/physics/cooking/ujitsoCollisionCooking=false",
        ]
    else:
        extra_args += ["--/app/asyncRendering=false", "--/omni/replicator/asyncRendering=false"]
    simulation = SimulationApp({"headless": True, "disable_viewport_updates": collecting,
                                "extra_args": extra_args})
    try:
        if collecting:
            collect_group(simulation, args)
        else:
            render_group(simulation, args)
    finally:
        simulation.close()


if __name__ == "__main__":
    main()
