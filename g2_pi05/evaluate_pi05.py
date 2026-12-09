"""Evaluate one LeRobot pi05 checkpoint on fresh G2 scenes and save rollouts."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import av
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from pi05_policy import RGB_KEYS

ROOT = Path(__file__).resolve().parent
LABELS = ("Head", "Left wrist", "Right wrist")


def save_videos(episode, frames):
    result = json.loads((episode / "result.json").read_text())
    with np.load(episode / "rollout.npz") as data:
        lift = data["lift_m"]
    count, fps = result["frames"], result["fps"]
    if len(lift) != count:
        raise ValueError(f"Trace length mismatch in {episode}")
    def open_video(stack, name, size):
        destination = episode / f"{name}.mp4"
        file = stack.enter_context(av.open(destination, mode="w"))
        track = file.add_stream("libx264", rate=fps, options={"preset": "fast", "crf": "20"})
        track.width, track.height = size
        track.pix_fmt = "yuv420p"
        return file, track

    with ExitStack() as stack:
        tracks = {}
        for key, name in zip(RGB_KEYS, ("head", "left_wrist", "right_wrist"), strict=True):
            with Image.open(frames / key / "000000.jpg") as first:
                tracks[key] = open_video(stack, name, first.size)
        tracks["preview"] = open_video(stack, "preview", (1152, 360))

        def append(key, image):
            file, stream = tracks[key]
            frame = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
            for packet in stream.encode(frame):
                file.mux(packet)

        for index in range(count):
            preview = Image.new("RGB", (1152, 360), "#15191d")
            draw = ImageDraw.Draw(preview)
            draw.text((10, 7), f"{result['scenario']} | Seed {result['seed']}  "
                      f"|  {index/fps:.2f} s  |  Lift {100*lift[index]:.1f} cm",
                      fill="white")
            for column, (key, label) in enumerate(zip(RGB_KEYS, LABELS, strict=True)):
                with Image.open(frames / key / f"{index:06d}.jpg") as image:
                    rgb = image.convert("RGB")
                    append(key, rgb)
                    panel = ImageOps.contain(rgb, (376, 310))
                x = column * 384
                draw.text((x+10, 29), label, fill="white")
                preview.paste(panel, (x + (384-panel.width)//2, 46 + (310-panel.height)//2))
            append("preview", preview)
        for file, stream in tracks.values():
            for packet in stream.encode():
                file.mux(packet)

    for path in sorted(episode.glob("*.mp4")):
        with av.open(path) as file:
            if sum(1 for _ in file.decode(video=0)) != count:
                raise ValueError(f"Frame count mismatch in {path}")
    return result


def wait_for_policy(server, socket, log):
    deadline = time.monotonic() + 900
    ready = socket.with_suffix(".ready")
    while not ready.is_file():
        if server.poll() is not None:
            raise RuntimeError(f"Policy process exited. See {log}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"Policy startup took over 15 minutes. See {log}")
        time.sleep(1)


def evaluate(args):
    output = args.output.resolve()
    scene = args.scene.resolve(strict=True)
    dataset_root = args.dataset.resolve()
    audit = dataset_root / "sample_validation.json"
    if args.smoke_test:
        checkpoint = None
    else:
        if not audit.is_file():
            raise FileNotFoundError(f"Dataset export is pending or unverified: {audit}")
        checkpoint = args.checkpoint.resolve() if args.checkpoint else (
            ROOT / "outputs/train" / args.run_name / "checkpoints/last/pretrained_model").resolve()
        if not (checkpoint / "train_config.json").is_file():
            raise FileNotFoundError(f"Select the pretrained_model directory of a fine-tuned checkpoint: {checkpoint}")

    seeds = list(range(args.seed, args.seed + args.num_episodes))
    if audit.is_file():
        training_episodes = json.loads(audit.read_text())["source_episodes"]
        training_seeds = {int(name[5:]) for source in training_episodes
                          if (name := Path(source).name).startswith("seed_") and name[5:].isdigit()}
        if training_seeds.intersection(seeds):
            raise ValueError("Validation seeds overlap with source training episodes.")

    if not args.randomization_config.is_file():
        raise FileNotFoundError(f"Missing the frozen dataset randomization config: {args.randomization_config}")
    output.mkdir(parents=True)
    shutil.copyfile(args.randomization_config, output / "dataset_randomization.toml")
    scenarios = ["in_dist", "ood"] if args.scenario == "both" else [args.scenario]
    request = dict(checkpoint=str(checkpoint) if checkpoint else None, seconds=args.seconds,
                   seeds=seeds, scenarios=scenarios, action_steps=args.action_steps,
                   arm_step_rad=args.arm_step_rad, smoke_test=args.smoke_test,
                   policy_device=args.policy_device, scene=str(scene))
    (output / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    print(f"Rollout outputs and logs in {output}", flush=True)

    with TemporaryDirectory(prefix="pi05-") as directory, ExitStack() as resources:
        socket = Path(directory) / "policy.sock"
        if not args.smoke_test:
            policy_log = output / "policy.log"
            log_file = resources.enter_context(policy_log.open("w"))
            server = subprocess.Popen([sys.executable, "-u", str(ROOT / "pi05_policy.py"),
                                       "--checkpoint", str(checkpoint), "--dataset", str(dataset_root),
                                       "--socket", str(socket), "--action-steps", str(args.action_steps),
                                       "--device", args.policy_device],
                                      stdout=log_file, stderr=subprocess.STDOUT)

            def stop_policy():
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()

            resources.callback(stop_policy)
            wait_for_policy(server, socket, policy_log)
        cmd = [
            "docker", "run", "--rm", "--gpus", "all", "--network", "none", "--shm-size", "2g",
            "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "ACCEPT_EULA=Y",
            "-e", "PRIVACY_CONSENT=Y", "-v", f"{ROOT.parent}:{ROOT.parent}:ro",
            "-v", f"{output}:{output}:rw", "-v", f"{directory}:{directory}:rw",
            "--entrypoint", "/isaac-sim/python.sh",
            os.getenv("ISAAC_IMAGE", "geniesim-autocollect-isaac6:accessible"),
            str(ROOT / "sim_pi05_rollout.py"), "--output", str(output), "--socket", str(socket),
        ]
        if args.smoke_test:
            cmd.append("--smoke-test")
        with (output / "simulate.log").open("w") as log:
            sim = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)

        summary = {}
        for kind in scenarios:
            rows = []
            for seed in seeds:
                episode = output / kind / f"seed_{seed}"
                if (episode / "result.json").is_file():
                    rows.append(save_videos(episode, Path(directory) / kind / episode.name))
            summary[kind] = dict(successes=sum(row["success"] for row in rows), completed=len(rows),
                                 requested=len(seeds), episodes=rows)
        (output / "summary.json").write_text(json.dumps({**request, "results": summary}, indent=2) + "\n")
        for kind, counts in summary.items():
            print(f"{kind}: {counts['successes']}/{counts['completed']} successes, "
                  f"{counts['completed']}/{len(seeds)} rollouts recorded.")
        if sim.returncode or any(result["completed"] != len(seeds) for result in summary.values()):
            raise RuntimeError(f"Rollout did not finish. See {output / 'simulate.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("in_dist", "ood", "both"), default="both")
    parser.add_argument("--num-episodes", type=int, default=3, help="Episodes per scenario.")
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--run-name", default="g2_pi05_lora_v1")
    parser.add_argument("--checkpoint", type=Path, help="Optional explicit pretrained_model directory.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/g2_pi05_200/lerobot")
    parser.add_argument("--randomization-config", type=Path,
                        default=ROOT / "datasets/g2_pi05_200/config.toml")
    parser.add_argument("--scene", type=Path, default=ROOT / "warehouse_scene.usda")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/rollouts" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--policy-device", choices=("cuda", "cpu"), default="cuda",
                        help="CPU inference leaves GPU memory for Isaac Sim and concurrent training.")
    parser.add_argument("--arm-step-rad", type=float, default=.06)
    parser.add_argument("--smoke-test", action="store_true", help="Exercise capture with fixed arm targets.")
    args = parser.parse_args()
    if args.num_episodes < 1 or args.seed < 0 or not 1 <= args.action_steps <= 50:
        parser.error("Use positive episode and action counts, a nonnegative seed, and at most 50 action steps.")
    if not np.isfinite(args.seconds) or args.seconds < 1/30 or not 0 < args.arm_step_rad <= .06:
        parser.error("Use at least one frame and an arm step bound between 0 and 0.06 rad.")
    evaluate(args)


if __name__ == "__main__":
    main()
