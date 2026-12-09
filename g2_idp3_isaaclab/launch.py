"""Launch the existing iDP3 environment and the existing local Arena image."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
PHYSICAL_AI = ROOT.parent
TRAINING = PHYSICAL_AI / "g2_idp3_training"
RUN = TRAINING / "outputs/idp3_g2_grouped97_300epochs_v1"
IMAGE = "isaaclab_arena:latest"
REFERENCE = PHYSICAL_AI / "g2_idp3_data_generation/datasets/grouped_100/episodes/episode_000000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", "--num_envs", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path,
                        help="Defaults to epoch 300 for RL or --training-bins, epoch 100 otherwise")
    parser.add_argument("--training-bins", action="store_true",
                        help="Use a seeded mix of original and NVIDIA bin scenes from the 97 training demos")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--visualizer", "--viz", choices=["kit"])
    parser.add_argument("--livestream", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--device", choices=["cuda:0", "cpu"],
                        help="PhysX device (default: CPU for livestream continuous mode and RL, CUDA otherwise).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=30,
                        help="Simulation seconds per episode in continuous mode")
    parser.add_argument("--continuous", action="store_true",
                        help="Show live rollouts and reset finished environments without recording video")
    parser.add_argument("--startup-timeout", type=float,
                        help="Seconds to wait for the first policy-driven frame "
                             "(default: 300 with livestream or RL, 180 otherwise)")
    parser.add_argument("--rl", choices=["train", "evaluate"])
    parser.add_argument("--rl-config", type=Path, default=ROOT / "residual_config.json")
    parser.add_argument("--residual", type=Path, help="Residual checkpoint for resume or evaluation")
    parser.add_argument("--replay-scenes", type=Path, help="Evaluate the fixed scene manifest from a prior run")
    parser.add_argument("--profile", choices=["nominal", "mild", "full", "forward", "backward"], default="nominal")
    parser.add_argument("--updates", type=int, default=40, help="Additional PPO updates")
    parser.add_argument("--self-imitation", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-reset", action="store_true", help="Reset env 0 partway through a multi-env pilot")
    args = parser.parse_args()
    if not 1 <= args.num_envs <= 16 or not 0 <= args.seed < 2**32 or not 0.2 <= args.seconds <= 120:
        parser.error("Expected 1–16 environments, a uint32 seed and 0.2–120 seconds")
    if args.replay_scenes and args.rl != "evaluate":
        parser.error("--replay-scenes is only available with --rl evaluate")
    if args.rl:
        if args.continuous or args.livestream or args.check_reset:
            parser.error("--rl uses the headless runner")
        if args.rl == "train" and args.profile in {"forward", "backward"}:
            parser.error("Forward and backward profiles are reserved for evaluation")
        if args.rl == "evaluate" and args.num_envs > 8:
            parser.error("At most eight fixed evaluation scenes")
        if args.updates < 1 or (args.smoke and (args.rl != "train" or args.num_envs != 4)):
            parser.error("Use positive updates and four training environments for --smoke")
        if args.residual and (not args.residual.is_file() or not args.residual.resolve().is_relative_to(PHYSICAL_AI)):
            parser.error("Residual checkpoint must exist within physical_ai")
        if not args.rl_config.is_file():
            parser.error("Missing residual configuration")
        args.headless = True
    if args.check_reset and args.num_envs < 2:
        parser.error("--check-reset requires at least two environments")
    if args.continuous and (args.check_reset or (args.headless and not args.livestream)):
        parser.error("--continuous requires a GUI or livestream and cannot use --check-reset")
    if args.output is None:
        if not args.continuous:
            parser.error("--output is required for recorded rollouts")
        args.output = ROOT / "outputs" / f"live_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    startup_timeout = args.startup_timeout
    if startup_timeout is None:
        startup_timeout = 300 if args.livestream or args.rl else 180
    if not math.isfinite(startup_timeout) or startup_timeout <= 0:
        parser.error("--startup-timeout must be finite and positive")
    default_checkpoint = "epoch_0300.pt" if args.training_bins or args.rl else "epoch_0100.pt"
    checkpoint = (args.checkpoint or RUN / "checkpoints" / default_checkpoint).resolve()
    reference, output = args.reference.resolve(), args.output.resolve()
    if not checkpoint.is_file() or not (reference / "scene.usda").is_file():
        parser.error("Checkpoint file or reference scene is missing")
    if not reference.is_relative_to(PHYSICAL_AI):
        parser.error("Reference scene must be inside the physical_ai workspace")
    headless = args.headless or args.livestream > 0
    physics_device = args.device or ("cpu" if args.livestream or args.continuous or args.rl else "cuda:0")
    if not headless and not os.environ.get("DISPLAY"):
        parser.error("Open a terminal in the Ubuntu desktop, or add --headless")
    if args.replay_scenes:
        try:
            scenes = json.loads(args.replay_scenes.read_text())
            references = [Path(scene["reference"]).resolve() for scene in scenes]
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(f"Invalid scene manifest: {error}")
        if len(references) != args.num_envs or any(
                not path.is_relative_to(PHYSICAL_AI) or not (path / "scene.usda").is_file()
                for path in references):
            parser.error("Use one valid physical_ai scene reference per environment")
        reference = references[0]
    elif args.training_bins or args.rl:
        from training_bins import choose_training_scenes

        split = ("train" if args.rl == "train" else "evaluation") if args.rl else None
        scenes = choose_training_scenes(REFERENCE.parents[1] / "dataset.zarr", args.num_envs, args.seed, split=split,
                                        include_regression=bool(args.rl == "evaluate" and
                                                                args.profile in {"forward", "backward"}))
        reference = Path(scenes[0]["reference"])
    subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, check=True)
    output.mkdir(parents=True, exist_ok=False)
    if args.rl:
        (output / "residual_config.json").write_text(args.rl_config.read_text())
    if args.training_bins or args.rl:
        (output / "scene_variants.json").write_text(json.dumps(scenes, indent=2) + "\n")
        for i, scene in enumerate(scenes):
            print(f"Env {i} {scene['family']}: {scene['span_m']*100:.1f} cm span, "
                  f"{scene['height_m']*100:.1f} cm high", flush=True)
    ready = output / "policy_ready.json"
    container = f"g2-idp3-lab-{os.getpid()}"
    # Kit logging/cache and rollout artifacts live in this run's writable mount.
    worker_home = output / "kit_home"
    (worker_home / ".cache" / "ov").mkdir(parents=True)
    # Warp versions and kernel hashes are part of its cache layout. Sharing
    # this cache avoids recompiling the same PhysX kernels on every rollout.
    warp_cache = ROOT / ".cache" / "warp"
    warp_cache.mkdir(parents=True, exist_ok=True)
    with (output / "policy.log").open("w") as log:
        policy = subprocess.Popen([sys.executable, "-u", str(TRAINING / "policy_server.py"),
                                   "--checkpoint", str(checkpoint), "--ready-file", str(ready),
                                   "--seed", str(args.seed)], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            if ready.is_file():
                break
            if policy.poll() is not None:
                raise RuntimeError(f"Policy exited. See {output / 'policy.log'}")
            time.sleep(1)
        else:
            raise TimeoutError(f"Policy initialization timed out. See {output / 'policy.log'}")
        workdir = Path("/workspaces/isaaclab_arena")
        command = ["docker", "run", "--rm", "--pull=never", "--name", container, "--gpus", "all",
                   "--network", "host", "--shm-size", "4g", "--user", f"{os.getuid()}:{os.getgid()}",
                   "--group-add", "isaac-sim",
                   "-e", "ACCEPT_EULA=Y", "-e", "PRIVACY_CONSENT=Y", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
                   "-e", "HOME=/tmp/g2-lab-home", "-e", "PYTHONDONTWRITEBYTECODE=1",
                   "-v", f"{worker_home}:/tmp/g2-lab-home:rw",
                   "-v", f"{warp_cache}:/tmp/g2-lab-home/.cache/warp:rw",
                   "-v", f"{PHYSICAL_AI}:{PHYSICAL_AI}:ro",
                   "-v", f"{PHYSICAL_AI/'IsaacLab-Arena'}:{workdir}:ro",
                   "-v", f"{output}:{output}:rw", "-w", str(workdir)]
        driver_optix = Path("/usr/share/nvidia/nvoptix.bin")
        if driver_optix.is_file():
            command += ["-v", f"{driver_optix}:{driver_optix}:ro"]
        if not headless:
            command += ["-e", "DISPLAY", "-v", "/tmp/.X11-unix:/tmp/.X11-unix:ro"]
            xauth = Path(os.environ.get("XAUTHORITY") or Path.home() / ".Xauthority")
            if xauth.is_file():
                command += ["-e", "XAUTHORITY=/tmp/arena.xauth", "-v", f"{xauth}:/tmp/arena.xauth:ro"]
        if args.livestream:
            command += ["-e", "PUBLIC_IP"]
        command += ["--entrypoint", "/bin/bash", IMAGE, str(workdir / "submodules/IsaacLab/isaaclab.sh"),
                    "-p", str(ROOT / ("residual_rollout.py" if args.rl else "rollout.py")), "--num-envs", str(args.num_envs), "--device", physics_device,
                    "--reference", str(reference), "--output", str(output), "--seconds", str(args.seconds)]
        if headless:
            command.append("--headless")
        if args.visualizer or args.livestream or not headless:
            command += ["--visualizer", args.visualizer or "kit"]
        if args.livestream:
            command += ["--livestream", str(args.livestream)]
        if args.rl:
            command += ["--mode", args.rl, "--profile", args.profile, "--seed", str(args.seed),
                        "--updates", str(args.updates)]
            if args.residual:
                command += ["--residual", str(args.residual.resolve())]
            if args.smoke:
                command.append("--smoke")
            if args.self_imitation:
                command.append("--self-imitation")
        if args.check_reset:
            command.append("--check-reset")
        if args.continuous:
            command.append("--continuous")
        print(f"{'Logs' if args.continuous else 'Rollout artifacts and logs'} in {output}", flush=True)
        peak_gpu_mib = None
        with (output / "simulate.log").open("w") as log:
            sim = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            startup_started = time.monotonic()
            first_frame = output / "first_frame"
            waiting_for_first_frame = True
            print(f"Waiting up to {startup_timeout:g}s for Kit and the first policy frame.", flush=True)
            while sim.poll() is None:
                if waiting_for_first_frame:
                    elapsed = time.monotonic() - startup_started
                    if first_frame.is_file():
                        waiting_for_first_frame = False
                        print(f"First policy frame verified after {elapsed:.0f}s.", flush=True)
                    elif elapsed >= startup_timeout:
                        raise TimeoutError(f"Arena did not reach its first policy step in "
                                           f"{startup_timeout:g}s. See {output / 'simulate.log'}")
                if not args.continuous:
                    gpu = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used",
                                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
                    if gpu.returncode == 0 and gpu.stdout.strip().isdigit():
                        peak_gpu_mib = max(peak_gpu_mib or 0, int(gpu.stdout.strip()))
                try:
                    sim.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        if sim.returncode or not ((output / "first_frame").is_file() if args.continuous
                                  else (output / "result.json").is_file()):
            raise RuntimeError(f"Arena exited with code {sim.returncode}. See {output / 'simulate.log'}")
        if args.continuous:
            return
        if args.rl == "train":
            report_path = output / "result.json"
            report = json.loads(report_path.read_text())
            report["peak_device_memory_mib_sampled"] = peak_gpu_mib
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            return
        import av

        report = json.loads((output / "result.json").read_text())
        with av.open(str(output / "overview.mp4")) as video:
            decoded = sum(1 for _ in video.decode(video=0))
        if decoded != report["video_frames"]:
            raise RuntimeError(f"Decoded {decoded} frames, expected {report['video_frames']}")
        report.update(video_decoded_frames=decoded, peak_device_memory_mib_sampled=peak_gpu_mib)
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Verified {decoded} video frames in {output / 'overview.mp4'}", flush=True)
    except KeyboardInterrupt:
        subprocess.run(["docker", "stop", "--timeout", "5", container], capture_output=True)
        print("Rollout stopped.", flush=True)
    except BaseException:
        subprocess.run(["docker", "stop", "--timeout", "5", container], capture_output=True)
        raise
    finally:
        policy.terminate()
        try:
            policy.wait(timeout=10)
        except subprocess.TimeoutExpired:
            policy.kill()
            policy.wait()


if __name__ == "__main__":
    main()
