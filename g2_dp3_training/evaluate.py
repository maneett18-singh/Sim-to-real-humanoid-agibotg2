"""Run one physical, closed-loop DP3 episode in the existing Isaac Sim G2 scene."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from project import ROOT, load_config, path as project_path, save_json


def evaluate(args):
    cfg = load_config()
    manifest = json.loads(project_path(cfg['data']['act_manifest']).read_text())
    episode = args.episode if args.episode is not None else manifest["validation_episodes"][0]
    if not 0 <= episode < len(manifest["source_episodes"]):
        raise ValueError("Episode index outside prepared dataset")
    source = Path(manifest["source_episodes"][episode])
    genie = source.parents[3]
    output = project_path(args.output or f"outputs/rollouts/{args.run_name}_{args.scene}_ep{episode:03d}_{datetime.now():%Y%m%d_%H%M%S}")
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = project_path(args.checkpoint or f'outputs/{args.run_name}/best.pt')
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    # Work on copies: Collector writes initialization diagnostics to its folder.
    for name in ["config.json", "sample.json", "scene.usda", "obstacles.json", "initial_state.json"]:
        shutil.copy2(source/name, output/name)
    runtime = output/"runtime"
    shutil.copytree(source.parents[1]/"runtime", runtime,
                    ignore=shutil.ignore_patterns("__pycache__", "logs", "recording_data", "saved_task"))
    # The legacy runtime uses a namespace named common, while this project has
    # common.py. Make ONLY the copied runtime an explicit package for Isaac Sim.
    (runtime/"common/__init__.py").write_text('"""Genie Sim runtime helpers."""\n')
    scene_cfg = json.loads((output/"config.json").read_text())
    import torch
    checkpoint_cfg=torch.load(checkpoint,map_location='cpu',weights_only=False)['config']
    if args.action_steps is not None:
        if not 1<=args.action_steps<=checkpoint_cfg['policy']['horizon']-checkpoint_cfg['policy']['observation_steps']+1:
            raise ValueError('Action steps exceed prediction horizon')
        checkpoint_cfg['policy']['action_steps']=args.action_steps
    save_json(output/'dp3_config.json',checkpoint_cfg)
    if args.smooth_actions:
        checkpoint_cfg['control_smoothing']={'new_prediction_weight':.5,'max_acceleration_rad_s2':3.0}
        save_json(output/'dp3_config.json',checkpoint_cfg)
    novel_scene = None
    if args.scene == 'nvidia-klt':
        from novel_bin_scene import prepare_nvidia_scene
        novel_scene = prepare_nvidia_scene(output)
    save_json(output/"evaluation.json", {"checkpoint": str(checkpoint), "episode": episode,
        "held_out": episode in manifest["validation_episodes"], "source": str(source),
        "scene_variant":args.scene,"new_bin_asset":novel_scene,
        "seconds": args.seconds, "max_command_step_rad": .06,
        "control": "DP3 head point cloud+measured joints; no expert/planner actions or replay"})
    with (output/"policy_server.log").open("w") as server_log:
        server = subprocess.Popen([sys.executable, "-u", str(ROOT/"policy_server.py"),
            "--checkpoint", str(checkpoint), "--ready-file", str(output/"server_ready.json"),
            '--action-steps',str(checkpoint_cfg['policy']['action_steps'])],
            stdout=server_log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if (output/"server_ready.json").exists():
                    break
                if server.poll() is not None:
                    raise RuntimeError((output/"policy_server.log").read_text())
                time.sleep(1)
            else:
                raise TimeoutError("DP3 policy server did not become ready")
            port = json.loads((output/"server_ready.json").read_text())["port"]
            home = output/"worker_home"
            home.mkdir()
            name = f"g2-dp3-eval-{os.getpid()}"
            assets = (genie/scene_cfg["task"]["assets_root"]).resolve()
            command = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "--network", "host",
                "--shm-size", "2g", "--user", f"{os.getuid()}:{os.getgid()}",
                "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", "HOME=/home/administrator",
                "-e", "SIM_REPO_ROOT=/geniesim/main/data_collection", "-e", "SIM_ASSETS=/geniesim_assets",
                "-v", f"{genie}:{genie}:ro", "-v", f"{ROOT}:{ROOT}:rw",
                "-v", f"{ROOT.parent/'g2_act_training'}:{ROOT.parent/'g2_act_training'}:ro",
                "-v", f"{runtime}:/geniesim/main/data_collection:rw",
                "-v", f"{assets}:/geniesim_assets:ro", "-v", f"{home}:/home/administrator:rw",
                "-v", "/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro",
                "--entrypoint", "/bin/bash", scene_cfg["task"]["image"],
                str(ROOT/"scripts/sim_worker.sh"),str(ROOT/'sim_evaluate.py'), "--output", str(output), "--source", str(source),
                "--runtime", str(runtime), "--port", str(port), "--seconds", str(args.seconds)]
            print(f"Evaluating checkpoint {checkpoint}\nHeld-out scene: {episode in manifest['validation_episodes']}\nOutput: {output}", flush=True)
            with (output/"simulate.log").open("w") as log:
                worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    result = worker.wait(timeout=1800)
                except BaseException:
                    subprocess.run(["docker", "stop", "--time", "10", name], capture_output=True)
                    raise
            if result or not (output/"result.json").is_file():
                raise RuntimeError(f"Simulation exited {result}; inspect {output/'simulate.log'}")
            print((output/"result.json").read_text(), flush=True)
            print(f"Watch: {output/'preview.mp4'}", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',default='dp3_g2_v1')
    parser.add_argument('--smooth-actions',action='store_true',help='Blend overlapping arm predictions 50/50 and limit target acceleration to 3 rad/s²')
    parser.add_argument('--action-steps',type=int,help='Commands executed before replanning; does not change weights')
    parser.add_argument('--checkpoint')
    parser.add_argument("--episode", type=int, help="Prepared episode index; defaults to first held-out scene")
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--output", help="New output directory")
    parser.add_argument("--scene", choices=['original','nvidia-klt'], default='original')
    args = parser.parse_args()
    if not 0 < args.seconds <= 120:
        parser.error("--seconds must be within (0, 120]")
    evaluate(args)
