"""Run a held-out physical iDP3 episode in the existing Isaac Sim G2 scene."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from project import ROOT, load_config, path as project_path, save_json


def evaluate(args):
    cfg = load_config(getattr(args,'config',None))
    manifest = json.loads(project_path(cfg['data']['act_manifest']).read_text())
    episode = args.episode if args.episode is not None else manifest["validation_episodes"][0]
    if not 0 <= episode < len(manifest["source_episodes"]):
        raise ValueError("Episode index outside prepared dataset")
    push_direction = getattr(args, 'bin_push', None)
    push_at = getattr(args, 'push_at', 4.5)
    push_frames = getattr(args, 'push_frames', 2)
    if push_direction and (not math.isfinite(push_at) or not 0 < push_at < args.seconds - .5):
        raise ValueError('Push time must leave at least half a second in the rollout')
    if push_direction and not 1 <= push_frames <= 12:
        raise ValueError('Push duration must be between 1 and 12 rollout frames')
    generated = getattr(args,'generated_scene',None)
    generated_file = None
    source = Path(manifest["source_episodes"][episode])
    if generated:
        generated=Path(generated).resolve()
        generated_file = str(generated)
        generated_data=json.loads(generated.read_text())
        source=Path(generated_data['reference_episode'])
    grouped_episode = getattr(args, 'grouped_episode', None)
    if grouped_episode is not None:
        source = ROOT.parent/'g2_idp3_data_generation/datasets/grouped_100/episodes'/f'episode_{grouped_episode:06d}'
        grouped_config = json.loads((source/'config.json').read_text())
        grouped_config['rendering']['cameras'].update({
            'wrist_left': ['/G2/gripper_l_base_link/Left_Camera', 640, 528],
            'wrist_right': ['/G2/gripper_r_base_link/Right_Camera', 640, 528],
        })
        generated_data = {'id': f'grouped_episode_{grouped_episode:06d}', 'reference_episode': str(source),
                          'use_reference_reset': True, 'scene_config': grouped_config,
                          'sample': json.loads((source/'sample.json').read_text())}
    generated = bool(generated or grouped_episode is not None)
    held_out = (not generated_data.get('use_reference_reset', False)
                if generated else episode in manifest['validation_episodes'])
    genie = ROOT.parent/'genie_sim' if generated else source.parents[3]
    output = project_path(args.output or f"outputs/rollouts/{args.run_name}_{args.scene}_ep{episode:03d}_{datetime.now():%Y%m%d_%H%M%S}")
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = project_path(args.checkpoint or f'outputs/{args.run_name}/last.pt')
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
    if generated:
        save_json(output/'generated_scene.json',generated_data)
        save_json(output/'config.json',generated_data['scene_config'])
        save_json(output/'sample.json',generated_data['sample'])
        scene_cfg=generated_data['scene_config']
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
    if args.scene in ['nvidia-klt','nvidia-klt-matched']:
        from novel_bin_scene import prepare_nvidia_scene
        novel_scene = prepare_nvidia_scene(output,match_training_size=args.scene=='nvidia-klt-matched',width_scale=args.bin_width_scale)
    disturbance_seed = getattr(args, 'disturbance_seed', None)
    lift_target_cm = getattr(args, 'lift_target_cm', None)
    save_json(output/"evaluation.json", {"checkpoint": str(checkpoint), "episode": episode,
        "held_out": held_out, "source": str(source),
        "generated_scene":generated_file, "grouped_episode":grouped_episode,
        "disturbance_seed":disturbance_seed, "lift_target_cm":lift_target_cm if lift_target_cm is not None else 20,
        "scene_variant":generated_data['id'] if generated else args.scene,"new_bin_asset":novel_scene,
        "bin_width_scale":args.bin_width_scale,
        "seconds": args.seconds, "max_command_step_rad": .06,
        "control": "iDP3 head optical XYZ+measured joints; no expert/planner actions or replay"})
    if push_direction:
        save_json(output/'bin_push.json', {
            'direction': push_direction, 'start_frame': round(push_at * 30),
            'force_x_n': 8.0 if push_direction == 'away' else -8.0,
            'max_frames': push_frames, 'stop_at_displacement_m': .025,
        })
    if disturbance_seed is not None:
        sys.path.insert(0, str(ROOT.parent/'g2_idp3_data_generation'))
        try:
            from run_disturbed_grasp_lift import sample_disturbances
        finally:
            sys.path.pop(0)
        sample = json.loads((output/'sample.json').read_text())
        mass = sample.get('bin_mass_kg', sample.get('mass_kg', scene_cfg['bin']['mass_kg']))
        save_json(output/'disturbances.json', {
            'seed': disturbance_seed, 'pulses': sample_disturbances(disturbance_seed, mass),
        })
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
                raise TimeoutError("iDP3 policy server did not become ready")
            port = json.loads((output/"server_ready.json").read_text())["port"]
            home = output/"worker_home"
            home.mkdir()
            name = f"g2-idp3-eval-{os.getpid()}"
            assets = (genie/scene_cfg["task"]["assets_root"]).resolve()
            command = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "--network", "host",
                "--shm-size", "2g", "--user", f"{os.getuid()}:{os.getgid()}",
                "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", "HOME=/home/administrator",
                "-e", "SIM_REPO_ROOT=/geniesim/main/data_collection", "-e", "SIM_ASSETS=/geniesim_assets",
                "-v", f"{genie}:{genie}:ro", "-v", f"{ROOT}:{ROOT}:rw",
                "-v", f"{output}:{output}:rw",
                "-v", f"{ROOT.parent/'g2_act_training'}:{ROOT.parent/'g2_act_training'}:ro",
                "-v", f"{ROOT.parent/'g2_idp3_data_generation'}:{ROOT.parent/'g2_idp3_data_generation'}:ro",
                "-v", f"{runtime}:/geniesim/main/data_collection:rw",
                "-v", f"{assets}:/geniesim_assets:ro", "-v", f"{home}:/home/administrator:rw",
                "-v", "/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro",
                "--entrypoint", "/bin/bash", scene_cfg["task"]["image"],
                str(ROOT/"scripts/sim_worker.sh"),str(ROOT/'sim_evaluate.py'), "--output", str(output), "--source", str(source),
                "--runtime", str(runtime), "--port", str(port), "--seconds", str(args.seconds)]
            if lift_target_cm is not None:
                command += ['--lift-target-cm', str(lift_target_cm)]
            print(f"Evaluating checkpoint {checkpoint}\nHeld-out configuration: {held_out}\nOutput: {output}", flush=True)
            with (output/"simulate.log").open("w") as log:
                worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    result = worker.wait(timeout=1800)
                except BaseException:
                    subprocess.run(["docker", "stop", "--time", "10", name], capture_output=True)
                    raise
            if result or not (output/"result.json").is_file():
                raise RuntimeError(f"Simulation exited {result}; inspect {output/'simulate.log'}")
            import av
            expected=json.loads((output/'result.json').read_text())['frames']
            checks={}
            for name in ['head','wrist_left','wrist_right','preview']:
                with av.open(str(output/f'{name}.mp4')) as video:
                    count=sum(1 for _ in video.decode(video=0))
                if count!=expected:raise RuntimeError(f'{name}: {count} decoded frames != {expected}')
                checks[name]={'decoded_frames':count}
            save_json(output/'video_checks.json',checks)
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
    parser.add_argument('--run-name',default='idp3_g2_head54_v1')
    parser.add_argument('--smooth-actions',action='store_true',help='Blend overlapping arm predictions 50/50 and limit target acceleration to 3 rad/s²')
    parser.add_argument('--action-steps',type=int,help='Commands executed before replanning; does not change weights')
    parser.add_argument('--checkpoint')
    parser.add_argument('--config')
    disturbance = parser.add_mutually_exclusive_group()
    disturbance.add_argument('--bin-push', choices=['away', 'toward'],
                        help='Apply a brief horizontal force along the table during the rollout')
    disturbance.add_argument('--disturbance-seed', type=int,
                             help='Apply three sampled force and yaw-torque pulses, as in disturbed fine-tuning')
    parser.add_argument('--push-at', type=float, default=4.5, help='Rollout seconds before the push')
    parser.add_argument('--push-frames', type=int, default=2, help='Maximum push duration in 30 Hz frames')
    scene_source = parser.add_mutually_exclusive_group()
    scene_source.add_argument('--generated-scene',help='Reserved generated scene JSON; never uses expert actions')
    scene_source.add_argument('--grouped-episode', type=int, help='Use a saved grouped simulation scene and its initial state')
    parser.add_argument('--lift-target-cm', type=float, help='Use this lift height for success scoring (default 20 cm)')
    parser.add_argument("--episode", type=int, help="Prepared episode index; defaults to first held-out scene")
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--output", help="New output directory")
    parser.add_argument("--scene", choices=['original','nvidia-klt','nvidia-klt-matched'], default='original')
    parser.add_argument('--bin-width-scale',type=float,default=1.,help='For nvidia-klt-matched: scale the 59.4 cm span between hands')
    args = parser.parse_args()
    if args.bin_width_scale!=1. and args.scene!='nvidia-klt-matched':
        parser.error('--bin-width-scale requires --scene nvidia-klt-matched')
    if not 0 < args.seconds <= 120:
        parser.error("--seconds must be within (0, 120]")
    if args.disturbance_seed is not None and (args.disturbance_seed < 0 or args.seconds < 8.25):
        parser.error("--disturbance-seed needs a nonnegative seed and at least 8.25 rollout seconds")
    if args.grouped_episode is not None and args.grouped_episode < 0:
        parser.error("--grouped-episode must be nonnegative")
    if args.lift_target_cm is not None and not 0 < args.lift_target_cm <= 100:
        parser.error("--lift-target-cm must be within (0, 100]")
    evaluate(args)
