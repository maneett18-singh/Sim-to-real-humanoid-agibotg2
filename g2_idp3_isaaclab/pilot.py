"""Run parity and parallel pilots after the existing training releases the GPU."""
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from launch import ROOT, RUN, TRAINING, REFERENCE


def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    status_file = output / "status.json"

    def status(stage, **extra):
        temporary = status_file.with_suffix(".tmp")
        temporary.write_text(json.dumps({"stage": stage, **extra}, indent=2) + "\n")
        temporary.replace(status_file)

    def run(command):
        subprocess.run([sys.executable, "-u", *map(str, command)], cwd=ROOT, check=True)

    try:
        status("waiting_for_training")
        while not (RUN / "inference_check.json").exists():
            time.sleep(30)
        status("waiting_for_gpu")
        while True:
            usage = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
            ).strip()
            if not usage:
                break
            time.sleep(30)
        status("isaac_lab_single")
        ckpt = RUN / "checkpoints/epoch_0100.pt"
        options = ["--headless", "--device", "cpu", "--checkpoint", ckpt, "--seed", "0"]
        run([ROOT / "launch.py", *options, "--num-envs", "1", "--output", output / "single"])
        status("isaac_lab_parallel")
        run([ROOT / "launch.py", *options, "--num-envs", "4", "--check-reset", "--output", output / "parallel"])
        parallel = json.loads((output / "parallel/result.json").read_text())
        if parallel["isolated_reset_passed"] is not True:
            raise RuntimeError("The parallel isolation check did not complete")
        status("isaac_sim_reference")
        sample = json.loads((REFERENCE / "sample.json").read_text())
        cfg = json.loads((REFERENCE / "config.json").read_text())
        cfg["rendering"]["cameras"].update(
            wrist_left=["/G2/gripper_l_base_link/Left_Camera", 640, 528],
            wrist_right=["/G2/gripper_r_base_link/Right_Camera", 640, 528],
        )
        scene = output / "reference_scene.json"
        scene.write_text(json.dumps({"id": "arena_parity_reference", "reference_episode": str(REFERENCE),
                                     "use_reference_reset": True, "scene_config": cfg, "sample": sample}))
        run([TRAINING / "evaluate.py", "--config", TRAINING / "config_grouped_97.yaml",
             "--checkpoint", ckpt, "--generated-scene", scene, "--episode", "0",
             "--seconds", "30", "--output", output / "reference"])
        lab = json.loads((output / "single/result.json").read_text())
        sim = json.loads((output / "reference/result.json").read_text())
        with np.load(output / "reference/rollout.npz") as sim_trace:
            max_reset_error = np.abs(sim_trace["state"][0] - np.asarray(lab["initial_state"][0])).max()
        comparison = {"initial_state_max_absolute_error": float(max_reset_error),
                      "control_frames_per_second": 30, "actions_per_chunk": 15,
                      "isaac_lab": lab["results"][0], "isaac_sim": sim}
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        status("complete", overview=str(output / "parallel/overview.mp4"),
               comparison=str(output / "comparison.json"))
    except Exception as error:
        prior = json.loads(status_file.read_text())["stage"]
        status("failed", failed_stage=prior, error=str(error))
        raise


if __name__ == "__main__":
    main()
