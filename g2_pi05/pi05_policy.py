"""Serve a LeRobot checkpoint to the local Isaac Sim rollout process."""

import argparse
import io
import json
from multiprocessing.connection import Listener
from pathlib import Path
import time

import numpy as np

from record_lift import JOINTS, TASK

RGB_KEYS = {
    "kHeadColor": "observation.images.head",
    "kHandLeftColor": "observation.images.left_wrist",
    "kHandRightColor": "observation.images.right_wrist",
}


def load_policy(checkpoint, dataset, device="cuda"):
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    train_config = json.loads((checkpoint / "train_config.json").read_text())
    dataset_config = train_config["dataset"]
    metadata = LeRobotDatasetMetadata(dataset_config["repo_id"], root=dataset)
    if metadata.features["action"]["names"] != list(JOINTS):
        raise ValueError("The checkpoint's dataset does not use this G2 action order.")
    config = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(config, PI05Config):
        raise ValueError("Select a LeRobot pi05 checkpoint.")
    if not {"observation.state", *RGB_KEYS.values()} <= set(config.input_features or {}):
        raise ValueError("Checkpoint is missing G2 state or camera inputs.")
    if config.use_relative_actions or config.output_features["action"].shape != (len(JOINTS),):
        raise ValueError("Checkpoint must predict the 16 absolute G2 joint/gripper commands.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --policy-device cpu to run inference on the CPU.")
    if device == "cpu":
        torch.set_num_threads(8)
    config.device = device
    config.pretrained_path = checkpoint
    config.pretrained_revision = None
    config.compile_model = False
    policy = make_policy(config, ds_meta=metadata).eval()
    before, after = make_pre_post_processors(
        config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    shapes = {stream: tuple(metadata.features[key]["shape"]) for stream, key in RGB_KEYS.items()}

    def reset(seed):
        torch.manual_seed(seed)
        policy.reset()
        before.reset()
        after.reset()

    @torch.inference_mode()
    def predict(observation, steps):
        state = observation["state"]
        if state.shape != (len(JOINTS),) or not np.isfinite(state).all():
            raise ValueError("Invalid measured G2 state.")
        row = {"observation.state": torch.from_numpy(state), "task": TASK}
        for stream, key in RGB_KEYS.items():
            img = observation[stream]
            if img.shape != shapes[stream] or img.dtype != np.uint8:
                raise ValueError(f"{stream} must be uint8 RGB of shape {shapes[stream]}.")
            row[key] = torch.from_numpy(img).permute(2, 0, 1).float() / 255
        actions = policy.predict_action_chunk(before(row))
        return after(actions)[0, :steps].cpu().float().numpy()

    return reset, predict, config.chunk_size


def serve(args):
    reset, predict, horizon = load_policy(args.checkpoint, args.dataset, args.device)
    if not 1 <= args.action_steps <= horizon:
        raise ValueError(f"Execution horizon must be within 1–{horizon} actions.")
    # A filesystem socket in a private, shared directory works with Docker
    # networking disabled. Only NumPy arrays and JSON cross the boundary.
    with Listener(str(args.socket), family="AF_UNIX") as listener:
        args.socket.with_suffix(".ready").touch()
        print("LeRobot pi05 policy ready.", flush=True)
        while True:
            with listener.accept() as client:
                first = True
                while True:
                    try:
                        payload = client.recv_bytes(maxlength=5_000_000)
                    except (EOFError, ConnectionResetError):
                        break
                    try:
                        with np.load(io.BytesIO(payload), allow_pickle=False) as obs:
                            if first:
                                reset(int(obs["seed"]))
                                first = False
                            started = time.monotonic()
                            actions = predict(obs, args.action_steps)
                        if actions.shape != (args.action_steps, len(JOINTS)) or not np.isfinite(actions).all():
                            raise ValueError("Policy returned an invalid action chunk.")
                        response = {"action": actions.tolist(), "seconds": time.monotonic() - started}
                    except Exception as error:
                        client.send_bytes(json.dumps({"error": str(error)}).encode())
                        raise
                    client.send_bytes(json.dumps(response).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    serve(parser.parse_args())
