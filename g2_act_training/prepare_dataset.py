"""Create a native LeRobot v3 dataset from the validated G2 v2.1 export.

Uses LeRobot's writer (not hand-written v3 metadata), with streaming video
encoding so temporary PNG sequences do not consume the disk. No GPU required.
"""
import argparse
from contextlib import ExitStack
import json
import time

import av
import cv2
import numpy as np
import pandas as pd

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from common import CAMERAS, ROOT, load_config, project_path, save_json
from image_utils import resize_with_padding

av.logging.set_level(av.logging.ERROR)


def prepare(cfg):
    data_cfg = cfg["data"]
    source, output = project_path(data_cfg["source"]), project_path(data_cfg["output"])
    info = json.loads((source / "meta/info.json").read_text())
    conversion = json.loads((source / "meta/conversion.json").read_text())
    if conversion["status"] != "validated":
        raise ValueError("Source G2 export must be validated first")
    count, val_count = data_cfg["num_episodes"], data_cfg["validation_episodes"]
    if not 0 < val_count < count <= info["total_episodes"]:
        raise ValueError("Need enough completed episodes and a nonempty train/validation split")
    if data_cfg["fps"] != info["fps"]:
        raise ValueError("FPS must match original data; this script does not resample time")
    signature = {"source": str(source), "num_episodes": count,
                 "validation_episodes": val_count, "seed": cfg["seed"],
                 "image_size": data_cfg["image_size"], "fps": data_cfg["fps"],
                 "repo_id": data_cfg["repo_id"]}
    manifest_path = output / "preparation.json"
    if output.exists():
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text())
            if existing.get("status") == "complete" and existing["configuration"] == signature:
                print(f"Already prepared: {output}", flush=True)
                return
        raise FileExistsError(f"Output exists/incomplete or settings changed; choose a NEW data.output: {output}")
    val_ids = sorted(np.random.default_rng(cfg["seed"]).choice(count, val_count, replace=False).tolist())
    train_ids = [i for i in range(count) if i not in val_ids]
    height, width = data_cfg["image_size"]
    features = {
        key: {"dtype": "float32", "shape": (16,), "names": info["features"][key]["names"]}
        for key in ["observation.state", "action"]
    }
    features.update({f"observation.images.{camera}": {
        "dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
        for camera in CAMERAS})
    dataset = LeRobotDataset.create(
        repo_id=data_cfg["repo_id"], root=output, fps=data_cfg["fps"],
        robot_type="agibot_g2_bimanual", features=features, use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, preset="fast", g=2),
        streaming_encoding=True, encoder_threads=2, encoder_queue_maxsize=16,
        video_backend="pyav", metadata_buffer_size=1,
    )
    manifest = {"status": "preparing", "configuration": signature,
                "train_episodes": train_ids, "validation_episodes": val_ids,
                "source_episodes": conversion["source_episodes"][:count],
                "action_offset_frames": conversion["action_offset_frames"],
                "action_semantics": "absolute arm radians; gripper open target 0 closed / 1 open"}
    save_json(manifest_path, manifest)
    tasks = {row["task_index"]: row["task"] for row in
             map(json.loads, (source / "meta/tasks.jsonl").read_text().splitlines())}
    training_states, training_actions = [], []
    frames_total, started = 0, time.monotonic()
    try:
        for i in range(count):
            parquet = source / info["data_path"].format(episode_chunk=i//info["chunks_size"], episode_index=i)
            df = pd.read_parquet(parquet)
            state, action = np.stack(df["observation.state"]), np.stack(df["action"])
            if i in train_ids:
                training_states.append(state)
                training_actions.append(action)
            with ExitStack() as stack:
                decoders = {}
                for camera in CAMERAS:
                    path = source / info["video_path"].format(episode_chunk=i//info["chunks_size"],
                        episode_index=i, video_key=f"observation.images.{camera}")
                    container = stack.enter_context(av.open(str(path)))
                    stream = container.streams.video[0]
                    stream.thread_type = "AUTO"
                    stream.codec_context.thread_count = 2
                    if stream.frames != len(df) or float(stream.average_rate) != data_cfg["fps"]:
                        raise ValueError(f"Source video/state mismatch: {path}")
                    decoders[camera] = (iter(container.decode(stream)), stream.time_base)
                for t in range(len(df)):
                    frame = {"observation.state": state[t].copy(), "action": action[t].copy(),
                             "task": tasks[int(df["task_index"].iloc[t])]}
                    for camera, (decoder, time_base) in decoders.items():
                        image = next(decoder)
                        if abs(float(image.pts*time_base)-t/data_cfg["fps"]) > 1e-4:
                            raise ValueError(f"Camera timestamp mismatch: episode {i}, frame {t}")
                        frame[f"observation.images.{camera}"] = resize_with_padding(image.to_ndarray(format="rgb24"), (height, width))
                    dataset.add_frame(frame)
                for camera, (decoder, _) in decoders.items():
                    if next(decoder, None) is not None:
                        raise ValueError(f"Extra video frames: episode {i}, {camera}")
            dataset.save_episode()
            frames_total += len(df)
            print(f"Prepared {i+1}/{count}: {len(df)} frames; elapsed {time.monotonic()-started:.1f}s", flush=True)
    finally:
        dataset.finalize()
    # Use ONLY the training episodes for proprioception/action normalization.
    # ImageNet normalization matches the pretrained ResNet vision backbone.
    stats = {}
    for key, arrays in [("observation.state", training_states), ("action", training_actions)]:
        values = np.concatenate(arrays).astype(np.float64)
        stats[key] = {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                      "min": values.min(0).tolist(), "max": values.max(0).tolist()}
    for camera in CAMERAS:
        stats[f"observation.images.{camera}"] = {
            "mean": np.array([.485, .456, .406]).reshape(3, 1, 1).tolist(),
            "std": np.array([.229, .224, .225]).reshape(3, 1, 1).tolist()}
    save_json(output / "training_stats.json", stats)
    manifest.update(status="complete", total_frames=frames_total, prepare_seconds=time.monotonic()-started)
    save_json(manifest_path, manifest)
    print(f"Complete: {count} episodes ({len(train_ids)} train / {len(val_ids)} validation), {frames_total} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "config.yaml")
    prepare(load_config(parser.parse_args().config))
