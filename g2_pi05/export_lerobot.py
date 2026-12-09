"""Export an accepted cuMotion episode as a native LeRobot v3 dataset."""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pi05.configuration_pi05 import PI05Config

from record_lift import TASK


CAMERAS = {
    "kHeadColor": "observation.images.head",
    "kHandLeftColor": "observation.images.left_wrist",
    "kHandRightColor": "observation.images.right_wrist",
}


def load_episode(episode, frames_dir=None):
    with np.load(episode / "motion.npz") as motion:
        state = motion["state"].astype(np.float32)
        action = motion["action"].astype(np.float32)
        joints = motion["joint_names"].tolist()
        fps = int(motion["fps"])
        times = motion["timestamp"]
        phases = motion["phase"].tolist()
    result = json.loads((episode / "result.json").read_text())
    rgb_episode = episode if frames_dir is None else frames_dir / episode.name
    frames = len(state)
    if frames != int((rgb_episode / "render_complete").read_text()) or frames != result["frames"]:
        raise ValueError("RGB and state frame counts differ.")
    if state.shape != action.shape or state.shape != (frames, len(joints)):
        raise ValueError("State and action shapes differ from the joint metadata.")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Nonfinite state or action.")
    if not np.allclose(times, np.arange(frames)/fps, atol=1e-4):
        raise ValueError("Dataset timestamps do not match the fixed capture cadence.")
    if not {"approach", "descend", "close", "lift", "hold"} <= set(phases):
        raise ValueError("Episode must contain a complete approach, grasp, lift and hold.")

    features = {key: {"dtype": "float32", "shape": (len(joints),), "names": joints}
                for key in ("observation.state", "action")}
    paths = {}
    for camera, key in CAMERAS.items():
        folder = rgb_episode / "frames" / camera
        paths[key] = sorted(folder.glob("*.jpg"))
        if [path.stem for path in paths[key]] != [f"{i:06d}" for i in range(frames)]:
            raise ValueError(f"Missing or out-of-order frames in {folder}.")
        with Image.open(paths[key][0]) as image:
            features[key] = {"dtype": "video", "shape": (image.height, image.width, 3),
                             "names": ["height", "width", "channels"]}
    return state, action, result, joints, fps, features, paths


def export(episode, output, repo_id):
    export_episodes([episode], output, repo_id)


def export_episodes(episodes, output, repo_id, *, frames_dir=None, offline_encode=False):
    first = load_episode(episodes[0], frames_dir)
    _, _, _, joints, fps, features, _ = first
    max_episode_frames = max(json.loads((episode / "result.json").read_text())["frames"]
                             for episode in episodes)
    dataset = LeRobotDataset.create(
        repo_id=repo_id, root=output, fps=fps, robot_type="agibot_g2_bimanual",
        features=features, use_videos=True, video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, preset="fast", g=fps),
        # LeRobot drops frames if the encoder queue fills. Budget one episode
        # per stream so CPU stalls cannot remove training observations.
        streaming_encoding=not offline_encode, encoder_threads=2, encoder_queue_maxsize=max_episode_frames,
        video_files_size_in_mb=100,
    )
    checks = []
    frames = 0
    try:
        for index, episode in enumerate(episodes):
            state, action, result, names, rate, schema, paths = (
                first if index == 0 else load_episode(episode, frames_dir)
            )
            if names != joints or rate != fps or schema != features:
                raise ValueError(f"Episode schema differs in {episode}.")
            for i, (state_row, action_row) in enumerate(zip(state, action, strict=True)):
                row = {"observation.state": state_row, "action": action_row, "task": TASK}
                for key, images in paths.items():
                    with Image.open(images[i]) as image:
                        row[key] = np.asarray(image.convert("RGB"))
                dataset.add_frame(row)
            dataset.save_episode()
            checks.extend((frames + i, action[i].copy()) for i in (0, len(state) // 2, len(state) - 1))
            frames += len(state)
            print(f"Exported {index + 1}/{len(episodes)} from {episode.name}", flush=True)
    finally:
        dataset.finalize()

    verify_export(episodes, output, repo_id, first, checks, frames)


def verify_export(episodes, output, repo_id, first, checks, frames):
    _, _, _, joints, fps, features, _ = first
    policy = PI05Config(device="cpu")
    readback = LeRobotDataset(repo_id, root=output, video_backend="pyav",
                              delta_timestamps={"action": [i / fps for i in range(policy.chunk_size)]})
    if len(readback.meta.episodes) != len(episodes) or len(readback) != frames:
        raise ValueError("The exported dataset has an incorrect episode or frame count.")
    # Check Pi0.5-shaped readback across the start, middle and end of the dataset.
    for i, expected in checks[::max(1, (len(checks) - 1) // 8)] + [checks[-1]]:
        item = readback[i]
        assert item["task"] == TASK
        assert tuple(item["observation.state"].shape) == (len(joints),)
        assert tuple(item["action"].shape) == (policy.chunk_size, len(joints))
        assert np.allclose(item["action"][0].numpy(), expected)
        for key in CAMERAS.values():
            height, width, _ = features[key]["shape"]
            assert tuple(item[key].shape) == (3, height, width)
    for key in CAMERAS.values():
        decoded = 0
        for path in sorted((output / "videos" / key).rglob("*.mp4")):
            with av.open(path) as video:
                decoded += sum(1 for _ in video.decode(video=0))
        if decoded != frames:
            raise ValueError(f"{key} decoded {decoded} frames, expected {frames}.")
    summary = {
        **(first[2] if len(episodes) == 1 else {}),
        "format": "LeRobot v3", "episodes": len(readback.meta.episodes), "frames": frames,
        "state_action_order": joints, "gripper_units": "fraction open, 0 closed and 1 open",
        "arm_units": "radians", "action": "absolute joint position targets",
        "rgb": {key: features[key]["shape"] for key in CAMERAS.values()},
        "pi05_action_chunk_readback": policy.chunk_size,
        "source_episodes": [str(episode) for episode in episodes],
    }
    (output / "sample_validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Verified the Pi0.5-shaped readback for {frames} frames in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/g2_pi05_cumotion_sample")
    parser.add_argument("--frames-dir", type=Path, help="Directory holding the rendered episode RGB frames.")
    parser.add_argument("--offline-encode", action="store_true", help="Encode saved frames after each episode.")
    args = parser.parse_args()
    export_episodes(args.episode, args.output, args.repo_id,
                    frames_dir=args.frames_dir, offline_encode=args.offline_encode)


if __name__ == "__main__":
    main()
