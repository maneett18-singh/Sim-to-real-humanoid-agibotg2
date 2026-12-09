"""Check the actual native LeRobot dataset and chunk boundaries before training."""
import json
import numpy as np
import pandas as pd
import torch
from common import CAMERAS, load_config, project_path, save_json
from prepare_dataset import resize_with_padding
from train import make_datasets


def check():
    cfg = load_config()
    train, validation, root, manifest = make_datasets(cfg)
    assert len(manifest["train_episodes"]) == cfg["data"]["num_episodes"] - cfg["data"]["validation_episodes"]
    assert len(manifest["validation_episodes"]) == cfg["data"]["validation_episodes"]
    assert set(manifest["train_episodes"]).isdisjoint(manifest["validation_episodes"])
    source = project_path(cfg["data"]["source"])
    info = json.loads((source / "meta/info.json").read_text())
    # Reconstruct train-only statistics independently from source Parquet files.
    states, actions = [], []
    first_frames = None
    for i in manifest["train_episodes"]:
        path = source / info["data_path"].format(episode_chunk=i//info["chunks_size"], episode_index=i)
        df = pd.read_parquet(path)
        states.append(np.stack(df["observation.state"]))
        actions.append(np.stack(df["action"]))
        if first_frames is None:
            first_frames = len(df)
    saved_stats = json.loads((root / "training_stats.json").read_text())
    for key, values in [("observation.state", states), ("action", actions)]:
        values = np.concatenate(values).astype(np.float64)
        np.testing.assert_allclose(saved_stats[key]["mean"], values.mean(0), atol=1e-8)
        np.testing.assert_allclose(saved_stats[key]["std"], values.std(0), atol=1e-8)
    first, last = train[0], train[first_frames-1]
    for sample in [first, last, validation[0]]:
        assert sample["observation.state"].shape == (16,)
        assert sample["action"].shape == (cfg["policy"]["chunk_size"], 16)
        for camera in CAMERAS:
            image = sample[f"observation.images.{camera}"]
            assert image.shape == (3, *cfg["data"]["image_size"])
            assert torch.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
        assert torch.isfinite(sample["action"]).all()
    assert not last["action_is_pad"][0]
    assert last["action_is_pad"][1:].all(), "Action chunks must not cross into another episode"
    torch.testing.assert_close(last["action"], last["action"][:1].expand_as(last["action"]))
    image = np.full((100, 200, 3), 200, dtype=np.uint8)
    resized = resize_with_padding(image, (320, 320))
    assert (resized[:80] == 0).all() and (resized[240:] == 0).all()
    assert (resized[80:240] == 200).all()
    report = {"native_lerobot_load": True, "train_episodes": len(manifest["train_episodes"]),
              "validation_episodes": len(manifest["validation_episodes"]),
              "training_frames": len(train), "validation_frames": len(validation),
              "disjoint_episode_split": True, "normalization_uses_train_only": True,
              "three_camera_shapes": [3, *cfg["data"]["image_size"]],
              "chunk_boundary_padding_verified": True, "aspect_ratio_padding_verified": True}
    save_json(root / "checks.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    check()
