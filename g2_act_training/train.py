"""A plain PyTorch training loop around LeRobot's official ACT policy/processor.

Configuration lives in config.yaml. No changes to the LeRobot package or the
original simulation data. TensorBoard and JSONL receive the same scalar metrics.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from common import CAMERAS, ROOT, load_config, project_path, save_json


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def make_datasets(cfg):
    data, policy = cfg["data"], cfg["policy"]
    root = project_path(data["output"])
    manifest = json.loads((root / "preparation.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Dataset preparation is incomplete")
    expected = manifest["configuration"]
    for key in ["num_episodes", "validation_episodes", "image_size", "fps", "repo_id"]:
        if expected[key] != data[key]:
            raise ValueError(f"Dataset config changed ({key}); prepare to a new data.output first")
    if expected["seed"] != cfg["seed"]:
        raise ValueError("Split seed changed; prepare to a new data.output first")
    kwargs = dict(repo_id=data["repo_id"], root=root,
                  delta_timestamps={"action": [i/data["fps"] for i in range(policy["chunk_size"])]},
                  video_backend="pyav")
    train = LeRobotDataset(episodes=manifest["train_episodes"], **kwargs)
    validation = LeRobotDataset(episodes=manifest["validation_episodes"], **kwargs)
    return train, validation, root, manifest


def make_policy(cfg, stats):
    height, width = cfg["data"]["image_size"]
    inputs = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(16,))}
    inputs.update({f"observation.images.{camera}":
                   PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width)) for camera in CAMERAS})
    policy_cfg = ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(16,))},
        device=cfg["training"]["device"], push_to_hub=False,
        optimizer_lr=cfg["training"]["learning_rate"],
        optimizer_lr_backbone=cfg["training"]["backbone_learning_rate"],
        optimizer_weight_decay=cfg["training"]["weight_decay"],
        **cfg["policy"],
    )
    model = ACTPolicy(policy_cfg).to(policy_cfg.device)
    preprocessor, postprocessor = make_act_pre_post_processors(policy_cfg, stats)
    return model, preprocessor, postprocessor


def save_checkpoint(directory, model, optimizer, preprocessor, postprocessor, step, best, cfg):
    """Save model + normalization + optimizer state; publish only a complete folder."""
    staging = directory.with_name(directory.name + ".partial")
    staging.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(staging / "pretrained_model")
    preprocessor.save_pretrained(staging / "pretrained_model", config_filename="policy_preprocessor.json")
    postprocessor.save_pretrained(staging / "pretrained_model", config_filename="policy_postprocessor.json")
    torch.save({"step": step, "best_validation_l1": best, "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state(), "python_rng": random.getstate(), "config": cfg},
               staging / "training_state.pt")
    staging.rename(directory)


def train(cfg, run_name, smoke=False, resume=None, initialize_from=None):
    if resume is not None and initialize_from is not None:
        raise ValueError('Choose resume OR initialize-from')
    settings = cfg["training"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run on the GPU host (outside the restricted sandbox).")
    torch.set_num_threads(settings["cpu_threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    if settings["amp_dtype"] not in ["bfloat16", "float32"]:
        raise ValueError("amp_dtype must be bfloat16 or float32")
    if settings["amp_dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Selected GPU does not support bfloat16")
    device = torch.device(settings["device"])
    print(f"GPU: {torch.cuda.get_device_name(device)}; PyTorch {torch.__version__}; CUDA {torch.version.cuda}", flush=True)
    training_data, validation_data, dataset_root, manifest = make_datasets(cfg)
    stats = json.loads((dataset_root / "training_stats.json").read_text())
    stats = {key: {name: torch.tensor(value, dtype=torch.float32) for name, value in entry.items()}
             for key, entry in stats.items()}
    model, preprocessor, postprocessor = make_policy(cfg, stats)
    if initialize_from is not None:
        from safetensors.torch import load_file
        initialize_from = Path(initialize_from).resolve()
        model.load_state_dict(load_file(str(initialize_from/'model.safetensors')))
        print(f'Initialized model weights from {initialize_from}; new optimizer/run', flush=True)
    optimizer = torch.optim.AdamW(model.get_optim_params(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"], fused=True)
    if smoke:
        settings = dict(settings, steps=5, log_every=1,
                        validate_every=5, validation_batches=2, save_every=5)
    output = project_path(settings["output"]) / run_name
    start_step, best = 0, float("inf")
    if resume is not None:
        resume = Path(resume).resolve()
        saved = torch.load(resume / "training_state.pt", map_location="cpu", weights_only=False)
        for key in ["data", "policy", "seed"]:
            if saved["config"][key] != cfg[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(resume / "pretrained_model/model.safetensors")))
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        start_step, best = saved["step"], saved["best_validation_l1"]
    if settings["steps"] <= start_step:
        raise ValueError("training.steps must exceed the checkpoint step; disable --smoke-test when resuming later checkpoints")
    if settings["keep_last_checkpoints"] < 1:
        raise ValueError("keep_last_checkpoints must be at least 1")
    if output.exists():
        raise FileExistsError(f"Run directory exists: {output}. Choose a new --run-name (also when resuming).")
    output.mkdir(parents=True)
    cfg_resolved = dict(cfg, effective_training=settings, initial_checkpoint=str(initialize_from) if initialize_from else None)
    save_json(output / "config.json", cfg_resolved)
    save_json(output / "dataset_split.json", manifest)
    generator = torch.Generator().manual_seed(cfg["seed"] + start_step)
    loader_args = dict(batch_size=settings["batch_size"], num_workers=settings["num_workers"],
                       pin_memory=True, worker_init_fn=seed_worker,
                       persistent_workers=settings["num_workers"] > 0)
    if settings["num_workers"] > 0:
        loader_args.update(multiprocessing_context="spawn", prefetch_factor=2)
    sampler = None
    if cfg.get('sampling', {}).get('mode') == 'transition':
        from sampling import make_sampling_weights
        weights, summary = make_sampling_weights(manifest, cfg['sampling'], training_data)
        sampler = WeightedRandomSampler(torch.as_tensor(weights), len(weights), replacement=True, generator=generator)
        save_json(output/'sampling_summary.json', summary)
        print('Transition-focused sampling:', summary['phases'], flush=True)
    loader = DataLoader(training_data, shuffle=sampler is None, sampler=sampler, generator=generator,
                        drop_last=True, **loader_args)
    # A fixed random subset of HELD-OUT frames keeps periodic checks affordable.
    val_count = min(len(validation_data), settings["validation_batches"] * settings["batch_size"])
    val_ids = np.random.default_rng(cfg["seed"]).choice(len(validation_data), val_count, replace=False).tolist()
    val_loader = DataLoader(Subset(validation_data, val_ids), shuffle=False, **loader_args)
    writer = SummaryWriter(str(output / "tensorboard"), flush_secs=10)
    writer.add_text("configuration", json.dumps(cfg_resolved, indent=2), start_step)
    iterator = iter(loader)
    started, interval_started = time.monotonic(), time.monotonic()
    interval_metrics, interval_steps = {}, 0
    status = {"status": "running", "pid": os.getpid(), "step": start_step, "target_steps": settings["steps"],
              "device": torch.cuda.get_device_name(device), "smoke_test": smoke,
              "train_episodes": len(manifest["train_episodes"]),
              "validation_episodes": len(manifest["validation_episodes"])}
    save_json(output / "status.json", status)
    print(f"Run: {output}; {len(training_data)} training frames, {val_count} fixed validation frames", flush=True)
    amp_dtype = torch.bfloat16 if settings["amp_dtype"] == "bfloat16" else None

    def autocast():
        return torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else nullcontext()

    def record(values, step):
        for key, value in values.items():
            writer.add_scalar(key, value, step)
        with (output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(step=step, **values), allow_nan=False) + "\n")

    try:
        for step in range(start_step+1, settings["steps"]+1):
            model.train()
            try:
                raw = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                raw = next(iterator)
            batch = preprocessor(raw)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                loss, losses = model(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            values = {"train/loss": loss.item(), "train/grad_norm": float(grad),
                      **{f"train/{key}": value for key, value in losses.items()}}
            for key, value in values.items():
                interval_metrics[key] = interval_metrics.get(key, 0.) + value
            interval_steps += 1
            if step % settings["log_every"] == 0 or step == start_step+1:
                elapsed = time.monotonic()-interval_started
                values = {key: value/interval_steps for key, value in interval_metrics.items()}
                values.update({"performance/steps_per_second": interval_steps/elapsed,
                               "performance/gpu_memory_gb": torch.cuda.max_memory_allocated(device)/1024**3,
                               "optimizer/learning_rate": optimizer.param_groups[0]["lr"]})
                record(values, step)
                print(f"Step {step}/{settings['steps']} loss={values['train/loss']:.5f} "
                      f"L1={values['train/l1_loss']:.5f} speed={values['performance/steps_per_second']:.2f} steps/s", flush=True)
                interval_metrics, interval_steps, interval_started = {}, 0, time.monotonic()
                status.update(step=step, elapsed_seconds=time.monotonic()-started)
                save_json(output / "status.json", status)
            if step % settings["validate_every"] == 0 or step == settings["steps"]:
                model.eval()
                sums, samples = {}, 0
                with torch.no_grad():
                    for raw_val in val_loader:
                        with autocast():
                            val_loss, val_losses = model(preprocessor(raw_val))
                        n = len(raw_val["observation.state"])
                        for key, value in {"loss": val_loss.item(), **val_losses}.items():
                            sums[key] = sums.get(key, 0.) + value*n
                        samples += n
                val_metrics = {f"validation/{key}": value/samples for key, value in sums.items()}
                record(val_metrics, step)
                score = val_metrics["validation/l1_loss"]
                print(f"Validation step {step}: L1={score:.5f} ({samples} held-out frames)", flush=True)
                if score < best:
                    best = score
                    new_best = output / "checkpoints" / f"best_step_{step:06d}"
                    save_checkpoint(new_best, model, optimizer, preprocessor, postprocessor, step, best, cfg)
                    for old in new_best.parent.glob("best_step_*"):
                        if old != new_best:
                            shutil.rmtree(old)
                    temp_link = new_best.parent / "best.new"
                    temp_link.symlink_to(new_best.name)
                    temp_link.replace(new_best.parent / "best")
            if step % settings["save_every"] == 0 or step == settings["steps"]:
                checkpoint = output / "checkpoints" / f"step_{step:06d}"
                save_checkpoint(checkpoint, model, optimizer, preprocessor, postprocessor, step, best, cfg)
                temp_link = checkpoint.parent / "last.new"
                temp_link.symlink_to(checkpoint.name)
                temp_link.replace(checkpoint.parent / "last")
                regular = sorted(checkpoint.parent.glob("step_*"))
                for old in regular[:-settings["keep_last_checkpoints"]]:
                    shutil.rmtree(old)
                writer.flush()
        status.update(status="complete", step=settings["steps"], best_validation_l1=best,
                      elapsed_seconds=time.monotonic()-started)
        save_json(output / "status.json", status)
        print(f"Training complete. Best model: {output}/checkpoints/best/pretrained_model", flush=True)
    except BaseException as exc:
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        save_json(output / "status.json", status)
        raise
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "config.yaml")
    parser.add_argument("--run-name", default="act_g2_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--smoke-test", action="store_true", help="Five GPU steps, validation, and checkpoint test")
    parser.add_argument("--resume", type=Path, help="Checkpoint directory (use a NEW run name)")
    parser.add_argument("--initialize-from", type=Path, help="Pretrained model directory; weights only, new optimizer and step count")
    args = parser.parse_args()
    train(load_config(args.config), args.run_name, args.smoke_test, args.resume, args.initialize_from)
