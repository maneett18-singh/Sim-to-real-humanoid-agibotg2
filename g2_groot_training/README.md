# GR00T N1.7 fine-tuning for G2 loaded-bin lifting

This separate project follows NVIDIA's NEW_EMBODIMENT recipe:
https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/finetune_new_embodiment.md

It reuses the cached N1.7 source/environment from `../groot_g2_eval/external/Isaac-GR00T`
and cached `nvidia/GR00T-N1.7-3B` weights at `../groot_g2_eval/external/checkpoint`.
Source revision: c56f54128d92f743889b7e4cecfc1ceafd88739e.
Base checkpoint revision: 2fc962b973bccdd5d8ce4f67cc63b264d6886495.
Upstream files, ACT, DP3 and original recordings are not edited.

## Prepared data and robot definition

- First 54 source episodes match ACT/DP3: 50 train, original episodes 4/23/34/40
  held out and reindexed 0/1/2/3 in `datasets/validation`.
- LeRobot v2 data live under `datasets/train` and `datasets/validation`.
  Videos are symbolic links, with no duplicate encoding or resizing. Numeric
  Parquet episode/global indices are rewritten in local copies only.
- RGB observations: head, left wrist, right wrist. Depth/pointclouds are not inputs
  to this standard GR00T recipe. The wrist-depth DP3 experiment stays separate.
- Register `NEW_EMBODIMENT` in `g2_config.py`: 14 arm joints plus two grippers.
  Parquet arm targets remain absolute radians. The official processor converts
  them to state-relative actions once. Gripper targets remain absolute:
  **0 closed, 1 open**. Do not use the old DROID transfer's inverted convention.
- Language comes from `annotation.human.task_description` / task index metadata.
- State/action normalization and relative statistics are recomputed separately
  for this split; training statistics exclude held-out episodes.
- The loader decoded one complete 747-frame episode with all three cameras;
  `data_checks.json` records its columns. `setup_checks.json` records CPU config
  validation. Neither report claims a verified GPU optimizer update.

## Commands

Mixed-aspect camera images use the upstream `letter_box_transform` option in
`config.yaml`: pad to square, then resize before stacking the views. This avoids
the `256 x 410` versus `256 x 311` tensor error without rewriting source videos.
Keep it enabled for both training and inference (it is saved in the processor).
Run `source scripts/env.sh; "$GROOT_G2_PYTHON" check_image_shapes.py` for a CPU
check using actual head/wrist frames and the upstream training/evaluation transforms.
The current run uses `outputs/groot_g2_54_v5`; failed earlier runs are preserved.
The pinned processor loader ignores the letterbox keyword override. The launcher
therefore builds `.runtime/base_checkpoint_images`: two small JSON configurations
with letterboxing enabled and symlinks to the unchanged original weights/files.
`check_image_shapes.py` loads this checkpoint through `AutoProcessor.from_pretrained`
and verifies the actual loaded transforms, including cross-view replay/stacking.

For the 32 GB RTX 5090, `training.load_bf16: true` loads the frozen backbone
in BF16 while the trainable action head stays FP32. BF16 autocast alone did not
reduce frozen weight storage. `optimizer: adamw_torch_fused` also reduces AdamW
temporary allocations. A two-update check passed with effective batch 8, all
three cameras, peak allocated 29.80 GiB and peak reserved 30.54 GiB. This leaves
little room for other GPU applications. The result is saved in
`outputs/groot_g2_54_v5_smoke/gpu_memory.json`.
`bash scripts/train.sh --smoke-test` runs two updates in a separate output
directory and saves test weights at completion; use a fresh output name to repeat it.

```bash
cd /home/administrator/Maneet/physical_ai/g2_groot_training
bash scripts/setup.sh                  # CPU data/config checks; already passed
bash scripts/train.sh --dry-run        # inspect configuration without loading model
# After DP3 finishes and disk space is available:
bash scripts/train.sh
```

The launcher refuses GPU training while `g2_dp3_training/multiview_status.json`
says running. It also requires 25 GB free before launch and refuses an existing
output directory. It never deletes previous datasets or checkpoints. This setup
does not automatically queue the full GR00T run. The two-update GPU check has passed.

For a run that survives SSH disconnect:

```bash
mkdir -p logs
setsid bash scripts/train.sh > logs/groot_g2_54_v1.log 2>&1 < /dev/null &
tail -f logs/groot_g2_54_v1.log
```

Defaults in `config.yaml`: 2,000 optimizer updates; microbatch 1; accumulation 8
(effective batch 8); BF16; gradient checkpointing; frozen language/vision backbone;
trainable multimodal projector and diffusion action head. These are conservative
single-5090 settings verified for two optimizer updates with the memory figures
above. Longer training has not yet been verified.

A single final checkpoint is saved at update 2,000. `save_only_model: true` avoids
large optimizer snapshots on the nearly full disk: the checkpoint works for
inference but cannot resume optimizer training. To enable resumable checkpoints,
set false and provide substantially more storage. Model weights alone can occupy
several GB; the launcher guard is a minimum, not a guarantee for arbitrary settings.

TensorBoard logs are added through a small explicit Trainer adapter in
`finetune.py`; the original GR00T training loop and source stay unchanged:

```bash
bash scripts/tensorboard.sh
```

Server: http://127.0.0.1:6008. From Windows forward with
`ssh -L 6008:127.0.0.1:6008 administrator@PIAMBLLM002`.
No Weights & Biases login/upload is used.

## Evaluate after fine-tuning

For a physical closed-loop rollout on original held-out scene 4:

```bash
bash scripts/rollout.sh --episode 4
```

Outputs are in a new timestamped folder under `outputs/rollouts/`: `preview.mp4`,
`head.mp4`, `wrist_left.mp4`, `wrist_right.mp4`, `rollout.npz` and `result.json`.
The checkpoint defaults to `config.yaml`'s completed training output; use
`--checkpoint /absolute/path` for another checkpoint. Other held-out source
scenes are 23, 34 and 40. Default duration is 30 seconds of simulation time.
The official GR00T policy observes native-resolution RGB, measured joints and
the training task instruction; its saved processor handles letterboxing and
decodes relative arm predictions into absolute targets. Execute 8 commands per
prediction by default (`--action-steps`). Joint bounds and the existing
0.06-radian/frame command limit remain active. There is no action blending,
expert controller, planning, attachment, or pose replay during the policy loop.
Only the initial scene reset uses saved starting poses. This reuses the ACT
physics/video bridge and DP3's Ruckig loading compatibility fix in local copies.

For separate **open-loop action error** evaluation:

```bash
bash scripts/evaluate.sh
```

This calls the official open-loop evaluator on all four held-out episodes and
saves ground-truth/predicted action plots under `outputs/open_loop`. It does not
run a physical simulator rollout or establish successful bin lifting. The pinned
cached source does not support periodic validation in its dataset factory, so
fine-tuning uses eval_strategy=no; held-out evaluation is a separate command.
Do not include the held-out folders in the training dataset path.

The environment is reused without new package installation. `scripts/env.sh`
adds the already-existing private FFmpeg libraries so TorchCodec can decode the
recorded videos. Backbone weights/tokenizer must remain accessible in the
existing Hugging Face cache; any access/dependency failures are reported rather
than replaced with random initialization.
