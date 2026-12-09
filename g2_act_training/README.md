# G2 loaded-bin lift — ACT training

This project uses **Hugging Face LeRobot 0.7.0's official ACT policy**, ResNet18
backbone, VAE objective and action chunking. A small plain PyTorch training loop
adds local TensorBoard logging and held-out episode validation. The LeRobot
package, the Arena code, and the original simulation recordings are unchanged.

Official model description: https://huggingface.co/docs/lerobot/v0.7.0/en/act

The initial **10,000-step run `act_g2_54_v1` completed** on the RTX 5090.
The best held-out validation checkpoint is **step 8,000** (normalized L1
0.03371); the final step 10,000 checkpoint is also retained. Inspect logs with:

```bash
cd /home/administrator/Maneet/physical_ai/g2_act_training
tail -f logs/act_g2_54_v1.log
cat outputs/act_g2_54_v1/status.json
```

Setup checks passed: native dataset loading, train-only normalization, episode
boundary padding, full-batch GPU updates, TensorBoard events, checkpoint saving
and a resumed GPU update. Results: `setup_checks.json` and
`datasets/g2_lift_54/checks.json`. Smoke-test runs appear separately in TensorBoard.

## Watch the trained policy in Isaac Sim

```bash
cd /home/administrator/Maneet/physical_ai/g2_act_training
bash scripts/evaluate.sh --episode 4 --seconds 30
```

This loads the **best checkpoint**, resets to held-out scene 4's original starting
configuration, then lets ACT control the robot from live head/wrist images and
measured joints. No recorded expert actions, motion planner or object attachment
controls the episode. ACT predicts a 50-action chunk and replans after executing
10 actions at 30 Hz. Arm targets are limited to joint bounds and 0.06 radians
of change per frame; both raw predictions and applied commands are recorded.

Output is a new directory under `outputs/rollouts/` containing:

- `preview.mp4`: head + both wrist views, simulation time and measured lift.
- `head.mp4`, `wrist_left.mp4`, `wrist_right.mp4`: native camera views.
- `result.json`: measured lift/contact/tilt/part containment and task success.
- `rollout.npz`: measured states, raw/applied actions and object/contact traces.
- `evaluation.json`, `simulate.log`, `policy_server.log`: provenance and diagnostics.

The first completed check is
`outputs/rollouts/act_best_episode4_run02/preview.mp4` (30 seconds, step-8,000
checkpoint, held-out scene 4). **It failed to lift**: the arms approached then
stalled, with both grippers remaining open and no hand/bin contact. Measured
maximum bin lift was below one micrometre. This is an observed closed-loop
failure despite low offline validation L1; do not treat that checkpoint as a
successful bin-lifting policy yet. All four videos decoded to 900 frames at 30 FPS.

The video shows an actual physical rollout, including failure if the learned
policy fails. Initial object poses are restored only before the episode starts.
The renderer uses interactive RTX rather than the dataset's offline path tracing;
this can change appearance. This is one held-out-scene check, not a success-rate
benchmark. Other held-out scene indices are **23, 34 and 40**.

Inference runs in the ACT venv while Isaac Sim runs in the existing Docker image,
connected by a localhost-only observation/action bridge. The bridge is closed at
the end. Original robot assets, source episodes and other containers are unchanged.

### Test a genuinely different NVIDIA bin

```bash
# One-time official NVIDIA asset download and USD tools:
uv pip install --python .venv/bin/python usd-core==25.11
source scripts/env.sh
.venv/bin/python download_nvidia_bin.py

# Use the known successful checkpoint unchanged, in held-out layout 23:
bash scripts/evaluate.sh --scene nvidia-klt --episode 23 --seconds 30 \
  --checkpoint outputs/act_transition_test/checkpoints/step_000500/pretrained_model
```

The asset is NVIDIA's Isaac KLT bin (`small_KLT.usd`), cached locally with its
visual dependency. Download sources and SHA-256 hashes are in
`assets/nvidia_klt/sources.json`. NVIDIA's asset terms apply; it is not a CC0 asset.

It is tested at **native scale**: visual dimensions **19.8×29.7×14.6 cm**, compared
with the training CAD bin's **59.4×39.6×22 cm**. The native rigid-body mass is
**0.56 kg**, and its nine compound box colliders are retained. The asset's
embedded demo light is disabled so scene lighting remains controlled.

The table, background, lighting and robot start come from held-out layout 23;
the old bin is replaced completely. The same number of CAD parts is laid out
inside the smaller bin, then physically settled before policy control starts.
Part containment uses the NVIDIA bin's measured inner walls and floor, rather
than the old CAD bin dimensions. No object pose writes occur during policy control.

ACT receives only its normal images and joint states. Its weights, gripper
threshold, action chunking and joint-command limits are unchanged. There is no
hand-target adjustment, new planner or fine-tuning for this bin. This tests a
new asset/size/material/physical-property combination; it does not isolate size
as the only changed factor and does not establish a success rate from one rollout.

Inspect `novel_scene.json` for measured geometry, interior bounds, native mass,
asset provenance and the changes made. `settled_scene.json` records the physical
starting poses and verifies that all parts start inside. Videos and `result.json`
use the same layout as the original evaluation.

**Completed unseen-bin test (held-out layout 23):**

| Test, same frozen step-500 ACT checkpoint | Measured maximum lift | Result |
|---|---|---|
| Original training-bin geometry | 0.50 cm | Contact established, but no successful lift |
| Native NVIDIA KLT bin | Below 0.001 cm | No hand/bin contact; no lift |

Final complete-asset video:
`outputs/rollouts/act_nvidia_klt_textured/preview.mp4`.
Original-bin versus NVIDIA-bin comparison:
`outputs/rollouts/act_nvidia_klt_textured/comparison.mp4`.
`test_report.json` in that folder records the frozen checkpoint SHA-256,
measurements and full decoding checks for both runs. All videos are 30 seconds,
900 frames at 30 FPS. Four CAD parts start physically settled inside the NVIDIA
bin. Its textures, native dimensions, compound colliders and 0.56-kg mass were
verified before the final test.

The old-bin control also failed in this layout, so this is evidence of limited
generalization to the new scene/asset combination; it does not isolate bin size
as the sole cause. The earlier successful rollout on layout 4 remains unchanged.

## What is prepared

- Exactly the **first 54 accepted episodes** from `../genie_sim/datasets/g2_lerobot_v1`.
- Native **LeRobot v3.0** data in `datasets/g2_lift_54`, created by LeRobot's writer.
- **50 training episodes / 4 held-out episodes**, split at whole-episode boundaries.
  With seed 42 the held-out episode indices are **4, 23, 34 and 40**.
- Three RGB cameras (`head`, `wrist_left`, `wrist_right`), each **320×320**.
  Resize with black padding preserves each camera's original aspect ratio.
- **30 Hz**, **16 state values** and **16 action targets**.
  Order: left arm 7, right arm 7, left gripper 1, right gripper 1.
- Arm targets are **absolute radians**; gripper targets are **0 closed / 1 open**.
  State grippers are measured normalized finger angles, not aperture in metres.
- The G2 export's next-recorded-command timing is preserved. The final hold
  action repeats; action chunks pad within each episode, never across episodes.
- State/action normalization is calculated using only training episodes in
  `training_stats.json`. Images use ImageNet normalization for the ResNet18.

The first run trains ACT for this G2 embodiment from demonstrations, with an
ImageNet-pretrained visual backbone. It is not fine-tuning a pretrained G2 ACT
policy. No dataset or model is uploaded to Hugging Face; no online tracker is used.

## Commands

```bash
cd /home/administrator/Maneet/physical_ai/g2_act_training

# Already installed; use to reproduce this isolated environment:
bash scripts/setup.sh

# Already prepared; rerunning verifies matching settings and reuses the data:
bash scripts/prepare.sh

# Check data, normalization, shapes and action-chunk boundaries:
source scripts/env.sh
.venv/bin/python check_dataset.py

# Five real GPU batches, validation and model/optimizer/processor checkpointing:
bash scripts/train.sh --smoke-test --run-name check_02

# Foreground training (stop with Ctrl+C):
bash scripts/train.sh --run-name act_g2_54_v2

# OR detached training that survives disconnecting SSH (choose one, not both):
bash scripts/start_training.sh act_g2_54_v2
tail -f logs/act_g2_54_v2.log
```

Use a **new run name** for each run; existing run directories/logs are refused.
The prepared dataset can be reused by any number of training runs.

## TensorBoard

```bash
cd /home/administrator/Maneet/physical_ai/g2_act_training
bash scripts/tensorboard.sh
```

On Ubuntu open **http://127.0.0.1:6006**. If using Windows through SSH, run this
in **Windows PowerShell** and leave it open:

```powershell
ssh -L 6006:127.0.0.1:6006 administrator@10.59.119.22
```

Then open **http://localhost:6006** in the Windows browser. If the server is
already running, do not start a second copy on the same port. To use another
port, edit `tensorboard.port` in `config.yaml` and forward that same port.

Select your run in TensorBoard. Main plots:

| Plot | Meaning |
|---|---|
| `train/loss` | ACT training objective: normalized action L1 plus weighted VAE KL |
| `train/l1_loss` | Normalized target-action reconstruction error |
| `train/kld_loss` | VAE regularization |
| `validation/l1_loss` | Held-out prediction error with the inference latent set to zero |
| `train/grad_norm` | Gradient magnitude before clipping |
| `performance/steps_per_second` | Throughput, including data loading; intervals can include validation/checkpoint time |
| `performance/gpu_memory_gb` | Peak PyTorch GPU memory allocation |

Validation uses a fixed random subset of up to **320 held-out frames** every
500 steps. It is an offline prediction check, not a physics rollout or bin-lift
success rate. Lower loss alone does not prove the deployed robot will succeed.

## Adjust the run in config.yaml

### Transition-focused pilot

`config_transition_test.yaml` runs a separate 500-update pilot initialized from
the original best checkpoint, with a new optimizer at 3e-5 (backbone 3e-6).
It samples approach/descent/grasp more often and gives a 20x weight to frames
within 20 recorded steps of each open-to-close transition. Label timing, action
representation, cameras and episode split stay the same. No held-out episodes
are used for this sampling or fine-tuning. The weights and expected phase
probabilities are saved in the run's `sampling_summary.json`.

```bash
bash scripts/train.sh --config config_transition_test.yaml \
  --initialize-from outputs/act_g2_54_v1/checkpoints/best/pretrained_model \
  --run-name act_transition_test_02

bash scripts/evaluate.sh --episode 4 --seconds 30 \
  --checkpoint outputs/act_transition_test_02/checkpoints/last/pretrained_model
```

`--initialize-from` loads model weights only and starts a new step count/optimizer.
It differs from `--resume`, which restores optimizer progress. The pilot is an
experiment, not a guaranteed grasp fix; compare its actual rollout with the
original video's failure. It changes sampling, initialization and learning rate,
so it is not a controlled ablation isolating sampling alone.

**Completed pilot result:** the final 500-update checkpoint successfully lifted
the bin on held-out scene 4. Final mean lift was **0.2070 m**, final hold drift
**0.00075 m**, final maximum tilt **1.13°**, both-hand hold contact **100%**, and
all parts stayed inside. This is one successful scene test, not a measured
success rate across all held-out scenes.

- New rollout: `outputs/rollouts/act_transition_episode4/preview.mp4`
- Before/after: `outputs/rollouts/act_transition_episode4/comparison.mp4`
- Measurements: `outputs/rollouts/act_transition_episode4/result.json`
- Tested checkpoint: `outputs/act_transition_test/checkpoints/step_000500/pretrained_model`

Use that **step-500 checkpoint** to reproduce the successful test. The pilot's
lowest offline validation loss was at step 250, so its `best` symlink selects a
different checkpoint; it has not been tested in closed loop. For this experiment,
the final checkpoint was selected before the rollout, without choosing based on
rollout outcomes. All five saved videos were decoded and verified at 900 frames,
30 FPS. The original failed rollout and original training checkpoints remain.

```bash
.venv/bin/python -m unittest test_sampling -v
```

### Normal training settings

| Setting | Default | Effect |
|---|---|---|
| `training.steps` | 10000 | Initial training budget; increase for a longer experiment |
| `training.batch_size` | 16 | Examples per update; reduce if GPU memory is tight |
| `training.learning_rate` | 0.0001 | Transformer learning rate |
| `training.backbone_learning_rate` | 0.00001 | ResNet learning rate |
| `training.num_workers` | 4 | CPU data-loading processes |
| `training.amp_dtype` | bfloat16 | RTX 5090 mixed precision; `float32` also supported |
| `policy.chunk_size` | 50 | Predict 50 actions = 1.67 seconds at 30 Hz |
| `policy.n_action_steps` | 10 | During deployment, execute ten actions before replanning |
| `training.validate_every` | 500 | Validation interval |
| `training.validation_batches` | 20 | Size of the fixed held-out evaluation subset |
| `training.save_every` | 1000 | Regular checkpoint interval |

Change training settings and use a new run name; no dataset conversion is needed.
Changing **image size, episode count, source, split seed or validation count**
requires a **new `data.output` directory** and another `prepare.sh` run. The
writer refuses to overwrite a completed or incomplete dataset. It does not resume
an interrupted conversion. Do not edit source files or package internals.

## Saved files and resume

```text
outputs/<run>/
  tensorboard/                      # TensorBoard event files
  metrics.jsonl                     # same scalar metrics in readable form
  status.json                       # PID, progress and running/complete/failed status
  config.json                       # effective settings used for this run
  dataset_split.json                # exact source episode mapping and split
  checkpoints/
    best/pretrained_model/          # best held-out L1 model + both processors
    last/                           # latest regular training checkpoint
    step_001000/training_state.pt   # optimizer, RNG states and step
```

The last two regular checkpoints and the best checkpoint are retained. `best`
and `last` are symlinks. Checkpoints include model weights, feature/ACT config,
normalization pre/postprocessors, optimizer and random states. Checkpoint
directories are published only after all files are saved. An interrupted update
does not overwrite an earlier checkpoint.

To resume optimizer/model progress, use a **new run name**:

```bash
bash scripts/train.sh --run-name act_g2_resumed \
  --resume outputs/act_g2_54_v1/checkpoints/last
```

`training.steps` is the total target step, not the number of additional steps.
Resume restores optimizer settings, so its learning rates come from the saved
optimizer. Sample shuffling restarts with a deterministic new ordering; exact
DataLoader position/prefetch state is not restored. Dataset, policy and split
settings must match the checkpoint. Resume only checkpoints you trust.

## GPU and runtime

Pinned stack: LeRobot 0.7.0, PyTorch 2.9.0 + CUDA 12.8, torchvision 0.24.0,
TorchCodec 0.8.0; full installed versions are in `requirements.lock.txt`.
The host's RTX 5090/595.99.02 driver was checked. GPU commands must run on the
GPU host; a restricted sandbox without `/dev/nvidia*` cannot train.

The shell wrappers set project-local Hugging Face/PyTorch caches. Video decoding
uses PyAV. The existing private FFmpeg runtime is used when present at
`../genie_sim/.runtime/g2_lerobot_ffmpeg/usr/lib/x86_64-linux-gnu`; override
`FFMPEG_LIB_DIR` if it moves. No system CUDA toolkit installation is required.

Future deployment in Isaac Sim needs a G2 adapter with the same joint order,
camera preprocessing and 30-Hz timing. Apply the saved inverse normalization to
predicted actions, clamp arm commands to limits, and threshold each gripper at
0.5 before mapping back to the existing open/close controller. This project sets
up training; it does not connect the learned policy to the physical robot.
