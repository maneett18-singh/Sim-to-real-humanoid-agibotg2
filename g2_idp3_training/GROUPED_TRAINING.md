# Grouped G2 training and reserved-size tests

## Current 97-episode run: tests after epochs 100, 200 and 300

The user stopped collection at 97 accepted episodes. Its separate training
configuration is `config_grouped_97.yaml`, run name
`idp3_g2_grouped97_300epochs_v1`. The training data and model settings are the
same as before enabling milestone tests. All 97 episodes train the model; the
four reserved outer-size scenes are never used for training or normalization.

`train.py --evaluate-every-epochs 100` saves an immutable checkpoint at the
exact completed epoch, pauses training, runs four 30-second physical tests,
decodes all four videos per scene, logs metrics in TensorBoard, then continues.
No action blending, expert trajectory, attachment or cuRobo planning controls
the policy during tests. These tests use unseen sizes of two training families.

| Epoch | Optimizer step | Checkpoint |
|---|---:|---|
| 100 | 106400 | `outputs/idp3_g2_grouped97_300epochs_v1/checkpoints/epoch_0100.pt` |
| 200 | 212800 | `outputs/idp3_g2_grouped97_300epochs_v1/checkpoints/epoch_0200.pt` |
| 300 | 319200 | `outputs/idp3_g2_grouped97_300epochs_v1/checkpoints/epoch_0300.pt` |

Videos/results are under
`outputs/rollouts/idp3_g2_grouped97_300epochs_v1/epoch_0100/` (and `epoch_0200`,
`epoch_0300`). Each scene contains `head.mp4`, `wrist_left.mp4`,
`wrist_right.mp4`, `preview.mp4`, `rollout.npz`, `result.json` and decoded-video
checks. The epoch's `summary.json` distinguishes physical policy failures from
evaluation setup errors. Failed setup folders are preserved on retry.

TensorBoard tags start with `evaluation/`: success fraction across the four
planned cases, completed-rollout/error counts, and per-scene lift, tilt, drift,
contact fractions and containment. Test outcomes never change training data,
normalization or weights. Evaluation setup failures are reported explicitly
and training continues.

After an interruption, resume with the same evaluation flag:

```bash
bash scripts/train.sh --config config_grouped_97.yaml \
  --run-name idp3_g2_grouped97_300epochs_v1 \
  --resume outputs/idp3_g2_grouped97_300epochs_v1/last.pt \
  --evaluate-every-epochs 100 --progress
```

Do not start another trainer if this run is already active. The remainder of
this guide describes the original 100-episode collection target and test sizes.

Normal settings: `config_grouped_100.yaml`. This is a new experiment; the old
54-episode config, checkpoint and rollouts remain available.

- 100 accepted demonstrations train the model, equally split between the two
  bin families in each of the ten scenario groups. No test scenes enter Zarr.
- **300 full epochs**, `max_steps: null`. This is the requested duration;
  pinned upstream YAML says 301. Total updates are
  `300 * ceil(training_frames / 64)`, rather than 10,000 updates.
- Official model/optimizer settings: head XYZ 4,096 points, two observations,
  horizon 16, 15 executed actions, 10 DDIM inference steps, 50 diffusion training
  steps, PointNet 128, UNet `[256,512,1024]`, batch 64, AdamW lr 0.0001,
  betas `[0.95,0.999]`, weight decay 0.000001, cosine schedule, 500 warm-up
  updates, EMA power 0.75/max decay 0.9999, FP32, no gradient clipping.
- G2 adaptations: 16 measured joints/grippers and 16 commanded targets, Isaac
  head sensor, local checkpoints/TensorBoard. No action blending.

`grouped_handoff.py` waits for all scenario/family quotas AND the final matching
Zarr export. It then runs training and the four physical tests sequentially.
If the first pass leaves exhausted family quotas, it resumes those quotas with
a per-family cap of 100 while retaining the original **500 total attempts**.
The retry allocation is logged in the manifest. It never lowers the requested
count or changes the training distribution. If that bounded pass still falls
short, it reports failure and does not train on partial data.

| Test | Bin family | Hand span (cm) | Other width (cm) | Height (cm) | XY offset (cm) | Yaw offset |
|---|---|---:|---:|---:|---|---:|
| 0 | Original | 49.005 | 39.6 | 18.15 | +5, -4 | -10° |
| 1 | Original | 69.795 | 39.6 | 25.85 | -5, -4 | +10° |
| 2 | NVIDIA | 49.005 | 39.6 | 25.85 | +5, +4 | -8° |
| 3 | NVIDIA | 69.795 | 39.6 | 18.15 | -5, +4 | +8° |

Training spans are 50.49–68.31 cm and heights 18.7–25.3 cm. Test dimensions
are outside those ranges. Both bin families occur in training; these tests
measure generalization to new sizes, not unseen object families. Poses remain
inside the training limits. Controls are four parts, empty mass 1 kg and nominal
arm/head starts; part placement, clutter and depth noise use reserved seeds
within training ranges. Complete scene definitions are in `test_scenes/`.

During tests, only policy commands drive the robot; physics moves the bin and
parts. There is no expert plan, attachment or replay control. Videos include
head, both wrists, and a combined preview. Wrist RGB is for inspection only.
Tests save lift, hold drift, tilt, hand contact and containment results; a
decoded video is not by itself evidence of task success.

Monitor:

```bash
cd /home/administrator/Maneet/physical_ai/g2_idp3_training
cat grouped_handoff_status.json
tail -f logs/idp3_g2_grouped100_300epochs_v1_train.log
bash scripts/tensorboard.sh
```

Run configuration verification or queue readiness checks without using the GPU:

```bash
../g2_dp3_training/.venv/bin/python check_config.py --config config_grouped_100.yaml
../g2_dp3_training/.venv/bin/python grouped_handoff.py --check-only
```

Training output: `outputs/idp3_g2_grouped100_300epochs_v1/` (`last.pt`,
`status.json`, `configuration.json`, `tensorboard/`). Test output:
`outputs/rollouts/idp3_g2_grouped100_300epochs_v1/`. The final aggregated report is
`outputs/idp3_g2_grouped100_300epochs_v1/physical_test_results.json`.

To restart the handoff after an error, fix the reported issue and run:

```bash
../g2_dp3_training/.venv/bin/python -u grouped_handoff.py
```

A process lock prevents duplicate handoffs. An existing checkpoint resumes the
same configuration. Incomplete rollout folders are preserved for inspection.

If collection has reached its attempt limit and you explicitly want another
bounded pass for missing quotas, use this instead of the plain restart:

```bash
../g2_dp3_training/.venv/bin/python -u grouped_handoff.py \
  --collection-extra-attempts 250 --collection-family-cap 200
```

This increases the existing total budget by 250 once per invocation. It keeps
completed episodes and skips every filled scenario/family quota. Do not launch
another handoff while one is already running.
