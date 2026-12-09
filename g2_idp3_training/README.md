# G2 iDP3: official settings, head depth, 50 training / 4 test episodes

## Current comparison run: 10,000 optimizer updates

`training.max_steps: 10000` in `config.yaml` now overrides the 301-epoch duration.
The cosine schedule reaches its end at update 10,000, after 500 warm-up updates.
All other model/optimizer settings stay the same, including batch 64 and 4,096
head points. `last.pt` is updated every 1,000 steps and at completion. Set
`max_steps: null` to restore the full 301-epoch duration.

The already-running pipeline will read this limit when capture finishes, train
for 10,000 updates, and run the four held-out rollout tests. Do not launch a
second training job alongside it. For a future standalone run after preparation:

```bash
bash scripts/train.sh --run-name idp3_g2_head54_10k --max-steps 10000
```

If Zarr reports `PathNotFoundError: nothing found at path ''`, capture/export has
not finished. The actual expected dataset is `datasets/g2_head4096_54.zarr`.
The training launcher now checks readiness before creating an output folder.
Monitor the existing pipeline instead of starting another training process.

Matching update count does not match training sample exposure: batch 64 presents
about four times as many training windows per update as DP3's batch 16. Inputs,
preprocessing and execution horizons also differ. Keep those differences in the
comparison report; this run matches the requested optimizer-update budget.

Official source: https://github.com/YanjieZe/Improved-3D-Diffusion-Policy
Pinned commit: `f5b27faabbb8952672dd3d6a21d0ba762d5dfabb`.
The upstream checkout is unchanged. `github_idp3.yaml` is an unchanged copy of
its `idp3.yaml`. `check_config.py` compares our effective model/training settings
against that source. Normal adjustments and G2 data paths are in `config.yaml`.

## What matches GitHub

| Setting | Value |
|---|---|
| Head point cloud | 4,096 XYZ points, no RGB |
| Encoder | Official multistage PointNet, 128 output features, 64 state features |
| Diffusion UNet widths | 256 / 512 / 1,024 |
| Observations / prediction / execution | 2 frames / 16 actions / 15 actions |
| Diffusion training / inference steps | 50 / 10 DDIM steps |
| Prediction target | Clean action (`sample`) |
| Batch / workers | 64 / 8, shuffled epochs without replacement |
| Training duration | 301 epochs, computed update count from our dataset |
| Optimizer | AdamW, LR 0.0001, betas 0.95/0.999, epsilon 1e-8, weight decay 1e-6 |
| Learning-rate schedule | Cosine, 500 warm-up updates |
| EMA | Official updater, power 0.75, maximum decay 0.9999 |
| Precision | FP32, no AMP and no gradient clipping |
| Normalization | Actions only; raw XYZ and measured state use identity transforms |
| Seed | 0, matching the official launch script; YAML alone defaults to 42 |

Head preprocessing matches the official RealSense wrapper: optical camera axes
(X right, Y down, Z forward), near/far 0.1–1.0 m, 5 mm grid sampling, random
sampling with replacement and zero padding if needed, then shuffle. These are
camera-relative points, without the earlier DP3 robot-base workspace crop or
farthest-point sampling. Isaac's native pointcloud annotator accounts for the
authored camera lens distortion before converting world coordinates into camera
coordinates. Images need not be input to the model; RGB is recorded for watching
physical rollout results.

The G2 adaptations are 16 measured joint/gripper states and 16 target commands,
our fixed 50/4 split, native Isaac cameras instead of RealSense, local
TensorBoard/save/resume, and the tested CUDA 12.8/PyTorch 2.9 environment for the
5090. We reuse `../g2_dp3_training/.venv` without modifying installed packages.
This is the official iDP3 network on G2 data, not a reproduction of the paper's
robot, camera hardware, dataset or benchmark result.

## Data and pipeline

All 54 demonstrations are selected from the same ACT source manifest. Original
episode indices **4, 23, 34, 40** are excluded from training and action statistics.
They are only used in the final four physical rollout tests. As in the original
trainer, the epoch 0/100/200/300 action-MSE diagnostic uses training sequences;
it is not a test-set success measure. There is no test-based checkpoint selection.

The old 1,024-point recordings cannot supply 4,096 real observed points. We
recapture saved robot/bin/part poses with physics paused, preserving timestamps
and the existing next-command action labels. No new planning is performed.
Only compact points are retained; a few pilot depth images are kept for checking.

`datasets/capture_head4096/` contains replay capture, calibration and logs.
`datasets/g2_head4096_54.zarr` contains the training dataset, including all 54
episode boundaries. `dataset.py` enforces the 50/4 split and episode-safe windows.
The old DP3 head/wrist datasets and all ACT/GR00T files remain unchanged.

```bash
cd /home/administrator/Maneet/physical_ai/g2_idp3_training
bash scripts/run_all.sh
```

The pipeline runs **prepare → validate alignment/split → train → four physical
rollouts → complete video decoding checks**. It resumes completed captures.
Do not start a second copy while the current pipeline is running. A detached
pipeline was started with output in `logs/pipeline.log`.

Check status without relying on the system's inotify watch quota:

```bash
watch -n 5 cat pipeline_status.json
tail -n 12 datasets/capture_head4096/capture.log
tail -n 12 logs/train.log
```

Individual steps:

```bash
bash scripts/prepare.sh --pilot
bash scripts/prepare.sh
bash scripts/train.sh --run-name idp3_g2_head54_v1
bash scripts/train.sh --run-name idp3_g2_head54_v1 --resume outputs/idp3_g2_head54_v1/last.pt
bash scripts/evaluate.sh --run-name idp3_g2_head54_v1 --episode 4
bash scripts/tensorboard.sh
```

TensorBoard is at **http://127.0.0.1:6009**. Forward this port when connecting
from Windows: `ssh -L 6009:127.0.0.1:6009 administrator@PIAMBLLM002`.

Outputs:

- Weights, optimizer/scheduler and RNG state: `outputs/idp3_g2_head54_v1/last.pt`.
  Last checkpoint is replaced atomically at official checkpoint epochs and at the end.
- Training logs: `outputs/idp3_g2_head54_v1/tensorboard/` and `logs/train.log`.
- Four tests: `outputs/rollouts/idp3_g2_head54_v1/episode_004`, `episode_023`,
  `episode_034`, `episode_040`. Each includes `preview.mp4`, head and wrist videos,
  measured states, raw/applied actions, lift/contact/tilt/containment metrics and
  `video_checks.json`. Failed/partial outputs are preserved on retry.

During tests, physics controls objects. Only initial reset uses saved poses;
no planning, expert actions, parenting or trajectory replay controls the policy.
Existing G2 joint limits and 0.06 rad/frame command bounds remain in force.
No prediction blending or acceleration smoothing is enabled.

## Necessary checks and initial estimates

- Config comparison against GitHub passed; see `config_checks.json`.
- Pilot replay passed pose and camera/depth projection checks at approach,
  middle and final frames. Median projection errors were 0.011–0.031 mm.
- Five real-data GPU updates passed at batch 64, 4,096 points, FP32, with finite
  gradients and a `(1,15,16)` inference result. Peak allocated memory: **8.85 GiB**.
  These temporary pilot weights were discarded; full training starts from scratch.
- Initial measured estimate: about 38 minutes of frame capture, plus scene loading;
  approximately 4 GB for point captures plus Zarr, and about 5.3 hours for training
  before data-loading, diagnostics and checkpoint overhead. Live throughput is more
  reliable than this five-update estimate. A 10 GB free-space reserve is enforced.

GPU and geometry checks do not establish policy success. The four rollout results
will be reported in `pipeline_status.json` when the running pipeline completes.

## Extra unseen NVIDIA KLT test

An additional rollout is queued after the four original-bin tests. It uses the
same trained checkpoint and scene-23 robot/table/camera initialization, replacing
the bin with NVIDIA's native-size `small_KLT.usd` and settling parts inside it.
The cached NVIDIA asset and dependency hashes are verified before use. No retraining,
policy changes or action smoothing are applied. This changes size, shape, material,
colliders, mass and part arrangement; it is a combined unseen-bin test.

```bash
cat nvidia_rollout_status.json
# To repeat later as a separate new timestamped rollout:
bash scripts/evaluate.sh --run-name idp3_g2_head54_v1 --episode 23 --scene nvidia-klt
```

The queued test writes videos and metrics to
`outputs/rollouts/idp3_g2_head54_v1/nvidia_klt_ep023/` and progress to
`logs/rollout_nvidia_klt.log`. `nvidia_rollout_status.json` records completion and
the actual output path. This bin is excluded from training and normalization.

To test NVIDIA geometry at the training bin's overall size instead:

```bash
bash scripts/evaluate.sh --run-name idp3_g2_head54_v1 --episode 23 --scene nvidia-klt-matched
```

This scales NVIDIA's visual geometry and colliders to 59.4 x 39.6 x 22 cm
(long/short/height). The NVIDIA asset uses Y as its long axis, so its local XYZ
dimensions are 39.6 x 59.4 x 22 cm. Local scale is approximately 2.002 / 2.002 /
1.503; this deliberately changes proportions to match all three dimensions.
Its floor is placed on the same table, with the source scene's small yaw offset
preserved. CAD parts keep their original dimensions and are repositioned/settled
inside the resized cavity. NVIDIA geometry, materials and 0.56 kg mass remain;
mass does not increase with scale. The original training bin mass was 1 kg.
Thus this reduces size mismatch but still tests different geometry and physics.

The first matched-size test is saved separately at
`outputs/rollouts/idp3_g2_head54_v1/nvidia_klt_matched_ep023/`. The native-size
test and the original NVIDIA USD remain unchanged. See `novel_scene.json` for
applied scale, visual/collision dimensions, pose, mass and asset hashes.

For a bin 20% wider **between the two hands**, with the other dimensions fixed:

```bash
bash scripts/evaluate.sh --run-name idp3_g2_head54_v1 --episode 23 \
  --scene nvidia-klt-matched --bin-width-scale 1.2
```

The resulting dimensions are 71.28 x 39.6 x 22 cm (hand span / other horizontal
dimension / height). `--bin-width-scale` affects NVIDIA's local Y axis. Parts
retain the matched-size layout and their original dimensions; bin mass stays
0.56 kg. The same checkpoint, robot start and command limits are used. The first
wide-bin test is in `outputs/rollouts/idp3_g2_head54_v1/nvidia_klt_wider120_ep023/`.
