# G2 bin lifting with original 3D Diffusion Policy

This isolated project uses the original [DP3 implementation](https://github.com/YanjieZe/3D-Diffusion-Policy),
pinned to `47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97`. It learns from head-camera
XYZ point clouds and measured joints, and predicts absolute joint/gripper commands.
There are no pretrained DP3 weights in this experiment. ACT weights cannot be reused.

The pilot uses the first **17 completed captures** from the successful simulated
G2 demonstrations used for ACT: **16 training episodes and episode 4 held out**.
It contains 12,768 frames (12,050 train / 718 validation). Capture was stopped at
the user's request rather than preparing all 54 episodes. Scenes 23, 34 and 40
remain outside this training subset and are additional physical evaluation scenes.
NVIDIA KLT data is never included in training.
This compares complete policy setups: ACT receives RGB, while DP3 receives geometry.

## Run

```bash
cd /home/administrator/Maneet/physical_ai/g2_dp3_training
bash scripts/setup.sh
bash scripts/prepare.sh --pilot
bash scripts/prepare.sh
bash scripts/train.sh --smoke-test --run-name dp3_smoke
bash scripts/train.sh --run-name dp3_g2_v1
bash scripts/tensorboard.sh
bash scripts/evaluate.sh --run-name dp3_g2_v1 --episode 4
```

Preparation resumes by skipping completed captures. Episode-count/export changes
can reuse existing captures; use a new output dataset for a different subset.
Use a new capture and dataset directory after changing point-cloud geometry.
Capturing changes only
project-local copies of scenes/runtime; source episodes remain read-only.

For training that survives closing SSH:

```bash
mkdir -p logs
setsid bash scripts/train.sh --run-name dp3_g2_v1 > logs/dp3_g2_v1.log 2>&1 < /dev/null &
tail -f logs/dp3_g2_v1.log
```

Resume a saved training run:

```bash
bash scripts/train.sh --run-name dp3_g2_v1 --resume outputs/dp3_g2_v1/last.pt
```

Do not launch a second worker using the same run name while the first is running.
Configuration must match the checkpoint for resume. Checkpoints include model,
EMA, optimizer and random states. Resumed sampling is reproducible for that resume
point but is not claimed to reproduce the exact uninterrupted minibatch order.

## What the observations mean

1. Isaac Sim restores measured robot, bin and part poses with physics frozen.
2. The existing head camera supplies depth-derived points using the native RTX
   pointcloud annotator and the authored OpenCV lens model.
3. World XYZ points are transformed into the robot base frame, cropped to the
   manipulation workspace, and deterministically sampled to 1,024 points.
4. Points, 16 joint/gripper state values, and the next-command action labels are
   saved in `datasets/g2_lift_17.zarr`.
5. DP3 sees two consecutive observations, predicts a 16-step trajectory, executes
   eight commands, then observes again. DDIM uses ten denoising steps.

No RGB input or privileged bin poses/segmentation labels are supplied to the policy.
World/base calibration is used only to reconstruct the sensor coordinate frame.
Frame histories are consecutive 30 Hz frames, including between policy queries.
Repeated first/last frames pad sequences within an episode; episodes never mix.

Action order: left arm 7, right arm 7, left gripper, right gripper. Arms use absolute
radians; grippers use 0 closed / 1 open. Normalization uses training episodes only.

The crop includes the hands and bin; some nearby tabletop points remain. Before
FPS, a deterministic image-order subset limits candidates to 8,192 for speed.
Then exact FPS selects 1,024 from that subset. Frames with too few points repeat
valid points; empty workspace clouds fail rather than silently becoming zeros.

## Adjust the experiment

Edit `config.yaml`:

| Setting | Purpose |
|---|---|
| `data.num_episodes` | Number of source demonstrations; keep held-out indices valid |
| `data.validation_episodes` | Whole episodes excluded from training and normalization |
| `data.capture`, `data.output` | Choose new locations when preprocessing changes |
| `point_cloud.crop_min`, `crop_max` | Workspace bounds in robot-base metres |
| `point_cloud.num_points` | Number of XYZ points per frame |
| `point_cloud.candidate_limit` | Candidates before FPS; higher costs more CPU time |
| `training.steps`, `batch_size`, `learning_rate` | Training budget and optimizer |
| `policy.horizon`, `action_steps` | Prediction length and commands before replanning |
| `policy.inference_steps` | Denoising iterations; higher costs more inference time |

Keep `observation_steps + action_steps - 1 <= horizon`; horizon must be divisible
by the model's temporal downsampling factor (4). The task remains 30 Hz.
Changing crop/point count requires data preparation again; changing training or
policy settings requires a new run. Keep source joint/action semantics unchanged.
For the full 54-episode experiment later, set `num_episodes: 54`, restore
`validation_episodes: [4, 23, 34, 40]`, choose a new `data.output`, and prepare.
The existing 17 captures will be reused and only missing episodes will be captured.

## Outputs and viewing

- `datasets/capture/pilot.log` and `capture.log`: Isaac Sim capture progress.
- `datasets/capture/episode_000000/`: pilot depth, top/side point-cloud previews,
  calibration, geometry checks and per-frame camera poses in `point_cloud.hdf5`.
- `datasets/capture/pilot_estimates.json`: measured runtime/storage estimates.
- `outputs/<run>/tensorboard`: local TensorBoard events, served on port 6007.
- `outputs/<run>/{best,last,step_XXXXXX}.pt`: full resumable checkpoints; two
  periodic snapshots retained, plus last and best. Original DP3 is large (~255M
  parameters), so each full optimizer checkpoint occupies several GB.
- `outputs/rollouts/<run>_.../`: head/wrist/preview videos, physical task results,
  applied/raw commands, states and point clouds.

For Windows TensorBoard access:

```bash
ssh -L 6007:127.0.0.1:6007 administrator@PIAMBLLM002
```

Open `http://localhost:6007` on Windows. Training and tracking stay local.

Evaluate the four original-bin holdouts using episode 4, 23, 34 and 40. For KLT:

```bash
bash scripts/evaluate.sh --run-name dp3_g2_v1 --episode 23 --scene nvidia-klt
```

This reuses the existing cached NVIDIA asset at native scale and never adds it to
training. Evaluation uses actual contacts, gravity and learned commands. Pose
restoration is limited to initial reset; there is no expert/planner controller.
The 30 Hz rate is simulation time; rendering and preprocessing can make wall time
slower. Per-rollout timing and inference latency are saved in `result.json`.
Success uses lift 19–21.5 cm, level hold below 5 degrees, under 5 mm hold drift,
parts remaining inside, and both hands in contact over 80% of the final hold.
Videos show observed behavior, including failures. Offline loss is not a success rate.
The controller's 30 Hz rate refers to simulation time. Wall-clock capture and
inference costs are recorded in `result.json`; this is not a real-robot timing
qualification.

## Compatibility and validation

`upstream_compatibility.patch` removes only an unused PyTorch3D import. Architecture,
encoder, diffusion objective and scheduler behavior are supplied by upstream DP3.
Modern CUDA/PyTorch/diffusers are pinned in `requirements.lock.txt`; unused upstream
MuJoCo/Gym benchmark dependencies are not installed.

`sim_compat.py` loads Ruckig before Kit with local deep binding. This avoids a C++
regex symbol-interposition crash found in the saved runtime; it does not change
robot dynamics or policy commands. Isaac still uses the existing compatibility
fixes for Warp, coverage/Numba, and the copied Genie `common` namespace.

`gpu_checks.json` records a small synthetic GPU forward/backward and checkpoint
reload check; it is not evidence of task performance. Geometry and sequence tests
plus a real-data training/resume check and physical rollout decoding are the
required checks. Large unrelated benchmark suites are intentionally skipped.

Current task progress is recorded in `pipeline_status.json`.

The experiment runner performs preparation, 10,000 training updates, then the
four original-bin holdouts and one KLT rollout sequentially:

```bash
source scripts/env.sh
.venv/bin/python pipeline.py --run-name dp3_g2_v1
```

Run this once; do not run it alongside an existing pipeline or preparation worker.
The real training run saves and reloads at update 1,000 to verify optimizer/checkpoint
resume without a separate long test. Results go to `experiment_results.json`;
failed rollouts are reported as failures rather than retried until success.

## Full ACT-matched run

The current configuration selects the same 54 source episodes as ACT: 50 train,
4 validation (4, 23, 34, 40). The 17-demo settings are preserved in
`config_17.yaml`. The new run is `dp3_g2_54_v1`, trained from scratch for 10,000
updates, with its own checkpoints and TensorBoard events. Existing depth captures
are reused. `run_full_training.py` prepares the missing captures and starts training;
it does not automatically run extra evaluations. Progress is in
`full_training_status.json` and `logs/dp3_g2_54_v1_{prepare,train}.log`.

## View eight predicted actions in 3D

```bash
source scripts/env.sh
.venv/bin/python visualize_actions.py --rollout outputs/rollouts/dp3_g2_54_v1_original_ep004_20261116_141048
```

Open `trajectory_view/predicted_8_actions.html` in a browser. Drag to rotate,
scroll to zoom, use Play or the time slider. Green paths show measured TCP plus
8 raw predicted TCP positions for each hand (solid left, dashed right). These
are the saved original predictions, reconstructed through the robot USD joint
geometry; they precede command limiting and do not predict bin/contact physics.
Point colors use Euclidean distance from the head camera, in metres, with a
fixed colour scale across the episode. Coordinates are in the robot base frame.
`geometry_checks.json` records the FK comparison with source TCP positions.

## Optional command smoothing experiment

```bash
bash scripts/evaluate.sh --run-name dp3_g2_54_v1 --episode 4 --action-steps 8 --smooth-actions
```

This blends matching future arm targets 50/50 across overlapping predictions and
limits target acceleration to 3 rad/s², with the existing 1.8 rad/s target-speed
bound. Gripper commands are not blended. Smoothing is off unless explicitly enabled.
The first test ended at 7.07 seconds after bin tilt exceeded 45 degrees; it did not
complete the task. A 15 cm rise during this unstable motion is not a level lift.
See the rollout's `smoothing_comparison.json` for command acceleration measurements.

## Head + wrist depth experiment (no smoothing)

`config.yaml` now selects merged XYZ observations: 512 head points, 256 left wrist
points, 256 right wrist points, still 1,024 points total. The same native camera
mounts/lenses and per-frame poses are used. Source episodes, states/actions,
50/4 split, original DP3 architecture, optimizer and 10,000-update budget stay
unchanged. Train and inference use the same three-view processing. This run
starts from scratch and uses the original unsmoothed 8-action controller.

New data: `datasets/g2_lift_54_multiview.zarr`; captures:
`datasets/capture_multiview/`. Original head-only data/checkpoints are preserved;
its configuration is `config_head_only_54.yaml`.

`run_multiview.py` prepares all 54 episodes, trains
`dp3_g2_54_multiview_v1`, then records the original-bin scene-4 rollout. No NVIDIA
bin or smoothing test is started. Progress: `multiview_status.json`. Detailed
stage logs: `logs/dp3_g2_54_multiview_v1_{prepare,train,evaluate}.log`.

Each capture stores all three camera poses per frame and per-view depth geometry
checks at the beginning, middle and end. Camera sampling quotas preserve wrist
information rather than letting the larger head cloud dominate the merged data.
Checkpoint files at the same update share immutable disk data using hard links;
this changes storage only, not training or model weights.
