# Fine-tune and evaluate π₀.₅ on the G2 bin lift

The cuMotion collection exports one local LeRobot v3 dataset to `datasets/g2_pi05_200/lerobot`. It contains the head and both wrist RGB videos, 16 measured state values, 16 commanded action values, and the lift instruction at 30 Hz.

## Set up the training environment

```bash
cd /home/administrator/Maneet/physical_ai/g2_pi05
bash setup_pi05.sh
.venv/bin/hf auth login
```

Accept the [PaliGemma tokenizer license](https://huggingface.co/google/paligemma-3b-pt-224) with the same Hugging Face account. The [π₀.₅ base weights](https://huggingface.co/lerobot/pi05_base) are a 14.5 GB download and are cached locally. Both training and validation use the local dataset.

## Fine-tune

Run after `datasets/g2_pi05_200/lerobot/sample_validation.json` appears. Edit `train_pi05.json` to change the step count, batch size, learning rate, checkpoint interval, or LoRA rank. The defaults use 10,000 updates with batch size 1, BF16, gradient checkpointing, and rank-16 LoRA on the action expert.

```bash
# Check that one train step and an adapter checkpoint fit on the GPU.
bash train.sh --run-name pi05_smoke -- --steps=2 --save_freq=2 --log_freq=1

# Full fine-tune.
bash train.sh --run-name g2_pi05_lora_v1

# Resume an interrupted run at its latest saved checkpoint.
bash train.sh --run-name g2_pi05_lora_v1 --resume
```

LeRobot writes checkpoints under `outputs/train/g2_pi05_lora_v1/checkpoints`. The console log is in `outputs/logs/g2_pi05_lora_v1.log`. To view the local training curves, run the following and open port 6006.

```bash
.venv/bin/tensorboard --logdir outputs/tensorboard --port 6006
```

## Validate in live Isaac Sim

```bash
bash evaluate.sh --run-name g2_pi05_lora_v1 --scenario both --num-episodes 3
```

- `in_dist` samples new scenes from the dataset's saved randomization settings. The default seeds start at 10000 and are checked against the training episodes.
- `ood` uses unfamiliar tabletop, leg, fence and bin finishes, a patterned floor and walls, warmer and dimmer lighting, and bin, robot and table placement outside the training ranges. Both suites keep the original G2, calibrated camera mounts, bin geometry, and 20 cm lift task.

Use `--scenario in_dist` or `--scenario ood` to run a single suite. Use `--checkpoint PATH/pretrained_model` to select an earlier checkpoint. The default 20-second rollout predicts a fresh action chunk from live RGB and measured joints every 10 actions. The final second must hold the bin at 19–21.5 cm, stay below 5° of tilt and 5 mm of height drift, and maintain contact with both hands for over 80% of that interval.

Use `--policy-device cpu` to keep model inference off the GPU while training is using it. Isaac Sim still uses the GPU for rendering.

Each run under `outputs/rollouts` saves a `summary.json` and per-seed `preview.mp4`, `head.mp4`, `left_wrist.mp4`, and `right_wrist.mp4`. The per-seed `rollout.npz` holds the measured states, raw and applied policy actions, bin poses, contacts, and timestamps. The scene and its sampled settings are saved beside them.

## Preview π₀.₅ predictions from the real G2

With the existing reverse SSH tunnel up, inspect one live sensor snapshot from Ubuntu:

```bash
.venv/bin/python predict_real_g2.py --inspect
```

The default SSH destination is `agi@127.0.0.1` on port `2222`. The reader uses the robot's `~/app/env.sh` and its installed GDK. Confirm all three color streams and record each gripper's raw closed and open readings from `grippers_raw`. Pass in the measured readings as **closed, open** for each gripper. These are example readings:

```bash
.venv/bin/python predict_real_g2.py \
  --left-gripper 0.000 0.025 --right-gripper 0.000 0.025 \
  --num-predictions 5
```

Each prediction takes a fresh three-camera snapshot and matches its timestamps to measured joints. It prints a `TARGET` dictionary in radians, with 14 predicted arm targets and the eight measured torso/head angles. The predicted gripper opening fractions are printed separately. Under `outputs/real_predictions`, `latest_targets.json` contains the displayed pose and `predictions.jsonl` contains each full chunk, the measured starting angles, and the change in degrees. The default `--action-index 0` previews the first action. This is a read-only preview, and any physical motion is a separate operator action.

Add `--step-through --num-predictions 10` to keep the checkpoint and SSH connection open during manual tests. The first prediction appears after startup. Press Enter for each fresh prediction or type `q` to exit early. With free GPU memory, `--device cuda` runs policy inference on the GPU.

## Test the continuous G2 connection

Keep the reverse SSH tunnel up. On Ubuntu, start a motion-disabled shadow run with your measured gripper endpoints:

```bash
.venv/bin/python run_live_g2.py \
  --left-gripper 0.000 -0.785 --right-gripper 0.000 -0.785 \
  --num-predictions 10
```

The workstation loads π₀.₅ once and warms up the GPU before connecting. The G2 runs read-only GDK telemetry and maintains a rolling buffer of synchronized RGB and joint snapshots. It receives the first 10 predicted actions and checks their shape, sequence, and turnaround against the 333 ms budget for 10 commands at 30 Hz. Timing starts at the robot's read of the matched joint sample, adjusted for a camera frame with an earlier timestamp. See `outputs/live_g2/<run>/bridge.jsonl` for snapshot age at send time, observation request round trip, preprocessing time, inference time, and the checked actions. The terminal's **on arrival** time measures the full turnaround from the sample to the G2 receiving the prediction.

At startup the bridge waits up to 1.5 seconds for a synchronized snapshot that is at most 100 ms old. If the action deadline expires, add `--deadline-ms 1000` for a read-only timing run. Compare **on arrival** against the default 333 ms budget across several chunks. If the G2 closes the session during inference, the log keeps the watchdog reason and the timings measured by the workstation.

To test the software watchdog, deliberately leave one observation unanswered:

```bash
.venv/bin/python run_live_g2.py --watchdog-test
```

The G2 should report `Action deadline expired` and close the shadow session. Disconnects, stale or mismatched chunks, and GDK arm faults also end the session. Start a new session to retry. These tests exercise the bridge's transport and watchdog logic with motion disabled.

Inspect the installed GDK API before commissioning powered motion:

```bash
.venv/bin/python run_live_g2.py --probe
```

Powered testing needs a GDK stop or hold operation verified on this firmware, hardware-rated operator enable and emergency stop, and configured motion and workspace limits. AgiBot documents that the physical E-stop cuts actuator power. [G2 user manual](https://www.agibot.com/DOCS/OS/g2-user-manual)

## WebSocket arm test

The workstation keeps π₀.₅ loaded and the WebSocket connected while it waits for Enter. By default, each Enter requests up to ten fresh observations and sends the first predicted arm target from each. In arm mode the G2 checks measured tracking before collecting the next observation. The first test uses both arms in a cleared workspace without a bin. The 16-value action ends with the predicted opening fractions of the left and right OmniPickers.

On Ubuntu, with the Windows reverse SSH tunnel still open, copy the robot files and open a GDK shell with loopback WebSocket forwarding:

```bash
cd /home/administrator/Maneet/physical_ai/g2_pi05
scp -P 2222 g2_websocket_robot.py live_g2_controller.py live_g2_protocol.py \
  read_g2_observation.py agi@127.0.0.1:workspace/my_scripts/
ssh -t -p 2222 -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8765:127.0.0.1:8765 agi@127.0.0.1
```

In that **G2 shell**, install `websockets` into a directory beside the scripts once, then start the server:

```bash
cd ~/app
source ./env.sh
python3 -m pip install --target "$HOME/workspace/my_scripts/pi05_deps" 'websockets==16.0'
export PYTHONPATH="$HOME/workspace/my_scripts/pi05_deps:${PYTHONPATH:-}"
python3 ~/workspace/my_scripts/g2_websocket_robot.py
```

In a second **Ubuntu terminal**, start the client. Enter the session token printed in the G2 shell, then press Enter to run a burst:

```bash
cd /home/administrator/Maneet/physical_ai/g2_pi05
.venv/bin/python run_websocket_g2.py \
  --left-gripper 0.000 -0.785 --right-gripper 0.000 -0.785
```

Both commands above start in shadow mode. For an arm test after successful shadow timing, quit the client, restart the G2 script with `--execute`, and type `ARM` in the G2 shell. Restart the Ubuntu client with `--execute` and use the new token. The check rejects arm targets more than 2° from current feedback or 5° from the pose recorded when the G2 script was armed. It sends named arm requests at 0.1 rad/s with a requested GDK lifetime of 0.8 seconds. The 333 ms action deadline applies before submission. A timeout, fault, or target rejection ends the session and requires a robot-side restart.

Set `--arm-range-deg` on the G2 to change the offset allowed in either direction from the arming pose. Set `--max-step-deg 2.25` to allow a target up to 2.25° from current feedback in one move. Its default is 2° and its upper bound comes from the requested speed and command lifetime. Choose limits that have been checked for clearance. Set `--predictions-per-burst 20` on the G2 to run up to 20 observation–prediction cycles per Enter. Ubuntu reads the count automatically. Restarting starts a new session and records the current pose as the new reference for the arm range.

The GDK call can return after the requested 0.8-second lifetime. The controller allows up to 250 ms of additional feedback polling after the call returns, with a confirmation deadline no later than 1.25 seconds from submission. A call that takes at least 0.8 seconds needs two fresh post-return readings before continuing. The controller sends one request per target and logs `gdk_call_ms` and `confirmation_ms` for the confirmed sequence.

To run ten targets from one plan, set `--action-steps 10` on both scripts and `--predictions-per-burst 1` on the G2 for one plan per Enter. Copy the updated `g2_websocket_robot.py` to the G2 before restarting the server. In powered mode the G2 checks every target against the range and step limits before the first move. After each confirmed move, Ubuntu acknowledges receipt so the G2 can continue the same plan. A fresh observation follows the last target. Each move still uses the blocking GDK position API, so the sequence runs at the measured tracking pace. The log records all predicted arm and gripper values, the confirmed arm targets, and the total sequence time.

Add `--execute-grippers` alongside `--execute` on both scripts to enable the OmniPickers. Use `--left-gripper 0.000 -0.785 --right-gripper 0.000 -0.785` on Ubuntu. The G2 clamps each predicted opening to [0, 1] and maps it to the calibrated travel from closed at `0.0 rad` to open at `-0.785 rad`. The G2 confirms the arm target and waits until its command lifetime has passed, plus 50 ms, before sending both jaw positions together. It waits one second before reading the jaws. Changes below `0.025 rad` per jaw accumulate relative to the last command, so nearly identical predictions do not send repeated requests. The log records requested and measured jaw positions and how long the bridge waited to switch from arm to gripper control. A jaw can stop short while closing on an object. Jaw position feedback alone cannot establish that the object is held.

If the G2 port is already in use, start the robot script with `--port 0` and note the port it prints. Open a separate SSH tunnel from Ubuntu with `-L 127.0.0.1:18765:127.0.0.1:G2_PORT`, replacing `G2_PORT` with that number. Keep both terminals open and run the Ubuntu client with `--port 18765`.

Verify the G2 physical E-stop and keep one operator at it before enabling arm motion. Software checks bound the requested joint moves. The G2's collision protection and the operator's workspace clearance are still needed. Ctrl+C ends the client and stops further submissions. It may leave an accepted request in progress, so use the robot's physical E-stop for an immediate stop. Logs are saved in `outputs/websocket_g2/<run>/bridge.jsonl`. [G2 user manual](https://www.agibot.com/DOCS/OS/g2-user-manual)
