"""Predict and save pi0.5 joint targets from live, read-only G2 telemetry."""

import argparse
import base64
from datetime import datetime
import io
import json
import math
from pathlib import Path
import select
import shlex
import subprocess
import time

import numpy as np
from PIL import Image

from pi05_policy import RGB_KEYS, load_policy
from record_lift import ARMS, FPS, JOINTS, TASK


ROOT = Path(__file__).resolve().parent
FIXED_JOINTS = (
    *(f"idx0{i}_body_joint{i}" for i in range(1, 6)),
    *(f"idx1{i}_head_joint{i}" for i in range(1, 4)),
)
PREFIX = b"G2_PI05_OBSERVATION "


def ask_for_observation(ssh):
    ssh.stdin.write(b"CAPTURE\n")
    ssh.stdin.flush()
    # GDK and its shell can emit startup messages on stdout. Only accept the
    # capture script's framed response. SSH errors remain visible on stderr.
    deadline = time.monotonic() + 30
    pending = bytearray()
    while True:
        timeout = deadline - time.monotonic()
        if timeout <= 0 or not select.select([ssh.stdout], [], [], timeout)[0]:
            break
        chunk = ssh.stdout.read(65536)
        if not chunk:
            raise RuntimeError("The SSH session ended before returning G2 telemetry.")
        pending.extend(chunk)
        while (end := pending.find(b"\n")) != -1:
            line = pending[:end]
            del pending[:end + 1]
            if line.startswith(PREFIX):
                response = json.loads(line[len(PREFIX):])
                if "error" in response:
                    raise RuntimeError(f"G2 capture failed: {response['error']}")
                return response
        if len(pending) > 16 * 1024**2:
            raise RuntimeError("The G2 observation exceeded the transport size limit.")
    raise TimeoutError("Timed out waiting for the G2 camera and joint snapshot.")


def camera_offsets_ms(snapshot):
    timestamp = int(snapshot["joint_timestamp_ns"])
    return {key: (int(snapshot["cameras"][key]["timestamp_ns"]) - timestamp) / 1e6 for key in RGB_KEYS}


def prepare(snapshot, camera_sizes, gripper_ranges, max_skew_ms):
    offsets = camera_offsets_ms(snapshot)
    skew_ms = max(0, *offsets.values()) - min(0, *offsets.values())
    timestamps = [int(snapshot["joint_timestamp_ns"]),
                  *(int(snapshot["cameras"][key]["timestamp_ns"]) for key in RGB_KEYS)]
    if min(timestamps) <= 0 or skew_ms > max_skew_ms:
        detail = ", ".join(f"{key} {offset:+.1f} ms" for key, offset in offsets.items())
        raise ValueError(f"Camera and joint timestamps differ by {skew_ms:.1f} ms (limit {max_skew_ms:g} ms). "
                         f"Offsets relative to joints: {detail}.")

    joints = snapshot["joints_rad"]
    missing = [name for name in (*FIXED_JOINTS, *ARMS) if name not in joints or not math.isfinite(joints[name])]
    if missing:
        raise ValueError(f"Missing measured position for {', '.join(missing)}.")
    raw_grippers = snapshot["grippers_raw"]
    openings = []
    for side, (closed, opened) in zip(("left", "right"), gripper_ranges, strict=True):
        opening = (raw_grippers[side] - closed) / (opened - closed)
        if not math.isfinite(opening) or not -.1 <= opening <= 1.1:
            raise ValueError(f"{side.capitalize()} gripper feedback is outside its calibrated range.")
        openings.append(float(np.clip(opening, 0, 1)))

    observation = {"state": np.asarray([*(joints[name] for name in ARMS), *openings], dtype=np.float32)}
    for key, size in camera_sizes.items():
        frame = snapshot["cameras"][key]
        raw = base64.b64decode(frame["data"], validate=True)
        if frame["encoding"] == "compressed":
            with Image.open(io.BytesIO(raw)) as compressed:
                image = compressed.convert("RGB")
        else:
            raw_mode = frame["encoding"]
            if raw_mode not in ("RGB", "BGR"):
                raise ValueError(f"Unsupported raw color format from {key}: {raw_mode}.")
            image = Image.frombytes("RGB", (frame["width"], frame["height"]), raw, "raw", raw_mode)
        if image.size != (frame["width"], frame["height"]):
            raise ValueError(f"{key} dimensions differ from its GDK header.")
        if image.width * size[1] != image.height * size[0]:
            raise ValueError(f"{key} returned {image.size}. Expected the aspect ratio of {size}.")
        observation[key] = np.asarray(image.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8).copy()
    return observation, skew_ms


def report(snapshot, action, skew_ms, elapsed, args, index):
    joints = snapshot["joints_rad"]
    chosen = action[args.action_index]
    target = {name: joints[name] for name in FIXED_JOINTS}
    target.update(zip(ARMS, chosen[:len(ARMS)].tolist(), strict=True))
    delta = {name: math.degrees(target[name] - joints[name]) for name in ARMS}
    row = dict(index=index, checkpoint=str(args.checkpoint), task=TASK,
               joint_timestamp_ns=snapshot["joint_timestamp_ns"],
               camera_timestamp_ns={key: frame["timestamp_ns"] for key, frame in snapshot["cameras"].items()},
               sensor_skew_ms=skew_ms, inference_seconds=elapsed, action_index=args.action_index,
               action_offset_s=args.action_index / FPS, measured_joints_rad=joints,
               measured_grippers_raw=snapshot["grippers_raw"],
               gripper_calibration={"left": args.left_gripper, "right": args.right_gripper},
               target_rad=target, arm_delta_deg=delta, action_names=JOINTS,
               gripper_open_fraction={"left": float(chosen[-2]), "right": float(chosen[-1])},
               predicted_actions=action.tolist())
    record = json.dumps(row, allow_nan=False)
    if index == 1:
        args.output.mkdir(parents=True, exist_ok=True)
    # Claim the log exclusively on the first write, including concurrent runs.
    with (args.output / "predictions.jsonl").open("x" if index == 1 else "a") as log:
        print(record, file=log)
    pending = args.output / ".latest_targets.json"
    pending.write_text(json.dumps(target, indent=2, allow_nan=False) + "\n")
    pending.replace(args.output / "latest_targets.json")
    print(f"Prediction {index} | step {args.action_index} | {elapsed:.2f} s inference | "
          f"{skew_ms:.1f} ms sensor skew | largest arm change {max(map(abs, delta.values())):.1f}°")
    print("TARGET = " + json.dumps({name: round(value, 6) for name, value in target.items()}, indent=2))
    print(f"Predicted gripper opening (0 closed, 1 open): L {chosen[-2]:+.3f}, R {chosen[-1]:+.3f}", flush=True)


def run(args):
    if not args.inspect:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            raise FileExistsError(f"Output already contains files: {args.output}. Use a new --output folder.")
        args.checkpoint = args.checkpoint.resolve()
        config = json.loads((args.checkpoint / "config.json").read_text())
        camera_sizes = {key: tuple(reversed(config["input_features"][feature]["shape"][1:]))
                        for key, feature in RGB_KEYS.items()}
        reset, predict, horizon = load_policy(args.checkpoint, args.dataset.resolve(), args.device)
        if not 0 <= args.action_index < horizon:
            raise ValueError(f"Choose an action index between 0 and {horizon - 1}.")
        reset(42)
        print(f"Predictions will be saved in {args.output} after a successful capture.", flush=True)

    source = (ROOT / "read_g2_observation.py").read_text()
    command = ["ssh", "-T", "-o", "ConnectTimeout=10", "-p", str(args.port), args.robot,
               f"cd ~/app && . ./env.sh && exec python3 -u -c {shlex.quote(source)}"]
    # A new sample is requested only when the policy is ready. This keeps
    # camera frames from queuing while CPU inference is running.
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as ssh:
        try:
            previous = None
            for index in range(1, args.num_predictions + 1):
                if args.step_through and index > 1:
                    try:
                        choice = input("Press Enter for a fresh prediction after the robot settles, or q to quit: ")
                    except EOFError:
                        break
                    if choice.strip().lower() in ("q", "quit"):
                        break
                snapshot = ask_for_observation(ssh)
                metadata = {key: {k: v for k, v in frame.items() if k != "data"}
                            for key, frame in snapshot["cameras"].items()}
                if args.inspect:
                    print(json.dumps({**snapshot, "cameras": metadata,
                                      "camera_offsets_from_joints_ms": camera_offsets_ms(snapshot)}, indent=2))
                    return
                observation, skew_ms = prepare(snapshot, camera_sizes, (args.left_gripper, args.right_gripper),
                                               args.max_skew_ms)
                timestamps = [snapshot["joint_timestamp_ns"], *(v["timestamp_ns"] for v in metadata.values())]
                if previous is not None and any(new <= old for new, old in zip(timestamps, previous, strict=True)):
                    raise ValueError("One or more GDK streams repeated an old timestamp.")
                previous = timestamps
                start = time.monotonic()
                action = predict(observation, horizon)
                if action.shape != (horizon, len(JOINTS)) or not np.isfinite(action).all():
                    raise ValueError("The model returned an invalid action chunk.")
                report(snapshot, action, skew_ms, time.monotonic() - start, args, index)
        finally:
            ssh.stdin.close()
            try:
                ssh.wait(timeout=3)
            except subprocess.TimeoutExpired:
                ssh.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="agi@127.0.0.1", help="SSH destination, using the existing tunnel by default.")
    parser.add_argument("--port", type=int, default=2222)
    parser.add_argument("--inspect", action="store_true", help="Print one GDK snapshot without loading the policy.")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "outputs/train/g2_pi05_lora_v1/checkpoints/last/pretrained_model")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/g2_pi05_200/lerobot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--left-gripper", type=float, nargs=2, metavar=("CLOSED", "OPEN"))
    parser.add_argument("--right-gripper", type=float, nargs=2, metavar=("CLOSED", "OPEN"))
    parser.add_argument("--num-predictions", type=int, default=1)
    parser.add_argument("--step-through", action="store_true",
                        help="Wait for Enter between predictions while keeping the checkpoint and SSH open.")
    parser.add_argument("--action-index", type=int, default=0, help="Zero-based position in the predicted action chunk.")
    parser.add_argument("--max-skew-ms", type=float, default=100, help="Maximum spread between image and joint timestamps.")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/real_predictions" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    if args.robot.startswith("-") or not 1 <= args.port <= 65535:
        parser.error("Provide an SSH destination and a valid port.")
    if args.num_predictions < 1 or not math.isfinite(args.max_skew_ms) or args.max_skew_ms <= 0:
        parser.error("Use a positive prediction count and timestamp limit.")
    if not args.inspect:
        for values in (args.left_gripper, args.right_gripper):
            if values is None or not all(map(math.isfinite, values)) or values[0] == values[1]:
                parser.error("Provide measured closed and open readings for both grippers, or run --inspect.")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
