"""Connect persistent pi0.5 inference to the G2 in shadow mode."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from live_g2_protocol import Messages, send
from pi05_policy import RGB_KEYS, load_policy
from predict_real_g2 import prepare
from record_lift import FPS, JOINTS


ROOT = Path(__file__).resolve().parent


def ssh_command(args):
    # Ship the three small modules to the existing GDK Python session over
    # SSH. This avoids installing files or opening another listener on the G2.
    bootstrap = "import sys, types\n"
    for name in ("live_g2_protocol", "read_g2_observation"):
        source = (ROOT / f"{name}.py").read_text()
        bootstrap += (f"module = types.ModuleType({name!r})\n"
                      f"sys.modules[{name!r}] = module\n"
                      f"exec(compile({source!r}, {name+'.py'!r}, 'exec'), module.__dict__)\n")
    source = (ROOT / "live_g2_controller.py").read_text()
    bootstrap += f"exec(compile({source!r}, 'live_g2_controller.py', 'exec'))\n"
    options = ["--probe"] if args.probe else [
        "--deadline-ms", str(args.deadline_ms), "--action-steps", str(args.action_steps),
        "--max-skew-ms", str(args.max_skew_ms),
    ]
    remote = "cd ~/app && . ./env.sh && exec python3 -u -c " + shlex.join([bootstrap, *options])
    return ["ssh", "-T", "-o", "ConnectTimeout=10", "-p", str(args.port), args.robot, remote]


def run(args):
    command = ssh_command(args)
    if args.probe:
        return subprocess.run(command, check=False).returncode

    checkpoint = args.checkpoint.resolve()
    warmup_ms = None
    if not args.watchdog_test:
        config = json.loads((checkpoint / "config.json").read_text())
        sizes = {key: tuple(reversed(config["input_features"][feature]["shape"][1:]))
                 for key, feature in RGB_KEYS.items()}
        reset, predict, horizon = load_policy(checkpoint, args.dataset.resolve(), args.device)
        if args.action_steps > horizon:
            raise ValueError(f"Checkpoint predicts {horizon} actions per chunk.")
        if args.device == "cuda":
            # Initialize CUDA inference before the G2 starts its first deadline.
            warmup = {"state": np.zeros(len(JOINTS), dtype=np.float32)}
            warmup.update({key: np.zeros((height, width, 3), dtype=np.uint8)
                           for key, (width, height) in sizes.items()})
            started = time.monotonic()
            predict(warmup, args.action_steps)
            warmup_ms = (time.monotonic() - started) * 1000
            print(f"GPU warm-up complete ({warmup_ms:.0f} ms).", flush=True)
        reset(42)

    args.output.mkdir(parents=True)
    print(f"G2 shadow test. Logs in {args.output}", flush=True)
    with (args.output / "bridge.jsonl").open("w") as log, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as robot:
        received = Messages(robot.stdout)

        def append(record):
            print(json.dumps(record, allow_nan=False), file=log, flush=True)

        def check_watchdog(message):
            if message.get("type") == "latched":
                append(message)
                raise RuntimeError(f"G2 watchdog latched. {message['reason']}")

        def expect(kind, timeout):
            message = received.receive(timeout)
            check_watchdog(message)
            if message.get("type") != kind:
                raise RuntimeError(f"Expected {kind}, got {message.get('type')}.")
            return message

        def transmit(message):
            try:
                send(robot.stdin, message)
            except BrokenPipeError as error:
                # The G2 can expire the observation and exit while inference
                # is still running. Read the watchdog message before reporting.
                try:
                    reply = received.receive(1)
                except (EOFError, TimeoutError):
                    raise RuntimeError(f"G2 closed the connection while sending {message['type']}.") from error
                check_watchdog(reply)
                raise RuntimeError(f"G2 closed the connection while sending {message['type']}.") from error

        try:
            ready = expect("ready", 60)
            if ready["mode"] != "shadow" or ready["rate_hz"] != FPS:
                raise RuntimeError("The G2 bridge does not report the expected shadow mode and data rate.")
            append(dict(ready, checkpoint=str(checkpoint) if not args.watchdog_test else None,
                        deadline_ms=args.deadline_ms, action_steps=args.action_steps, warmup_ms=warmup_ms))
            for index in range(1, args.num_predictions + 1):
                requested = time.monotonic()
                transmit({"type": "observe"})
                message = expect("observation", 5)
                observed = time.monotonic()
                observation_id = message["observation_id"]
                if args.watchdog_test:
                    # The deadline is enforced on the robot while this end stays silent.
                    result = received.receive(args.deadline_ms / 1000 + 5)
                    append(result)
                    if (result.get("type") != "latched" or result.get("observation_id") != observation_id
                            or "Action deadline expired" not in result.get("reason", "")):
                        raise RuntimeError(f"Unexpected watchdog test result: {result}")
                    print(f"PASS. {result['reason']}", flush=True)
                    return 0
                observation, sensor_skew = prepare(message["snapshot"], sizes,
                                                  (args.left_gripper, args.right_gripper), args.max_skew_ms)
                start = time.monotonic()
                actions = predict(observation, args.action_steps)
                inference_ms = (time.monotonic() - start) * 1000
                if actions.shape != (args.action_steps, len(JOINTS)) or not np.isfinite(actions).all():
                    raise ValueError("The model returned an invalid action chunk.")
                timing = dict(observation_id=observation_id, inference_ms=inference_ms,
                              sensor_skew_ms=sensor_skew, age_at_send_ms=message["age_at_send_ms"],
                              observation_reply_ms=(observed - requested) * 1000,
                              preprocessing_ms=(start - observed) * 1000)
                action_rows = actions.tolist()
                try:
                    transmit({"type": "chunk", "observation_id": observation_id, "actions": action_rows})
                    record = expect("checked", 5)
                except (RuntimeError, OSError, EOFError):
                    append(dict(timing, type="unacknowledged_prediction"))
                    print(f"Observation {observation_id}: {timing['age_at_send_ms']:.0f} ms old on G2 send, "
                          f"{timing['observation_reply_ms']:.0f} ms observation round trip, "
                          f"{timing['preprocessing_ms']:.0f} ms preprocessing, {inference_ms:.0f} ms inference.",
                          file=sys.stderr, flush=True)
                    raise
                if record["observation_id"] != observation_id:
                    raise ValueError("The G2 acknowledged a different observation.")
                append({**record, **timing, "actions": action_rows})
                print(f"{index}/{args.num_predictions} | {inference_ms:.0f} ms inference | "
                      f"{record['age_ms']:.0f} ms on arrival | {sensor_skew:.1f} ms sensor skew | "
                      f"{record['max_target_deg']:.2f}° max arm target change", flush=True)
            transmit({"type": "stop"})
            append(expect("stopped", 5))
            return 0
        finally:
            try:
                robot.stdin.close()
            except BrokenPipeError:
                pass
            try:
                robot.wait(timeout=4)
            except subprocess.TimeoutExpired:
                robot.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="agi@127.0.0.1")
    parser.add_argument("--port", type=int, default=2222)
    parser.add_argument("--probe", action="store_true", help="Inspect installed GDK motion and stop methods.")
    parser.add_argument("--watchdog-test", action="store_true", help="Withhold one chunk to test the deadline.")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "outputs/train/g2_pi05_lora_v1/checkpoints/last/pretrained_model")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/g2_pi05_200/lerobot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--left-gripper", type=float, nargs=2, metavar=("CLOSED", "OPEN"))
    parser.add_argument("--right-gripper", type=float, nargs=2, metavar=("CLOSED", "OPEN"))
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--num-predictions", type=int, default=10)
    parser.add_argument("--deadline-ms", type=float, help="Defaults to the selected action horizon at 30 Hz.")
    parser.add_argument("--max-skew-ms", type=float, default=100)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/live_g2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    if args.deadline_ms is None:
        args.deadline_ms = args.action_steps / FPS * 1000
    if (args.robot.startswith("-") or not 1 <= args.port <= 65535
            or not 1 <= args.action_steps <= 50 or args.num_predictions < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.deadline_ms, args.max_skew_ms))):
        parser.error("Use a valid SSH destination and port, positive finite timing limits, and valid action counts.")
    if not args.probe and not args.watchdog_test:
        for values in (args.left_gripper, args.right_gripper):
            if values is None or not all(map(math.isfinite, values)) or values[0] == values[1]:
                parser.error("Provide the measured closed and open positions for each gripper.")
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, EOFError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
