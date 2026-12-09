"""Use one loaded pi0.5 policy for operator-triggered bursts over WebSocket."""

import argparse
from datetime import datetime
from getpass import getpass
import json
import math
from pathlib import Path
import time

import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from pi05_policy import RGB_KEYS, load_policy
from predict_real_g2 import prepare
from record_lift import JOINTS


ROOT = Path(__file__).resolve().parent


def send(connection, **message):
    connection.send(json.dumps(message, allow_nan=False, separators=(",", ":")))


def expect(connection, kind):
    reply = json.loads(connection.recv(timeout=5))
    if reply.get("type") == "latched":
        raise RuntimeError(f"G2 ended the session. {reply['reason']}")
    if reply.get("type") != kind:
        raise RuntimeError(f"Expected {kind}, received {reply.get('type')}.")
    return reply


def run(args):
    config = json.loads((args.checkpoint / "config.json").read_text())
    sizes = {name: tuple(reversed(config["input_features"][key]["shape"][1:]))
             for name, key in RGB_KEYS.items()}
    reset, predict, horizon = load_policy(args.checkpoint.resolve(), args.dataset.resolve(), "cuda")
    if args.action_steps > horizon:
        raise ValueError(f"Checkpoint predicts only {horizon} targets per call.")
    warmup = {"state": np.zeros(len(JOINTS), dtype=np.float32)}
    warmup.update({name: np.zeros((height, width, 3), dtype=np.uint8)
                   for name, (width, height) in sizes.items()})
    predict(warmup, args.action_steps)
    reset(42)
    token = getpass("G2 session token: ").strip()
    args.output.mkdir(parents=True)
    log_path = args.output / "bridge.jsonl"

    with log_path.open("x") as log, connect(
        f"ws://127.0.0.1:{args.port}", proxy=None, compression=None,
        max_size=16 * 1024**2, close_timeout=1,
    ) as connection:
        def append(record):
            print(json.dumps(record, allow_nan=False), file=log, flush=True)

        mode = "arms" if args.execute else "shadow"
        send(connection, type="auth", token=token, mode=mode, grippers=args.execute_grippers)
        ready = expect(connection, "ready")
        burst_length = ready.get("burst_length")
        if ready["mode"] != mode or type(burst_length) is not int or burst_length < 1:
            raise RuntimeError(f"Expected G2 mode {mode} and a positive burst length. G2 reported {ready}.")
        if ready.get("action_steps", 1) != args.action_steps:
            raise RuntimeError(f"Match --action-steps on Ubuntu and G2. G2 reports {ready.get('action_steps', 1)}.")
        if ready.get("grippers", False) is not args.execute_grippers:
            raise RuntimeError("Match --execute-grippers on Ubuntu and G2.")
        if args.execute_grippers and any(list(endpoints) != ready.get("gripper_range_rad") for endpoints in
                                        (args.left_gripper, args.right_gripper)):
            raise RuntimeError(f"Both gripper calibrations must match the G2 range {ready.get('gripper_range_rad')}.")
        append({**ready, "checkpoint": str(args.checkpoint.resolve())})
        print(f"G2 mode {mode}, {args.action_steps} targets per prediction, "
              f"OmniPicker actuation {'enabled' if args.execute_grippers else 'disabled'}. "
              f"Logs in {log_path.parent}", flush=True)

        burst = 0
        while True:
            command = input(f"Enter for {burst_length} fresh predictions, or q to quit: ").strip().lower()
            if command in {"q", "quit"}:
                send(connection, type="stop")
                append(expect(connection, "stopped"))
                return
            if command:
                continue
            burst += 1
            send(connection, type="burst")
            for index in range(1, burst_length + 1):
                packet = expect(connection, "observation")
                observation_id = packet["observation_id"]
                if packet["index"] != index:
                    raise RuntimeError("G2 observation is out of sequence.")
                observation, skew_ms = prepare(packet["snapshot"], sizes,
                                               (args.left_gripper, args.right_gripper), 100)
                started = time.monotonic()
                action = predict(observation, args.action_steps)
                inference_ms = (time.monotonic() - started) * 1000
                if action.shape != (args.action_steps, len(JOINTS)) or not np.isfinite(action).all():
                    raise ValueError("Invalid pi0.5 action.")
                rows = action.tolist()
                send(connection, type="chunk", observation_id=observation_id, actions=rows)
                try:
                    if args.execute:
                        for step in range(1, args.action_steps):
                            feedback = expect(connection, "step")
                            if (feedback["observation_id"], feedback["step"]) != (observation_id, step):
                                raise RuntimeError("G2 waypoint confirmation is out of sequence.")
                            send(connection, type="continue", observation_id=observation_id, step=step)
                            append({**feedback, "burst": burst, "index": index})
                    result = expect(connection, "result")
                except (RuntimeError, WebSocketException, OSError) as error:
                    append({"type": "failed", "burst": burst, "index": index, "observation_id": observation_id,
                            "reason": str(error), "action": rows[0], "actions": rows,
                            "skew_ms": skew_ms, "inference_ms": inference_ms})
                    raise
                if result["observation_id"] != observation_id:
                    raise RuntimeError("G2 response is out of sequence.")
                append({**result, "burst": burst, "index": index, "action": rows[0], "actions": rows, "skew_ms": skew_ms,
                        "inference_ms": inference_ms})
                confirmed = result.get("targets_confirmed", int(result["moved"]))
                status = f"tracked {confirmed}/{args.action_steps} targets" if result["moved"] else "shadow"
                print(f"{index}/{burst_length} | {status} | {inference_ms:.0f} ms inference | "
                      f"{result['age_ms']:.0f} ms on arrival | "
                      f"{result['target_change_deg']:.2f}° max arm target change", flush=True)
                for move in result.get("gripper_commands", []):
                    left, right = move["target_rad"]
                    measured_left, measured_right = move["measured_rad"]
                    print(f"  OmniPickers at target {move['step']} | requested L {left:+.3f}, R {right:+.3f} rad | "
                          f"measured L {measured_left:+.3f}, R {measured_right:+.3f} rad", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Local port forwarded to the G2 by SSH.")
    parser.add_argument("--execute", action="store_true", help="Expect the robot to be locally enabled for arm motion.")
    parser.add_argument("--execute-grippers", action="store_true", help="Expect OmniPicker motion to be enabled on G2.")
    parser.add_argument("--action-steps", type=int, default=1,
                        help="Number of consecutive targets to send per prediction. Match the G2 flag.")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "outputs/train/g2_pi05_lora_v1/checkpoints/last/pretrained_model")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets/g2_pi05_200/lerobot")
    parser.add_argument("--left-gripper", type=float, nargs=2, required=True, metavar=("CLOSED", "OPEN"))
    parser.add_argument("--right-gripper", type=float, nargs=2, required=True, metavar=("CLOSED", "OPEN"))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/websocket_g2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args = parser.parse_args()
    if args.execute_grippers and not args.execute:
        parser.error("--execute-grippers requires --execute.")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    if not 1 <= args.action_steps <= 10:
        parser.error("--action-steps must be between 1 and 10.")
    for endpoints in (args.left_gripper, args.right_gripper):
        if not all(map(math.isfinite, endpoints)) or endpoints[0] == endpoints[1]:
            parser.error("Provide distinct finite closed and open gripper readings.")
    try:
        run(args)
    except (KeyboardInterrupt, EOFError):
        return 130
    except (OSError, RuntimeError, ValueError, WebSocketException) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
