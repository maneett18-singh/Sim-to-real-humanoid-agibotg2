"""G2-side telemetry and command watchdog for motion-disabled commissioning."""

import argparse
from collections import deque
from contextlib import nullcontext
import json
import math
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time

import agibot_gdk as gdk

from live_g2_protocol import Messages, send
from read_g2_observation import capture_from_history, read_robot_state


ARMS = tuple(f"idx{prefix}{i}_arm_{side}_joint{i}"
             for prefix, side in ((2, "l"), (6, "r")) for i in range(1, 8))
RATE_HZ = 30
STARTUP_SNAPSHOT_MAX_AGE_MS = 100.0
SNAPSHOT_TIMEOUT_S = 1.5


def keep_latest(queue, snapshot):
    try:
        queue.put_nowait(snapshot)
    except Full:
        try:
            queue.get_nowait()
        except Empty:
            pass
        queue.put_nowait(snapshot)


def check_robot_status(robot):
    status = robot.get_whole_body_status() or {}
    required = ("left_arm_estop", "right_arm_estop", "left_arm_error", "right_arm_error")
    if any(name not in status for name in required):
        raise ValueError("GDK did not report both arms' E-stop and fault states.")
    active = [key for key in (*required, "waist_error", "lift_error", "neck_error") if status.get(key)]
    if active:
        raise ValueError(f"G2 reports {' '.join(active)}.")


def observe(robot, camera, queue, stop, faults, skew_limit_ms, robot_lock=None):
    history = deque(maxlen=90)
    previous = None
    status_check = 0.0
    while not stop.is_set():
        try:
            with robot_lock if robot_lock is not None else nullcontext():
                if time.monotonic() >= status_check:
                    check_robot_status(robot)
                    status_check = time.monotonic() + .10
                sample = read_robot_state(robot)
                sample["_read_ns"] = time.monotonic_ns()
            history.append(sample)
            try:
                snapshot = capture_from_history(camera, history, latest_timeout_ms=35.0, match_timeout_ms=20.0)
            except RuntimeError:
                # With a temporarily missing view, the watchdog will see no new snapshot.
                stop.wait(.02)
                continue
            stamps = (snapshot["joint_timestamp_ns"],
                      *(image["timestamp_ns"] for image in snapshot["cameras"].values()))
            if min(stamps) > 0 and max(stamps) - min(stamps) <= skew_limit_ms * 1e6:
                if previous is None or all(new > old for new, old in zip(stamps, previous)):
                    previous = stamps
                    # Measure age on the G2's clock. Account for a camera that
                    # was captured earlier than the matched joint sample.
                    captured_ns = snapshot.pop("_read_ns") + min(stamps) - stamps[0]
                    keep_latest(queue, (captured_ns, snapshot))
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
            faults.append(str(error))
            return
        stop.wait(.01)


def check_chunk(message, sequence, steps):
    if message.get("type") != "chunk" or message.get("observation_id") != sequence:
        raise ValueError(f"Expected an action chunk for observation {sequence}.")
    actions = message.get("actions")
    if (not isinstance(actions, list) or len(actions) != steps
            or any(not isinstance(row, list) or len(row) != 16
                   or any(type(value) not in (int, float) or not math.isfinite(value) for value in row)
                   for row in actions)):
        raise ValueError(f"Expected {steps} finite actions with 16 values each.")
    return actions


def session(args, snapshots, faults):
    messages = Messages(sys.stdin.buffer)
    output = sys.stdout.buffer
    sequence = 0
    send(output, {"type": "ready", "mode": "shadow", "rate_hz": RATE_HZ})
    try:
        while True:
            idle_timeout = 5.0 if sequence == 0 else args.action_steps / RATE_HZ
            request = messages.receive(idle_timeout)
            if request.get("type") == "stop":
                send(output, {"type": "stopped", "observation_id": sequence})
                return 0
            if request.get("type") != "observe":
                raise ValueError("Expected an observation request.")
            if faults:
                raise RuntimeError(faults[0])
            # The first camera reads can return buffered frames while the GDK
            # streams start up. Wait for fresh input within the acquisition timeout.
            until = time.monotonic() + SNAPSHOT_TIMEOUT_S
            while True:
                try:
                    captured_ns, snapshot = snapshots.get(timeout=max(0, until - time.monotonic()))
                except Empty:
                    if sequence == 0:
                        raise TimeoutError("No fresh synchronized RGB and joint snapshot at startup.") from None
                    raise
                age = (time.monotonic_ns() - captured_ns) / 1e6
                if sequence or age <= STARTUP_SNAPSHOT_MAX_AGE_MS:
                    break
                if time.monotonic() >= until:
                    raise TimeoutError("No fresh synchronized RGB and joint snapshot at startup.")
            sequence += 1
            if age >= args.deadline_ms:
                raise TimeoutError(f"Newest synchronized observation is already {age:.1f} ms old.")
            send(output, {"type": "observation", "observation_id": sequence, "age_at_send_ms": age,
                          "snapshot": snapshot})
            remaining = args.deadline_ms / 1000 - (time.monotonic_ns() - captured_ns) / 1e9
            try:
                message = messages.receive(max(0, remaining))
            except TimeoutError:
                raise TimeoutError(f"Action deadline expired for observation {sequence}.") from None
            received_age_ms = (time.monotonic_ns() - captured_ns) / 1e6
            if message.get("type") == "stop":
                send(output, {"type": "stopped", "observation_id": sequence})
                return 0
            if received_age_ms >= args.deadline_ms:
                raise TimeoutError(f"Action deadline expired for observation {sequence}.")
            if faults:
                raise RuntimeError(faults[0])
            actions = check_chunk(message, sequence, args.action_steps)
            initial = [snapshot["joints_rad"][name] for name in ARMS]
            changes = [max(abs(q - start) for q, start in zip(row[:14], initial)) for row in actions]
            send(output, {"type": "checked", "observation_id": sequence, "age_ms": received_age_ms,
                          "first_target_deg": math.degrees(changes[0]),
                          "max_target_deg": math.degrees(max(changes))})
    except (TimeoutError, EOFError, Empty, ValueError, RuntimeError, KeyError) as error:
        reason = "No fresh synchronized RGB and joint snapshot." if isinstance(error, Empty) else str(error)
        if faults:
            reason = faults[0]
        print(f"G2 shadow watchdog latched. {reason}", file=sys.stderr, flush=True)
        try:
            send(output, {"type": "latched", "observation_id": sequence, "reason": reason})
        except BrokenPipeError:
            pass
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--deadline-ms", type=float, default=1000 * 10 / RATE_HZ)
    parser.add_argument("--max-skew-ms", type=float, default=100)
    parser.add_argument("--probe", action="store_true", help="List installed GDK motion and stop methods.")
    args = parser.parse_args()
    if args.probe:
        methods = {name: getattr(gdk.Robot, name).__doc__ for name in dir(gdk.Robot)
                   if not name.startswith("_") and any(word in name for word in
                       ("servo", "stop", "hold", "cancel", "joint_control", "move_ee"))}
        print(json.dumps(methods, indent=2))
        return 0
    if (not 1 <= args.action_steps <= 50
            or not all(math.isfinite(x) and x > 0 for x in (args.deadline_ms, args.max_skew_ms))):
        parser.error("Use positive finite timing limits and 1–50 action steps.")
    if gdk.gdk_init() != gdk.GDKRes.kSuccess:
        raise RuntimeError("GDK initialization failed.")
    worker = None
    try:
        robot, camera = gdk.Robot(), gdk.Camera()
        try:
            time.sleep(2)
            snapshots, stop, faults = Queue(maxsize=1), Event(), []
            worker = Thread(target=observe, args=(robot, camera, snapshots, stop, faults, args.max_skew_ms),
                            daemon=True)
            worker.start()
            try:
                return session(args, snapshots, faults)
            finally:
                stop.set()
                worker.join(timeout=2)
                if worker.is_alive():
                    # Do not release the GDK while a native sensor read is in flight.
                    print("GDK sensor read failed to return on exit.", file=sys.stderr, flush=True)
                    sys.exit(2)
        finally:
            if worker is None or not worker.is_alive():
                camera.close_camera()
    finally:
        if worker is None or not worker.is_alive():
            gdk.gdk_release()


if __name__ == "__main__":
    sys.exit(main())
