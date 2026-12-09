"""Run the G2-side WebSocket controller from the robot's GDK shell."""

import argparse
import hmac
import json
import math
from queue import Empty, Queue
import secrets
from threading import Event, Lock, Thread
import time

import agibot_gdk as gdk
from websockets.exceptions import ConnectionClosed
from websockets.protocol import State
from websockets.sync.server import serve

from live_g2_controller import ARMS, check_chunk, check_robot_status, observe


FIXED = tuple(f"idx{prefix}{i}_{part}_joint{i}"
              for prefix, part, count in ((0, "body", 5), (1, "head", 3)) for i in range(1, count + 1))
DEADLINE_S = 10 / 30  # Per prediction, independent of the burst length.
START_DRIFT = math.radians(0.5)
FIXED_DRIFT = math.radians(1)
TRACK_ERROR = math.radians(0.25)
SPEED_RAD_S = 0.1
REQUEST_LIFETIME_S = 0.8
POST_RETURN_FEEDBACK_S = 0.25
MAX_CONFIRMATION_S = 1.25
MAX_ACTION_STEPS = 10
GRIPPER_SIDES = ("left", "right")
GRIPPER_CLOSED_RAD = 0.0
GRIPPER_OPEN_RAD = -0.785
GRIPPER_DEADBAND_RAD = 0.025
GRIPPER_HANDOFF_S = 0.05
GRIPPER_SETTLE_S = 1.0
GRIPPER_TIMEOUT_S = 2.0


def send(connection, **message):
    connection.send(json.dumps(message, allow_nan=False, separators=(",", ":")))


def receive(connection, timeout=None):
    message = json.loads(connection.recv(timeout=timeout))
    if not isinstance(message, dict):
        raise ValueError("Expected a JSON object.")
    return message


def joint_feedback(robot):
    check_robot_status(robot)
    sample = robot.get_joint_states()
    timestamp = int(sample["timestamp"])
    joints = {joint["name"]: float(joint["position"]) for joint in sample["states"]}
    if timestamp <= 0 or any(not math.isfinite(joints[name]) for name in (*ARMS, *FIXED)):
        raise RuntimeError("Invalid arm, torso, or head feedback.")
    return timestamp, joints


def check_delta(names, current, expected, limit, label):
    name = max(names, key=lambda joint: abs(current[joint] - expected[joint]))
    delta = abs(current[name] - expected[name])
    if delta > limit:
        raise RuntimeError(f"{label}: {name} differs by {math.degrees(delta):.2f}° "
                           f"(limit {math.degrees(limit):g}°).")


def move_one_target(connection, robot, lock, stop, faults, reference, arm_range_rad, snapshot, target, deadline,
                    *, max_step_rad, chunk_deadline=None):
    """Submit one short arm position request and check measured feedback."""
    observed = snapshot["joints_rad"]
    goal = dict(zip(ARMS, target))
    with lock:
        if stop.is_set():
            raise RuntimeError("The controller is shutting down.")
        timestamp, joints = joint_feedback(robot)
        if timestamp < snapshot["joint_timestamp_ns"]:
            raise RuntimeError("Joint feedback predates the observation.")
        check_delta(FIXED, joints, reference, FIXED_DRIFT, "Torso or head moved")
        check_delta(ARMS, joints, observed, START_DRIFT, "Arm moved since observation")
        check_delta(ARMS, joints, reference, arm_range_rad, "Current pose outside enabled range")
        check_delta(ARMS, goal, reference, arm_range_rad, "Target outside enabled range")
        check_delta(ARMS, goal, joints, max_step_rad, "Target too far from measured pose")
        request = gdk.JointControlReq()
        request.joint_names = list(ARMS)
        request.joint_positions = target
        request.joint_velocities = [SPEED_RAD_S] * len(ARMS)
        request.life_time = REQUEST_LIFETIME_S
        # Older sync connections expose the state through their protocol.
        if stop.is_set() or faults or connection.protocol.state is not State.OPEN or time.monotonic() >= deadline:
            raise RuntimeError("Connection, feedback, or action deadline changed before submission.")
        requested_at = time.monotonic()
        result = robot.joint_control_request(request)
        returned_at = time.monotonic()
        if result != 0:
            raise RuntimeError(f"GDK rejected the arm target ({result}).")

    # A blocking SDK call can outlast the requested command lifetime.
    # Only read feedback in the extra time. Never resend the command.
    request_expires_at = requested_at + REQUEST_LIFETIME_S
    confirm_by = min(requested_at + MAX_CONFIRMATION_S,
                     max(request_expires_at, returned_at + POST_RETURN_FEEDBACK_S))
    if chunk_deadline is not None:
        confirm_by = min(confirm_by, chunk_deadline)
    required_reads = 2 if returned_at >= request_expires_at else 1
    request_ms = (returned_at - requested_at) * 1000
    latest = joints
    latest_timestamp = timestamp
    latest_read_at = None
    reads = 0
    fresh_reads = 0
    while time.monotonic() < confirm_by:
        if faults or connection.protocol.state is not State.OPEN:
            raise RuntimeError("Connection or feedback lost during motion.")
        with lock:
            if stop.is_set():
                raise RuntimeError("The controller is shutting down.")
            measured_at, measured = joint_feedback(robot)
            read_at = time.monotonic()
        reads += 1
        check_delta(FIXED, measured, reference, FIXED_DRIFT, "Torso or head moved")
        check_delta(ARMS, measured, reference, arm_range_rad, "Measured pose outside enabled range")
        if measured_at > latest_timestamp:
            latest = measured
            latest_timestamp = measured_at
            latest_read_at = read_at
            fresh_reads += 1
            error = max(abs(measured[name] - goal[name]) for name in ARMS)
            if read_at < confirm_by and fresh_reads >= required_reads and error <= TRACK_ERROR:
                return {"tracking_error_deg": math.degrees(error), "gdk_call_ms": request_ms,
                        "confirmation_ms": (read_at - requested_at) * 1000,
                        "feedback_timestamp_ns": measured_at, "arm_request_expires_at": request_expires_at}
        time.sleep(0.025)

    budget_ms = (confirm_by - requested_at) * 1000
    reason = f"GDK returned success after {request_ms:.0f} ms. Confirmation deadline was {budget_ms:.0f} ms."
    if reads == 0:
        detail = "No post-command feedback read before the deadline."
    elif fresh_reads == 0:
        detail = f"Joint timestamps did not advance across {reads} post-command reads."
    else:
        worst = max(ARMS, key=lambda name: abs(latest[name] - goal[name]))
        error_deg = math.degrees(abs(latest[worst] - goal[worst]))
        detail = (f"{fresh_reads} fresh samples, needed {required_reads}, "
                  f"last at {(latest_read_at - requested_at) * 1000:.0f} ms. "
                  f"Largest joint error was {error_deg:.2f}° on {worst}: start {math.degrees(joints[worst]):+.2f}°, "
                  f"target {math.degrees(goal[worst]):+.2f}°, measured {math.degrees(latest[worst]):+.2f}° "
                  f"(tolerance {math.degrees(TRACK_ERROR):g}°).")
    raise TimeoutError(f"The arm target was not confirmed before the request timeout. {reason} {detail}")


def fresh_snapshot(snapshots, faults, after_ns):
    until = time.monotonic() + 1.5
    while time.monotonic() < until:
        if faults:
            raise RuntimeError(faults[0])
        try:
            captured_ns, snapshot = snapshots.get(timeout=0.1)
        except Empty:
            continue
        if captured_ns >= after_ns and time.monotonic_ns() - captured_ns <= 100_000_000:
            return captured_ns, snapshot
    raise TimeoutError("No fresh synchronized RGB and joint snapshot.")


def check_arm_path(targets, start, reference, arm_range_rad, max_step_rad):
    """Reject the entire path before submitting any target."""
    previous = start
    largest_step = 0.0
    for step, target in enumerate(targets, 1):
        goal = dict(zip(ARMS, target, strict=True))
        if reference is not None:
            check_delta(ARMS, goal, reference, arm_range_rad, f"Target {step} outside enabled range")
            check_delta(ARMS, goal, previous, max_step_rad, f"Target {step} exceeds the per-move limit")
        largest_step = max(largest_step, max(abs(goal[name] - previous[name]) for name in ARMS))
        previous = goal
    return math.degrees(largest_step)


def read_grippers(robot):
    end = robot.get_end_state()
    positions = []
    for side in GRIPPER_SIDES:
        states = end[f"{side}_end_state"]["end_states"]
        if len(states) != 1:
            raise RuntimeError(f"Expected one measured position from the {side} OmniPicker.")
        position = float(states[0]["position"])
        margin = 0.1 * (GRIPPER_CLOSED_RAD - GRIPPER_OPEN_RAD)
        if not GRIPPER_OPEN_RAD - margin <= position <= GRIPPER_CLOSED_RAD + margin:
            raise RuntimeError(f"Invalid measured position from the {side} OmniPicker.")
        positions.append(position)
    return positions


def move_grippers(connection, robot, lock, stop, faults, target, changed, arm_request_expires_at, deadline):
    """Send the pair of tool targets and let the jaws settle before the next arm move."""
    # Confirmed arm tracking can happen before the position request expires.
    # An active arm request can interfere with a standalone tool command.
    handoff_at = arm_request_expires_at + GRIPPER_HANDOFF_S
    wait_s = max(0, handoff_at - time.monotonic())
    if handoff_at >= deadline:
        raise TimeoutError("Arm request did not expire before the tool deadline.")
    if stop.wait(wait_s):
        raise RuntimeError("The controller is shutting down before the gripper request.")
    deadline = min(deadline, time.monotonic() + GRIPPER_TIMEOUT_S)
    with lock:
        check_robot_status(robot)
        before = read_grippers(robot)
        request = gdk.JointStates()
        request.group = "dual_tool"
        request.target_type = "omnipicker"
        joints = [gdk.JointState(), gdk.JointState()]
        for joint, position in zip(joints, target, strict=True):
            joint.position = position
        request.states = joints
        request.nums = len(joints)
        if stop.is_set() or faults or connection.protocol.state is not State.OPEN or time.monotonic() >= deadline:
            raise RuntimeError("Connection, feedback, or deadline changed before the gripper request.")
        result = robot.move_ee_pos(request)
        if result != 0 and result != gdk.GDKRes.kSuccess:
            raise RuntimeError(f"GDK rejected the OmniPicker target ({result}).")

    settle_s = min(GRIPPER_SETTLE_S, max(0, deadline - time.monotonic()))
    if stop.wait(settle_s) or faults or connection.protocol.state is not State.OPEN:
        raise RuntimeError("Connection or feedback lost during the gripper move.")
    with lock:
        check_robot_status(robot)
        measured = read_grippers(robot)
    if time.monotonic() >= deadline:
        raise TimeoutError("OmniPicker feedback exceeded the gripper deadline.")

    for side, start, goal, position, check in zip(GRIPPER_SIDES, before, target, measured, changed, strict=True):
        if not check:
            continue
        # A rim can stop a closing jaw short of the requested position.
        # Report that position without treating it as proof of contact.
        reached = abs(position - goal) <= GRIPPER_DEADBAND_RAD
        moved_toward_close = goal > start and position - start >= 0.01 and position < goal
        if not (reached or moved_toward_close):
            raise RuntimeError(f"{side.capitalize()} OmniPicker did not track its target: "
                               f"{start:.3f} → {position:.3f} rad, target {goal:.3f} rad.")
    return {"target_rad": target, "measured_rad": measured, "handoff_wait_ms": wait_s * 1000}


def run_session(connection, robot, snapshots, stop, faults, lock, reference, args):
    powered = reference is not None
    burst_length = args.predictions_per_burst
    arm_range_rad = math.radians(args.arm_range_deg)
    max_step_rad = math.radians(args.max_step_deg)
    send(connection, type="ready", mode="arms" if powered else "shadow", burst_length=burst_length,
         arm_range_deg=args.arm_range_deg, max_step_deg=args.max_step_deg, action_steps=args.action_steps,
         grippers=args.execute_grippers, gripper_range_rad=[GRIPPER_CLOSED_RAD, GRIPPER_OPEN_RAD])
    sequence = 0
    after_ns = 0
    last_gripper_target = None
    while True:
        request = receive(connection)
        if request.get("type") == "stop":
            send(connection, type="stopped")
            return
        if request.get("type") != "burst":
            raise ValueError("Expected a burst or stop request.")
        after_ns = max(after_ns, time.monotonic_ns())
        for index in range(1, burst_length + 1):
            captured_ns, snapshot = fresh_snapshot(snapshots, faults, after_ns)
            deadline = captured_ns / 1e9 + DEADLINE_S
            sequence += 1
            send(connection, type="observation", observation_id=sequence, index=index,
                 age_at_send_ms=(time.monotonic_ns() - captured_ns) / 1e6, snapshot=snapshot)
            reply = receive(connection, timeout=max(0, deadline - time.monotonic()))
            if reply.get("type") == "stop":
                send(connection, type="stopped")
                return
            arrived = time.monotonic()
            if arrived >= deadline or faults:
                raise TimeoutError("Action arrived late or feedback was interrupted.")
            actions = check_chunk(reply, sequence, args.action_steps)
            targets = [action[:len(ARMS)] for action in actions]
            change_deg = check_arm_path(targets, snapshot["joints_rad"], reference, arm_range_rad, max_step_rad)
            tracking = []
            gripper_commands = []
            if powered:
                time_per_step = MAX_CONFIRMATION_S + DEADLINE_S
                if args.execute_grippers:
                    time_per_step += GRIPPER_TIMEOUT_S + GRIPPER_HANDOFF_S
                    if last_gripper_target is None:
                        last_gripper_target = [snapshot["grippers_raw"][side] for side in GRIPPER_SIDES]
                chunk_deadline = arrived + len(targets) * time_per_step
                expected_start = snapshot
                for step, target in enumerate(targets, 1):
                    current_deadline = min(deadline, chunk_deadline) if step == 1 else chunk_deadline
                    try:
                        feedback = move_one_target(connection, robot, lock, stop, faults, reference,
                                                   arm_range_rad, expected_start, target, current_deadline,
                                                   max_step_rad=max_step_rad, chunk_deadline=chunk_deadline)
                        arm_request_expires_at = feedback.pop("arm_request_expires_at")
                        if args.execute_grippers:
                            # The last two policy values are opening fractions in left/right order.
                            tool_target = [GRIPPER_OPEN_RAD * min(1.0, max(0.0, opening))
                                           for opening in actions[step - 1][-2:]]
                            changed = [abs(goal - last) >= GRIPPER_DEADBAND_RAD for goal, last in
                                       zip(tool_target, last_gripper_target, strict=True)]
                            if any(changed):
                                tool_target = [goal if update else min(GRIPPER_CLOSED_RAD, max(GRIPPER_OPEN_RAD, last))
                                               for goal, last, update in zip(tool_target, last_gripper_target,
                                                                            changed, strict=True)]
                                tool_feedback = move_grippers(connection, robot, lock, stop, faults,
                                                              tool_target, changed, arm_request_expires_at,
                                                              chunk_deadline)
                                gripper_commands.append({"step": step, **tool_feedback})
                                feedback["grippers"] = tool_feedback
                                last_gripper_target = tool_target
                    except (RuntimeError, ValueError, TimeoutError) as error:
                        raise RuntimeError(f"Target {step}/{len(targets)}: {error}") from error
                    tracking.append(feedback)
                    if step == len(targets):
                        break
                    # Check the client is still responsive before sending the next move.
                    send(connection, type="step", observation_id=sequence, step=step, **feedback)
                    remaining = min(DEADLINE_S, chunk_deadline - time.monotonic())
                    try:
                        ack = receive(connection, timeout=max(0, remaining))
                    except TimeoutError:
                        raise TimeoutError(f"No client acknowledgement after target {step}/{len(targets)}.") from None
                    if ack.get("type") == "stop":
                        send(connection, type="stopped")
                        return
                    if (ack.get("type"), ack.get("observation_id"), ack.get("step")) != ("continue", sequence, step):
                        raise ValueError(f"Invalid acknowledgement for target {step}/{len(targets)}.")
                    expected_start = {"joints_rad": dict(zip(ARMS, target, strict=True)),
                                      "joint_timestamp_ns": feedback["feedback_timestamp_ns"]}
            after_ns = time.monotonic_ns()
            send(connection, type="result", observation_id=sequence, moved=powered,
                 age_ms=(arrived - captured_ns / 1e9) * 1000, target_change_deg=change_deg,
                 targets_confirmed=len(tracking), chunk_execution_ms=(after_ns / 1e9 - arrived) * 1000,
                 gripper_commands=gripper_commands,
                 tracking_error_deg=max((step["tracking_error_deg"] for step in tracking), default=None),
                 gdk_call_ms=sum(step["gdk_call_ms"] for step in tracking),
                 confirmation_ms=sum(step["confirmation_ms"] for step in tracking))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765,
                        help="WebSocket port on G2 loopback. Use 0 to pick a free port.")
    parser.add_argument("--arm-range-deg", type=float, default=5,
                        help="Maximum offset per arm joint from the pose at arming, in degrees.")
    parser.add_argument("--max-step-deg", type=float, default=2,
                        help="Maximum change per arm joint from its current measured angle, in degrees.")
    parser.add_argument("--predictions-per-burst", type=int, default=10,
                        help="Number of fresh predictions per Enter press.")
    parser.add_argument("--action-steps", type=int, default=1,
                        help="Number of consecutive targets to execute from each prediction.")
    parser.add_argument("--execute", action="store_true", help="Enable bounded arm moves after local confirmation.")
    parser.add_argument("--execute-grippers", action="store_true", help="Enable both OmniPickers with --execute.")
    args = parser.parse_args()
    if args.execute_grippers and not args.execute:
        parser.error("--execute-grippers requires --execute.")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535.")
    if not math.isfinite(args.arm_range_deg) or args.arm_range_deg <= 0 or args.predictions_per_burst < 1:
        parser.error("Use a positive finite arm range and at least one prediction per burst.")
    if not 1 <= args.action_steps <= MAX_ACTION_STEPS:
        parser.error(f"--action-steps must be between 1 and {MAX_ACTION_STEPS}.")
    max_travel_deg = math.degrees(SPEED_RAD_S * REQUEST_LIFETIME_S)
    if not 0 < args.max_step_deg <= max_travel_deg:
        parser.error(f"--max-step-deg must be positive and within {max_travel_deg:.2f}°, "
                     "the nominal travel at the requested speed and lifetime.")
    if args.execute:
        print(f"Arm range ±{args.arm_range_deg:g}° from the armed pose, "
              f"max {args.max_step_deg:g}° per move, "
              f"{args.action_steps} targets per prediction, "
              f"up to {args.predictions_per_burst} predictions per Enter. "
              f"OmniPicker actuation {'enabled' if args.execute_grippers else 'disabled'}.", flush=True)
        if input("Clear both arm paths and verify the physical E-stop. Type ARM to enable: ") != "ARM":
            return
    if gdk.gdk_init() != gdk.GDKRes.kSuccess:
        raise RuntimeError("GDK initialization failed.")
    camera = None
    stop, faults, snapshots, lock = Event(), [], Queue(maxsize=1), Lock()
    worker = None
    try:
        robot, camera = gdk.Robot(), gdk.Camera()
        worker = Thread(target=observe, args=(robot, camera, snapshots, stop, faults, 100, lock), daemon=True)
        time.sleep(2)
        reference = joint_feedback(robot)[1] if args.execute else None
        token = secrets.token_urlsafe(24)
        session_claim = Lock()

        def handle(connection):
            try:
                auth = receive(connection, timeout=5)
                submitted = auth.get("token")
                if auth.get("type") != "auth" or not isinstance(submitted, str) or not hmac.compare_digest(
                    submitted.encode(), token.encode()
                ):
                    connection.close(code=1008, reason="Invalid session token")
                    return
                if (auth.get("mode") != ("arms" if args.execute else "shadow")
                        or auth.get("grippers", False) is not args.execute_grippers):
                    connection.close(code=1008, reason="G2 and workstation motion modes must match")
                    return
                if not session_claim.acquire(blocking=False):
                    connection.close(code=1008, reason="Restart the G2 script to open a new session")
                    return
                try:
                    run_session(connection, robot, snapshots, stop, faults, lock, reference, args)
                except (AttributeError, ValueError, KeyError, TypeError, RuntimeError, TimeoutError) as error:
                    print(f"Session ended: {error}", flush=True)
                    send(connection, type="latched", reason=str(error))
                finally:
                    # The occupied claim prevents a reconnect from rearming the robot.
                    stop.set()
            except ConnectionClosed:
                pass

        with serve(handle, "127.0.0.1", args.port, origins=[None], compression=None,
                   max_size=16_384, close_timeout=1) as server:
            worker.start()
            bound_port = server.socket.getsockname()[1]
            print(f"WebSocket listening on 127.0.0.1:{bound_port}. Session token: {token}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if worker is not None and worker.ident is not None:
            worker.join(timeout=2)
        if (worker is None or not worker.is_alive()) and lock.acquire(timeout=2):
            try:
                if camera is not None:
                    camera.close_camera()
                gdk.gdk_release()
            finally:
                lock.release()


if __name__ == "__main__":
    main()
