"""Read G2 RGB and joint telemetry on demand from the robot's GDK shell."""

import base64
import json
import math
import sys
import time

import agibot_gdk as gdk


CAMERAS = ("kHeadColor", "kHandLeftColor", "kHandRightColor")
PREFIX = "G2_PI05_OBSERVATION "


def encode_camera(image, name):
    data = bytes(image.data)
    if data.startswith(b"\xff\xd8") or data.startswith(b"\x89PNG\r\n\x1a\n"):
        encoding = "compressed"
    else:
        encoding = str(getattr(image, "color_format", "")).split(".")[-1]
        if encoding not in ("RGB", "BGR") or len(data) != image.width * image.height * 3:
            raise RuntimeError(f"Unsupported RGB encoding from {name}: {encoding}.")
    return {
        "width": int(image.width), "height": int(image.height),
        "timestamp_ns": int(image.timestamp_ns), "encoding": encoding,
        "data": base64.b64encode(data).decode("ascii"),
    }


def read_robot_state(robot):
    measured = robot.get_joint_states()
    joints = {joint["name"]: float(joint["position"]) for joint in measured["states"]}
    end = robot.get_end_state()
    grippers = {}
    for side in ("left", "right"):
        values = end[f"{side}_end_state"]["end_states"]
        if len(values) != 1:
            raise RuntimeError(f"Expected one measured position from the {side} gripper.")
        grippers[side] = float(values[0]["position"])
    if not all(map(math.isfinite, grippers.values())):
        raise RuntimeError("The gripper feedback is invalid.")
    return dict(joint_timestamp_ns=int(measured["timestamp"]),
                joints_rad={name: value for name, value in joints.items() if math.isfinite(value)},
                grippers_raw=grippers)


def capture(camera, robot):
    # Camera streams can arrive with different processing delays. Keep recent
    # measured state so an older camera frame can be paired with the right pose.
    history = []
    until = time.monotonic() + 0.35
    while True:
        history.append(read_robot_state(robot))
        if time.monotonic() >= until:
            break
        time.sleep(0.01)
    return capture_from_history(camera, history)


def capture_from_history(camera, history, latest_timeout_ms=500.0, match_timeout_ms=150.0):
    kinds = {name: getattr(gdk.CameraType, name) for name in CAMERAS}
    latest = {name: camera.get_latest_image(kind, latest_timeout_ms) for name, kind in kinds.items()}
    for name, image in latest.items():
        if image is None:
            raise RuntimeError(f"No image from {name}.")

    # Use the newest time shared by all streams, then look up the nearest
    # buffered frame by capture timestamp with the GDK.
    reference = min(history[-1]["joint_timestamp_ns"], *(int(image.timestamp_ns) for image in latest.values()))
    state = min(history, key=lambda row: abs(row["joint_timestamp_ns"] - reference)).copy()
    match_time = state["joint_timestamp_ns"]
    nearest = getattr(camera, "get_nearest_image", None)
    if callable(nearest):
        for name, image in latest.items():
            if int(image.timestamp_ns) == match_time:
                continue
            try:
                candidate = nearest(kinds[name], match_time, match_timeout_ms)
            except (RuntimeError, TypeError):
                continue
            if candidate is not None and abs(int(candidate.timestamp_ns) - match_time) < abs(
                int(image.timestamp_ns) - match_time
            ):
                latest[name] = candidate
    state["cameras"] = {name: encode_camera(image, name) for name, image in latest.items()}
    return state


def main():
    if gdk.gdk_init() != gdk.GDKRes.kSuccess:
        raise RuntimeError("GDK initialization failed.")
    try:
        robot = gdk.Robot()
        camera = gdk.Camera()
        try:
            time.sleep(2)
            for request in sys.stdin:
                if request.strip() != "CAPTURE":
                    raise ValueError("Expected a CAPTURE request.")
                try:
                    response = capture(camera, robot)
                except (RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
                    response = {"error": str(error)}
                print(PREFIX + json.dumps(response, allow_nan=False, separators=(",", ":")), flush=True)
        finally:
            camera.close_camera()
    finally:
        gdk.gdk_release()


if __name__ == "__main__":
    main()
