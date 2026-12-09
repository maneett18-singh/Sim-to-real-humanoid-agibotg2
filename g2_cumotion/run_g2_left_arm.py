"""Run the left-arm example in the current Isaac Sim session from Ubuntu."""

import json
import math
import socket
import time
from pathlib import Path


def send_code(code, *, port=8226, token=None):
    if token is not None:
        code = f"# isaacsim-python-server-token: {token}\n{code}"
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=30) as connection:
            connection.sendall(code.encode())
            connection.shutdown(socket.SHUT_WR)
            with connection.makefile() as reply:
                response = json.load(reply)
    except ConnectionRefusedError:
        raise SystemExit(
            f"Isaac Sim's Python Server is not listening on 127.0.0.1:{port}. "
            "Enable isaacsim.code_editor.python_server in Window > Extensions."
        ) from None
    except TimeoutError:
        raise SystemExit("No response from Isaac Sim within 30 seconds. Check its Console.") from None
    except json.JSONDecodeError:
        raise SystemExit("Isaac Sim returned an unreadable response. Check its Console.") from None

    if response.get("status") != "ok":
        raise SystemExit(json.dumps(response, indent=2))
    return response.get("output", "")


def main():
    script = Path(__file__).resolve().with_name("g2_left_arm_example.py")

    # The running Isaac Sim process reads the example from its workspace mount.
    output = send_code(f"""
from pathlib import Path

script = Path({str(script)!r})
scope = {{}}
exec(compile(script.read_text(), str(script), "exec"), scope)
if not scope["EXECUTE"]:
    scope["start_playback"](
        scope["articulation"], scope["robot"],
        scope["trajectory"], scope["start"], scope["goal"],
    )
""")
    if output:
        print(output, flush=True)
    print("Watch the left elbow. Waiting for measured motion...", flush=True)

    measured = wait_for_playback()
    elbow = measured["positions_rad"]["idx24_arm_l_joint4"]
    print(f"Measured elbow angle: {math.degrees(elbow):.1f}°.")
    check_tracking(measured)


def wait_for_playback(timeout=25):
    # Query the task separately so Kit can keep stepping physics between calls.
    status_code = """
import json
import g2_planner_template as helper

task = helper._playback_task
print(json.dumps(task.result() if task.done() else None))
"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.5)
        measured = json.loads(send_code(status_code))
        if measured is not None:
            return measured
    raise SystemExit("Playback did not finish. Check that Isaac Sim is still playing.")


def check_tracking(measured):
    if measured["max_error_deg"] > 2:
        raise SystemExit(f"The arm missed the target by up to {measured['max_error_deg']:.1f}°. "
                         "Check the joint drives and other controllers in the stage.")


if __name__ == "__main__":
    main()
