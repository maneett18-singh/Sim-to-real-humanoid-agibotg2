"""Hand one joint endpoint to GDK through the existing Windows SSH tunnel."""

import json
import shlex
import subprocess
import sys
from pathlib import Path


def send_endpoint(endpoint, *, execute=False):
    exchange({**endpoint, "execute": execute}, execute=execute)


def read_robot_arms():
    positions = exchange({"state_only": True})
    if positions is None:
        raise SystemExit("The G2 did not return measured arm positions.")
    return positions


def exchange(payload, *, execute=False):
    # Keep stdin free for the JSON request and a separate user confirmation.
    source = Path(__file__).with_name("g2_endpoint.py").read_text()
    remote = 'cd "$HOME/app" && . ./env.sh && exec python3 -u -c ' + shlex.quote(source)
    command = ["ssh", "-T", "-o", "ConnectTimeout=5", "-p", "2222", "agi@127.0.0.1", remote]
    request = json.dumps(payload, allow_nan=False)
    positions = None
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        try:
            process.stdin.write(request + "\n")
            process.stdin.flush()
            for line in process.stdout:
                if line.startswith("G2_ARM_STATE "):
                    positions = json.loads(line[len("G2_ARM_STATE "):])
                elif line.rstrip() == "G2_WAIT_FOR_CONFIRMATION":
                    confirmation = ""
                    if sys.stdin.isatty():
                        confirmation = input("Check physical clearance and the E-stop. Type MOVE to send the endpoint: ")
                    process.stdin.write(("MOVE" if confirmation == "MOVE" else "CANCEL") + "\n")
                    process.stdin.flush()
                else:
                    print(line, end="", flush=True)
        except (EOFError, KeyboardInterrupt, BrokenPipeError):
            process.stdin.close()
            process.terminate()
            if execute:
                raise SystemExit("SSH session ended. If motion was already sent, use the robot's stop controls.")
            raise SystemExit("The preview was interrupted.")
        result = process.wait()
        if result:
            raise SystemExit(result)
    return positions
