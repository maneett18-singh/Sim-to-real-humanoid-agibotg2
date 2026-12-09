"""Bounded JSON messages over the G2's existing SSH connection."""

import json
import os
import select
import time


PREFIX = b"G2_LIVE "
MAX_BYTES = 16 * 1024**2


def send(stream, message):
    line = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    stream.write(PREFIX + line + b"\n")
    stream.flush()


class Messages:
    def __init__(self, stream):
        self.stream = stream
        self.pending = bytearray()

    def receive(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            while (end := self.pending.find(b"\n")) != -1:
                line = self.pending[:end]
                del self.pending[:end+1]
                if line.startswith(PREFIX):
                    result = json.loads(line[len(PREFIX):])
                    if not isinstance(result, dict):
                        raise ValueError("Invalid G2 message.")
                    return result
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.stream], [], [], remaining)[0]:
                raise TimeoutError("No message before deadline.")
            block = os.read(self.stream.fileno(), 65536)
            if not block:
                raise EOFError("Peer disconnected.")
            self.pending.extend(block)
            if len(self.pending) > MAX_BYTES:
                raise ValueError("G2 message exceeded maximum length.")
