"""One PCsensor device only. X11 fallback does not require input-group membership."""

import os
from pathlib import Path
import re
import struct
import subprocess
import time

PEDAL = Path("/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd")
KEYS = {30: "A", 48: "B", 46: "C"}
EVENT = struct.Struct("@llHHi")


class Pedal:
    def __init__(self):
        self.process = None
        self.pending = b""
        self.down = set()
        self.node = PEDAL.resolve(strict=True)
        self.identity = self.node.stat().st_ino
        if os.access(PEDAL, os.R_OK):
            self.fd = os.open(PEDAL, os.O_RDONLY | os.O_NONBLOCK)
        else:
            name = "PCsensor FootSwitch Keyboard"
            info = subprocess.check_output(["xinput", "list-props", name], text=True, timeout=2)
            if not re.search(r'Device Node \(\d+\):\s*"' + re.escape(str(self.node)) + '"', info):
                raise RuntimeError("XInput foot switch identity mismatch")
            self.process = subprocess.Popen(
                ["stdbuf", "-oL", "xinput", "test", name], stdout=subprocess.PIPE
            )
            self.fd = self.process.stdout.fileno()
            os.set_blocking(self.fd, False)

    def decode(self, raw):
        if self.process is None:
            _, _, kind, code, value = EVENT.unpack(raw)
            if kind == 0 and code == 3:
                raise ConnectionError("Foot switch event overrun")
            if kind == 1 and value in (0, 1):
                yield code, bool(value)
            return
        self.pending += raw
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            match = re.fullmatch(rb"key\s+(press|release)\s+(\d+)", line.strip())
            if not match:
                raise ValueError(f"Unexpected foot switch event: {line!r}")
            yield int(match[2]) - 8, match[1] == b"press"

    def keys(self):
        if PEDAL.stat().st_ino != self.identity:
            raise ConnectionError("Foot switch replaced")
        while True:
            try:
                raw = os.read(self.fd, 1024 if self.process else EVENT.size)
            except BlockingIOError:
                return
            if not raw:
                raise ConnectionError("Foot switch disconnected")
            for code, pressed in self.decode(raw):
                if code not in KEYS:
                    raise ValueError(f"Unmapped pedal code {code}")
                if not pressed:
                    self.down.discard(code)
                elif code not in self.down:
                    self.down.add(code)
                    yield KEYS[code]

    def close(self):
        if self.process:
            self.process.terminate()
            self.process.wait(timeout=2)
            self.process.stdout.close()
        else:
            os.close(self.fd)


if __name__ == "__main__":
    pedal = Pedal()
    try:
        while True:
            for k in pedal.keys():
                print(k, flush=True)
            time.sleep(0.01)
    finally:
        pedal.close()
