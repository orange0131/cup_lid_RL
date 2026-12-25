"""Route identical PCsensor switches by physical USB path, never by enumeration."""

import fcntl
import json

import os
from pathlib import Path
import re
import struct
import subprocess
import time

CONFIG = Path(__file__).resolve().parents[1] / ".local/pedals.json"
KEYS = {30: "A", 48: "B", 46: "C"}
EVENT = struct.Struct("@llHHi")


class Pedal:
    def __init__(self, path):
        self.path = Path(path)
        self.process = None
        self.pending = b""
        self.down = set()
        self.node = self.path.resolve(strict=True)
        self.identity = self.node.stat().st_ino
        device = Path("/sys/class/input") / self.node.name / "device"
        if (
            self.path.parent != Path("/dev/input/by-path")
            or (device / "name").read_text().strip() != "PCsensor FootSwitch Keyboard"
            or (device / "id/vendor").read_text().strip() != "3553"
            or (device / "id/product").read_text().strip() != "b001"
        ):
            raise RuntimeError(f"Unexpected foot switch at {path}")
        if os.access(self.node, os.R_OK):
            self.fd = os.open(self.node, os.O_RDONLY | os.O_NONBLOCK)
            try:
                # Linux EVIOCGKEY(96), including keys held before the fd opened.
                bits = bytearray(96)
                fcntl.ioctl(self.fd, 0x80604518, bits)
                if any(bits):
                    raise RuntimeError(f"Release foot switch before startup: {path}")
            except BaseException:
                os.close(self.fd)
                raise
        else:
            # Resolve the X11 id by device node. Identical names are ambiguous.
            listing = subprocess.check_output(
                ["xinput", "list", "--short"], text=True, timeout=2
            )
            matches = []
            for identifier in re.findall(
                r"PCsensor FootSwitch Keyboard\s+id=(\d+)", listing
            ):
                props = subprocess.check_output(
                    ["xinput", "list-props", identifier], text=True, timeout=2
                )
                if f'"{self.node}"' in props:
                    matches.append(identifier)
            if len(matches) != 1:
                raise RuntimeError(f"XInput foot switch identity mismatch at {path}")
            self.process = subprocess.Popen(
                ["stdbuf", "-oL", "xinput", "test", matches[0]], stdout=subprocess.PIPE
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
        if self.path.stat().st_ino != self.identity:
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


class Pedals:
    def __init__(self):
        cfg = json.loads(CONFIG.read_text())
        if set(cfg) != {"session", "arms"} or Path(cfg["arms"]).samefile(
            cfg["session"]
        ):
            raise ValueError("Configure two distinct pedal paths in .local/pedals.json")
        self.session = Pedal(cfg["session"])
        try:
            self.arms = Pedal(cfg["arms"])
        except BaseException:
            self.session.close()
            raise

    @property
    def down(self):
        return self.session.down or self.arms.down

    def keys(self):
        yield from self.session.keys()
        for key in self.arms.keys():
            yield {"A": "arm_left", "B": "arm_home", "C": "arm_right"}[key]

    def close(self):
        try:
            self.session.close()
        finally:
            self.arms.close()


if __name__ == "__main__":
    pedal = Pedals()
    print(f"session={pedal.session.node} arms={pedal.arms.node}", flush=True)
    try:
        while True:
            for k in pedal.keys():
                print(k, flush=True)
            time.sleep(0.01)
    finally:
        pedal.close()
