"""Left GELLO input and exclusive Linux foot-switch events."""

import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np


class FootSwitch:
    event = struct.Struct("llHHi")

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            name = bytearray(256)
            fcntl.ioctl(self.fd, 0x81004506, name)
            if b"PCsensor FootSwitch" not in name:
                raise ValueError("expected the dedicated PCsensor FootSwitch keyboard")
            fcntl.ioctl(self.fd, 0x400445A0, struct.pack("i", 1))
            fcntl.ioctl(self.fd, 0x40044590, 1)
            self.down = self.keys_down()
        except BaseException:
            os.close(self.fd)
            raise

    def keys_down(self):
        keys = bytearray(96)
        fcntl.ioctl(self.fd, 0x80604518, keys)
        return {i for i in range(768) if keys[i // 8] & (1 << (i % 8))}

    def poll(self, *, max_age=0.25, discard_pending=False):
        events = []
        for _ in range(16):
            try:
                data = os.read(self.fd, self.event.size * 64)
            except BlockingIOError:
                return events
            if not data or len(data) % self.event.size:
                raise RuntimeError("foot switch disconnected or invalid event packet")
            if discard_pending:
                continue
            for sec, usec, kind, code, value in self.event.iter_unpack(data):
                if kind == 0 and code == 3:
                    raise RuntimeError("foot switch events lost (SYN_DROPPED)")
                if kind != 1:
                    continue
                if (
                    max_age is not None
                    and not 0 <= time.monotonic() - sec - usec / 1e6 <= max_age
                ):
                    raise RuntimeError("stale foot switch event; no control handoff")
                if value == 1 and code not in self.down:
                    self.down.add(code)
                    events.append((code, "pressed"))
                elif value == 0:
                    self.down.discard(code)
                    events.append((code, "released"))
        raise RuntimeError("foot switch event backlog exceeded")

    def neutral(self):
        # Between episodes, discard historical edges and resync from kernel state.
        self.poll(discard_pending=True)
        self.down = self.keys_down()
        if self.down:
            raise ValueError("release all foot pedals before starting an episode")

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def load_reader(repository, config_path):
    root = Path(repository).resolve()
    paths = [root / "adapters/pico/src", root / "portable_deps/gello_software"]
    previous = list(sys.path)
    try:
        sys.path[:0] = [str(p) for p in paths]
        module = importlib.import_module("pico_bimanual_franka_teleop.gello_input")
        driver = importlib.import_module("gello.dynamixel.driver")
        if not Path(module.__file__).resolve().is_relative_to(paths[0]) or not Path(
            driver.__file__
        ).resolve().is_relative_to(paths[1]):
            raise ValueError("GELLO module was loaded from a different repository")
        cfg = module.load_gello_config(config_path)
        reader = module._SideReader(
            "left",
            cfg.left,
            baudrate=cfg.baudrate,
            joint_ids=cfg.joint_ids,
            signs=np.asarray(cfg.standard_signs)
            * np.asarray(cfg.left.direction_correction),
            max_joint_jump=cfg.max_joint_jump,
            stale_timeout=cfg.stale_timeout,
            reader_factory=module.DynamixelJointReader,
        )
    finally:
        sys.path[:] = previous
    return reader, cfg


class GelloInput:
    def __init__(self, settings):
        keys = settings["pedal_codes"]
        if (
            set(keys) != {"takeover", "finish", "resume"}
            or any(type(k) is not int or not 1 <= k <= 767 for k in keys.values())
            or len(set(keys.values())) != 3
        ):
            raise ValueError("configure three distinct verified pedal key codes")
        self.keys = keys
        self.settings = dict(settings)
        self.pedals = FootSwitch(settings["pedal_device"])
        self.reader = None
        try:
            self._connect()
        except BaseException:
            self.close()
            raise

    def _connect(self):
        self.reader, self.config = load_reader(
            self.settings["repository"], self.settings["gello_config"]
        )
        deadline = time.monotonic() + self.config.ready_timeout
        stable_since, last_error = None, None
        while True:
            try:
                self.sample()
            except RuntimeError as error:
                stable_since, last_error = None, str(error)
            else:
                now = time.monotonic()
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= 0.3:
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"GELLO input did not stabilize: {last_error}")
            time.sleep(0.02)
        self.identity = {
            "gello_serial": self.config.left.expected_serial,
            "gello_config_sha256": hashlib.sha256(
                Path(self.settings["gello_config"]).read_bytes()
            ).hexdigest(),
            "pedal_codes": dict(self.keys),
        }

    def sample(self):
        q, stamp, error, _ = self.reader.snapshot()
        if (
            error
            or q is None
            or stamp is None
            or not 0 <= time.monotonic() - stamp <= self.config.stale_timeout
        ):
            raise RuntimeError(f"GELLO feedback unavailable or stale: {error}")
        return np.asarray(q).copy(), stamp

    def reset(self):
        self.pedals.neutral()
        try:
            self.sample()
        except RuntimeError as error:
            print(f"回合尚未开始，GELLO 输入异常：{error}；尝试重连一次。", flush=True)
            self.reader.close()
            self.reader = None
            self._connect()
            self.pedals.neutral()
            self.sample()
            print("GELLO 输入已恢复并通过稳定性检查。", flush=True)

    def poll(self):
        inverse = {v: k for k, v in self.keys.items()}
        events = [(inverse[k], v) for k, v in self.pedals.poll() if k in inverse]
        q, stamp = self.sample()
        return q, stamp, events, {inverse[k] for k in self.pedals.down if k in inverse}

    def close(self):
        try:
            if self.reader is not None:
                self.reader.close()
        finally:
            self.pedals.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Read operator inputs only; never connects to Franka"
    )
    parser.add_argument(
        "--device", default="/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd"
    )
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument(
        "--settings", help="also read left GELLO using this JSON (requires pedal_codes)"
    )
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        parser.error("seconds must be in (0, 300]")
    source = (
        GelloInput(json.loads(Path(args.settings).read_text()))
        if args.settings
        else FootSwitch(args.device)
    )
    try:
        pedals = source.pedals if args.settings else source
        pedals.neutral()
        print(
            "只读检查：未连接机械臂。依次踩下并松开左、中、右踏板；记录 code 和 pressed/released。Ctrl-C 退出。",
            flush=True,
        )
        deadline, report = time.monotonic() + args.seconds, 0.0
        while time.monotonic() < deadline:
            for code, event in pedals.poll():
                print(f"code={code} {event}", flush=True)
            if args.settings and time.monotonic() >= report:
                q, stamp = source.sample()
                print(
                    f"left_gello_rad={q.round(4).tolist()} age_ms={(time.monotonic() - stamp) * 1000:.1f}",
                    flush=True,
                )
                report = time.monotonic() + 1
            time.sleep(0.01)
    finally:
        source.close()


if __name__ == "__main__":
    main()
