"""Wave SE joint feedback isolation for this station's dedicated worker only."""

import argparse
import ctypes
import hashlib
import math
import os
from pathlib import Path
import re
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

NIC = "eno1"
PORTS = {"left": 50000, "right": 50010}
ROOT = Path(__file__).resolve().parents[1]


def library():
    """Build atomically in the ignored station directory, never in the vendor SDK."""
    src = Path(__file__).with_suffix(".c")
    dest = (
        ROOT
        / ".local"
        / ("wave-rx-" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    )
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            lib = Path(tmp) / "guard.so"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-ldl",
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            lib.replace(dest)
    return dest


def launch(module):
    """Only re-exec this worker. Keep the existing protocol FD and signal handling."""
    lib = str(library())
    if not os.environ.pop("DUAL_WAVE_RX_LAUNCHED", None):
        preload = ":".join(filter(None, (lib, os.getenv("LD_PRELOAD"))))
        os.execve(
            sys.executable,
            [sys.executable, "-m", module, *sys.argv[1:]],
            dict(os.environ, LD_PRELOAD=preload, DUAL_WAVE_RX_LAUNCHED="1"),
        )
    # Do not impose the guard on children (GELLO, pedal utilities, etc.).
    old = os.environ.pop("LD_PRELOAD", "").split(":")
    if old[0] != lib or not hasattr(ctypes.CDLL(None), "wave_configure"):
        raise RuntimeError("Wave RX guard unavailable; refusing unfiltered feedback")
    if len(old) > 1:
        os.environ["LD_PRELOAD"] = ":".join(old[1:])


def serials():
    from deploy.fr3_sharpa_runtime.wave_se import load_serials

    config = (
        Path(os.environ["SHARPA_GELLO_REPO"]) / "config/litchibot/hand_devices.json"
    )
    expected = load_serials(config)
    for side in PORTS:
        sn = os.environ[f"SHARPA_{side.upper()}_SERIAL"]
        if not re.fullmatch("[0-9A-F]{12}", sn) or sn != expected[side]:
            raise RuntimeError(f"Wave {side} serial mismatch with {config}")
    return expected


def discover(expected, timeout=5.0):
    from deploy.fr3_sharpa_runtime.wave_se import prepare_sdk

    prepare_sdk(os.environ["SHARPA_WAVE_SE_SDK"])
    import sharpa

    manager = sharpa.SharpaWaveManager.get_instance()
    deadline = time.monotonic() + timeout
    while True:
        devices = {d.sn: d for d in manager.get_all_devices()}
        if all(expected[side] in devices for side in PORTS):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Missing Wave heartbeat on {NIC}: expected {expected}, got {list(devices)}"
            )
        time.sleep(0.05)
    ips = {}
    for side in PORTS:
        device = devices[expected[side]]
        if device.device_type != sharpa.DeviceType.HAND or device.hand_side != getattr(
            sharpa.HandSide, side.upper()
        ):
            raise RuntimeError(f"Wrong Wave device type or side for {side}")
        ips[side] = device.ip
    if ips["left"] == ips["right"]:
        raise RuntimeError("Duplicate Wave IP")
    return ips


def decode(raw, sn):
    # Pinned Wave SE packet: header, 22 little-endian (angle, velocity, torque) triples.
    if len(raw) != 348 or raw[:2] != b"\xbb\xee" or raw[8:20] != sn.encode("ascii"):
        raise ValueError("Invalid Wave joint packet or serial")
    values = struct.unpack_from("<66f", raw, 72)
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite Wave joint data")
    return values[::3]


def observe(expected, ips, seconds):
    from deploy.fr3_sharpa_runtime.ros_observation import MAX_AGE_NS

    stats = {
        side: {"packets": 0, "max_gap_ms": 0.0, "max_step_rad": 0.0} for side in PORTS
    }
    last = {}
    with ExitStack() as stack:
        streams = {}
        for side, port in PORTS.items():
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", port))
            if (
                sock.getsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, 32).rstrip(
                    b"\0"
                )
                != NIC.encode()
            ):
                raise RuntimeError(f"Missing Wave interface binding on {side}")
            streams[sock] = side
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            for sock in select.select(list(streams), [], [], 0.025)[0]:
                raw, (ip, _) = sock.recvfrom(1024)
                side = streams[sock]
                if ip != ips[side]:
                    raise RuntimeError(f"Unexpected Wave {side} source {ip}")
                q = decode(raw, expected[side])
                now = time.monotonic()
                prev, old = last.get(side, (start, q))
                info = stats[side]
                info["packets"] += 1
                info["max_gap_ms"] = max(info["max_gap_ms"], (now - prev) * 1000)
                info["max_step_rad"] = max(
                    info["max_step_rad"], max(abs(a - b) for a, b in zip(q, old))
                )
                last[side] = now, q
        for side, info in stats.items():
            gap = time.monotonic() - last.get(side, (start,))[0]
            info["max_gap_ms"] = max(info["max_gap_ms"], gap * 1000)
            if info["packets"] < 2 or info["max_gap_ms"] > MAX_AGE_NS / 1e6:
                raise RuntimeError(
                    f"Missing/stale {side} Wave feedback on {NIC}: {info}"
                )
    return stats


def preflight(seconds=0.3):
    expected = serials()
    guard = ctypes.CDLL(None)
    guard.wave_configure.argtypes = [ctypes.c_char_p] * 3
    if guard.wave_configure(
        NIC.encode(), expected["left"].encode(), expected["right"].encode()
    ):
        raise RuntimeError(f"Cannot configure Wave RX on {NIC}")
    ips = discover(expected)
    if guard.wave_bound() != 4:
        raise RuntimeError("Wave SDK heartbeat was not bound to the station interface")
    stats = observe(expected, ips, seconds)
    for side, info in stats.items():
        print(
            f"Wave {side} {NIC} {ips[side]} SN={expected[side]} "
            f"frames={info['packets']} rate={info['packets'] / seconds:.1f}Hz "
            f"max_gap={info['max_gap_ms']:.2f}ms max_step={info['max_step_rad']:.6f}rad",
            file=sys.stderr,
            flush=True,
        )
    guard.wave_reset_joints()
    return guard


def require_sdk_bindings(guard):
    if guard.wave_bound() != 7:
        raise RuntimeError(
            "Wave SDK missing filtered left/right receivers; motion blocked"
        )


def fill_message(message, side, state):
    """Do not give an old cached SDK sample a fresh ROS timestamp after packet loss."""
    from deploy.fr3_sharpa_runtime.ros_observation import MAX_AGE_NS
    from deploy.fr3_sharpa_runtime.protocol import SHARPA_JOINT_NAMES

    received = int(state.host_recv_time_us) * 1000
    if received <= 0 or not 0 <= time.time_ns() - received <= MAX_AGE_NS:
        raise ValueError(f"Stale Wave {side} joint packet")
    if len(state.angles) != len(SHARPA_JOINT_NAMES) or not all(
        map(math.isfinite, state.angles)
    ):
        raise ValueError(f"Invalid Wave {side} angles")
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(received, 10**9)
    message.name = [f"{side}_{name}" for name in SHARPA_JOINT_NAMES]
    message.position = list(state.angles)
    message.velocity = list(state.velocities)
    message.effort = list(state.torques)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Passive Wave joint check, no connect or enable"
    )
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 300:
        parser.error("--seconds must be in [1,300]")
    launch(__spec__.name)
    preflight(args.seconds)
