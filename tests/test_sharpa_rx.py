"""Wave receive guard tests. No hardware connections or control commands."""

import json
import os
import socket
import struct
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from dual import sharpa_rx as rx


def test_serials(monkeypatch, tmp_path):
    a, b = "0123456789AB", "FEDCBA987654"
    p = tmp_path / "config/litchibot/hand_devices.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"serials": {"left": a, "right": b}}))
    monkeypatch.setenv("SHARPA_GELLO_REPO", str(tmp_path))
    monkeypatch.setenv("SHARPA_LEFT_SERIAL", a)
    monkeypatch.setenv("SHARPA_RIGHT_SERIAL", b)
    assert rx.serials() == {"left": a, "right": b}
    monkeypatch.setenv("SHARPA_LEFT_SERIAL", b)
    monkeypatch.setenv("SHARPA_RIGHT_SERIAL", a)
    with pytest.raises(RuntimeError, match="serial mismatch"):
        rx.serials()


def test_packet():
    raw = bytearray(348)
    raw[:2] = bytes.fromhex("bbee")
    raw[8:20] = b"0123456789AB"
    struct.pack_into("<66f", raw, 72, *range(66))
    assert rx.decode(raw, "0123456789AB") == tuple(range(0, 66, 3))
    with pytest.raises(ValueError):
        rx.decode(raw, "0123456789AC")
    struct.pack_into("<f", raw, 72, float("nan"))
    with pytest.raises(ValueError):
        rx.decode(raw, "0123456789AB")


def test_only_fresh_samples_can_be_published():
    state = SimpleNamespace(
        angles=[0.0] * 22,
        velocities=[0.0] * 22,
        torques=[0.0] * 22,
        host_recv_time_us=time.time_ns() // 1000 - 1000,
    )
    message = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace()))
    rx.fill_message(message, "right", state)
    stamp = message.header.stamp
    assert stamp.sec * 10**9 + stamp.nanosec == state.host_recv_time_us * 1000
    assert message.name[0] == "right_thumb_CMC_FE"
    state.host_recv_time_us -= 210_000
    with pytest.raises(ValueError, match="Stale"):
        rx.fill_message(message, "right", state)


def test_require_real_sdk_binds():
    for mask in range(7):
        with pytest.raises(RuntimeError, match="missing filtered"):
            rx.require_sdk_bindings(SimpleNamespace(wave_bound=lambda: mask))
    rx.require_sdk_bindings(SimpleNamespace(wave_bound=lambda: 7))


@pytest.mark.skipif(not hasattr(socket, "SO_BINDTODEVICE"), reason="Linux only")
def test_kernel_filter_loopback():
    # Use unicast loopback only. Exercise the real compiled filters before the SDK.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import ctypes, socket
lib=ctypes.CDLL(None)
left, right = b"0123456789AB", b"FEDCBA987654"
assert lib.wave_configure(b"no-such-nic",left,right) != 0
assert lib.wave_configure(b"lo",left,left) != 0
assert lib.wave_configure(b"lo",left,right) == 0
def packet(sn):
    return bytes.fromhex("bbee010000000016") + sn + bytes(328)
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
    for port,good,bad in [(50000,left,right),(50010,right,left)]:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx:
            dest=("127.0.0.1",port)
            rx.bind(dest)
            assert rx.getsockopt(socket.SOL_SOCKET,socket.SO_BINDTODEVICE,32)==b"lo\\x00"
            rx.settimeout(0.5)
            data=packet(good)
            for wrong in [packet(bad),data[1:],data+b"0",b"X"+data[1:]]:
                tx.sendto(wrong,dest)
            for i in range(12):
                tx.sendto(packet(good[:i]+b"X"+good[i+1:]),dest)
            tx.sendto(data,dest)
            assert rx.recv(512)==data
assert lib.wave_bound()==3
lib.wave_reset_joints()
assert lib.wave_bound()==0
""",
        ],
        check=True,
        env=dict(os.environ, LD_PRELOAD=str(rx.library())),
        timeout=8,
    )
