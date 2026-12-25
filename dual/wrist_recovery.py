"""One pre-control recovery on the dual tea station, scoped to the missing wrist."""

import socket
import sys
import time

from . import wrist_usb as usb

SOCKETS = {key: f"/run/cup-lid-{key}.sock" for key in usb.WRISTS}


def missing(expected):
    if any(expected[k]["serial_number"] != w.serial for k, w in usb.WRISTS.items()):
        return None  # Another station must use its normal ROS checks.
    found = usb.cameras()
    absent = [key for key, wrist in usb.WRISTS.items() if wrist.serial not in found]
    if len(absent) > 1:
        raise RuntimeError(
            "cam1、cam2 均未识别，无法确认另一侧独立在线，禁止重置和 Home"
        )
    return absent[0] if absent else None


def request_reset(key):
    # The socket selects a fixed service. No argument or payload is sent.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(30)
        client.connect(SOCKETS[key])
        with client.makefile("rb") as stream:
            reply = stream.readline(512)
    if reply != b"OK\n":
        raise RuntimeError(
            f"{key} 恢复服务拒绝或失败：{reply.decode(errors='replace').strip()}"
        )


def recover(expected, key):
    wrist = usb.WRISTS[key]
    time.sleep(1)
    current = missing(expected)
    if current is None:
        return False
    if current != key:
        raise RuntimeError(f"掉线设备从 {key} 变为 {current}，禁止重置和 Home")
    print(
        f"[camera-startup] {key} {wrist.label} USB 掉线，尝试单独重置 {wrist.bdf}（限一次）",
        file=sys.stderr,
        flush=True,
    )
    try:
        usb.check_empty(key)
        request_reset(key)
    except (OSError, RuntimeError) as error:
        raise RuntimeError(
            f"{key} {wrist.label} USB 自动恢复失败，禁止 Home：{error}"
        ) from error
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if wrist.serial in usb.cameras():
            time.sleep(1)  # Wait for udev and the video nodes after enumeration.
            found = usb.cameras()
            if wrist.serial not in found:
                continue
            if (usb.SWITCH / wrist.bridge / wrist.bdf) not in found[
                wrist.serial
            ].parents:
                raise RuntimeError(f"{key} 恢复到了非预期的 USB 控制器，禁止 Home")
            if any(w.serial not in found for w in usb.WRISTS.values()):
                raise RuntimeError("另一侧腕相机已掉线，禁止 Home")
            print(
                f"[camera-startup] {key} {wrist.serial} 已重新枚举，重新完整验收三路相机",
                file=sys.stderr,
                flush=True,
            )
            return True
        time.sleep(0.25)
    raise RuntimeError(
        f"{wrist.label} USB 已重置，{key} {wrist.serial} 仍未识别，禁止 Home，请检查接线"
    )
