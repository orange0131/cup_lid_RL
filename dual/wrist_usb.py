"""Fixed wrist USB topology. Each isolated system service has a fixed script path."""

from pathlib import Path
import sys
import time
from typing import NamedTuple

DRIVER = Path("/sys/bus/pci/drivers/xhci-pci-renesas")
USB = Path("/sys/bus/usb/devices")
PCI = Path("/sys/bus/pci/devices")
SWITCH = Path("/sys/devices/pci0000:00/0000:00:1a.0/0000:02:00.0")
RIGHT = "CV2A96100075"
LEFT = "CV2C861000YY"


class Wrist(NamedTuple):
    serial: str
    bdf: str
    bridge: str
    label: str

    @property
    def pci(self):
        return PCI / self.bdf


WRISTS = {
    "cam1": Wrist(LEFT, "0000:07:00.0", "0000:03:04.0", "左腕"),
    "cam2": Wrist(RIGHT, "0000:06:00.0", "0000:03:03.0", "右腕"),
}


def value(path):
    return path.read_text().strip()


def cameras():
    """Recognize the two Gemini 305 units even if USB bus numbers change."""
    found = {}
    for port in USB.iterdir():
        if "-" not in port.name or ":" in port.name:
            continue
        try:
            if (
                value(port / "idVendor") != "2bc5"
                or value(port / "idProduct") != "0840"
            ):
                continue
            serial = value(port / "serial")
            if serial in found:
                raise RuntimeError("duplicate Orbbec serial")
            found[serial] = port.resolve(strict=True)
        except FileNotFoundError:
            continue
    return found


def check_empty(key):
    # A secondary bus reset is allowed only on this dedicated single-function bus.
    wrist = WRISTS[key]
    peer = WRISTS["cam2" if key == "cam1" else "cam1"]
    device = wrist.pci.resolve(strict=True)
    bridge = SWITCH / wrist.bridge
    if (
        device != bridge / wrist.bdf
        or list(bridge.glob("????:??:??.?")) != [device]
        or value(device / "vendor") != "0x1912"
        or value(device / "device") != "0x0014"
        or value(device / "reset_method") != "bus"
        or (device / "driver").resolve(strict=True) != DRIVER
    ):
        raise RuntimeError("dedicated PCI controller identity mismatch")
    hubs = list(device.glob("usb[0-9]*"))
    if len(hubs) != 2 or any(value(h / "serial") != wrist.bdf for h in hubs):
        raise RuntimeError("USB root hub identity mismatch")
    for hub in hubs:
        for port in hub.iterdir():
            if port.name.startswith(hub.name[3:] + "-") and ":" not in port.name:
                raise RuntimeError("controller occupied, refusing reset")
    found = cameras()
    if (
        wrist.serial in found
        or peer.serial not in found
        or (SWITCH / peer.bridge / peer.bdf) not in found[peer.serial].parents
    ):
        raise RuntimeError(
            "target already online or opposite wrist not on its own controller"
        )


def reset_empty_controller(key):
    wrist = WRISTS[key]
    check_empty(key)
    try:
        (DRIVER / "unbind").write_text(wrist.bdf)
        (wrist.pci / "reset").write_text("1")
        time.sleep(1)
    finally:
        if not (wrist.pci / "driver").is_symlink():
            (DRIVER / "bind").write_text(wrist.bdf)
    if (wrist.pci / "driver").resolve(strict=True) != DRIVER:
        raise RuntimeError("failed to reattach USB controller")


if __name__ == "__main__":
    try:
        if len(sys.argv) != 1:
            raise RuntimeError("no arguments accepted")
        # No device identifiers, paths or commands are read from the socket.
        paths = {f"/usr/local/sbin/cup-lid-{k}.py": k for k in WRISTS}
        reset_empty_controller(paths[__file__])
    except Exception as exc:
        print(f"ERROR {exc}", flush=True)
        raise
    print("OK", flush=True)
