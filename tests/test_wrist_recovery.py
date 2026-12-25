"""Model sysfs in a private directory. Never connect to the installed services."""

from types import SimpleNamespace
import pytest

from dual import wrist_usb as usb
from dual import wrist_recovery as recovery

EXPECTED = {"cam1": {"serial_number": usb.LEFT}, "cam2": {"serial_number": usb.RIGHT}}


@pytest.fixture(params=["cam1", "cam2"])
def rig(tmp_path, monkeypatch, request):
    key = request.param
    other = "cam2" if key == "cam1" else "cam1"
    for name in ("SWITCH", "PCI", "DRIVER", "USB"):
        folder = tmp_path / name
        folder.mkdir()
        monkeypatch.setattr(usb, name, folder)
    for wrist in usb.WRISTS.values():
        device = usb.SWITCH / wrist.bridge / wrist.bdf
        device.mkdir(parents=True)
        wrist.pci.symlink_to(device)
        (device / "driver").symlink_to(usb.DRIVER)
        for name, val in (
            ("vendor", "0x1912"),
            ("device", "0x0014"),
            ("reset_method", "bus"),
        ):
            (device / name).write_text(val)
        for number in (7, 8):
            hub = device / f"usb{number}"
            hub.mkdir()
            (hub / "serial").write_text(wrist.bdf)
            (hub / f"{number}-0:1.0").mkdir()

    def attach(port, serial):
        port.mkdir()
        (port / "idVendor").write_text("2bc5")
        (port / "idProduct").write_text("0840")
        (port / "serial").write_text(serial)
        (usb.USB / port.name).symlink_to(port)

    peer = usb.WRISTS[other]
    attach(peer.pci / "usb8/8-2", peer.serial)
    calls = []
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(
        recovery, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    )
    monkeypatch.setattr(
        recovery, "request_reset", lambda k: calls.append((k, clock.now))
    )
    return SimpleNamespace(
        attach=attach,
        clock=clock,
        calls=calls,
        key=key,
        wrist=usb.WRISTS[key],
        peer=peer,
    )


@pytest.mark.parametrize("delay", [1, 23, 40, 50])
def test_enumeration_is_bounded_and_only_one_reset(rig, monkeypatch, delay):
    read = usb.cameras

    def cameras():
        if (
            rig.calls
            and rig.clock.now >= rig.calls[0][1] + delay
            and rig.wrist.serial not in read()
        ):
            rig.attach(rig.wrist.pci / "usb8/8-1", rig.wrist.serial)
        return read()

    monkeypatch.setattr(usb, "cameras", cameras)
    assert recovery.missing(EXPECTED) == rig.key
    if delay < 45:
        assert recovery.recover(EXPECTED, rig.key)
        assert not recovery.missing(EXPECTED)
    else:
        with pytest.raises(RuntimeError, match="仍未识别"):
            recovery.recover(EXPECTED, rig.key)
    assert rig.calls == [(rig.key, 1)]


@pytest.mark.parametrize(
    "kind", ["busy", "other_pci", "wrong_id", "no_peer", "other_controller"]
)
def test_never_reset_unverified_topology(rig, kind):
    pci = rig.wrist.pci
    if kind == "busy":
        (pci / "usb7/7-2").mkdir()
    elif kind == "other_pci":
        (pci.resolve().parent / "0000:06:00.1").mkdir()
    elif kind == "wrong_id":
        (pci / "device").write_text("0xffff")
    elif kind == "no_peer":
        (usb.USB / "8-2").unlink()
        with pytest.raises(RuntimeError, match="均未识别"):
            recovery.missing(EXPECTED)
    else:
        rig.attach(usb.USB.parent / "3-1", rig.wrist.serial)
    with pytest.raises(RuntimeError):
        usb.check_empty(rig.key)
    assert not rig.calls


def test_online_or_different_station_no_reset(rig):
    assert not recovery.missing(dict(EXPECTED, cam2={"serial_number": "other"}))
    rig.attach(rig.wrist.pci / "usb8/8-1", rig.wrist.serial)
    assert not recovery.recover(EXPECTED, rig.key)
    assert not rig.calls


def test_installation_missing_never_releases_startup(rig, monkeypatch):
    def unavailable(key):
        raise FileNotFoundError("missing socket")

    monkeypatch.setattr(recovery, "request_reset", unavailable)
    with pytest.raises(RuntimeError, match="禁止 Home"):
        recovery.recover(EXPECTED, rig.key)


def test_refuse_to_switch_sides_when_another_camera_drops(rig):
    rig.attach(rig.wrist.pci / "usb8/8-1", rig.wrist.serial)
    (usb.USB / "8-2").unlink()
    with pytest.raises(RuntimeError, match="掉线设备"):
        recovery.recover(EXPECTED, rig.key)
    assert not rig.calls


def test_service_writes_only_target_controller(rig, monkeypatch):
    monkeypatch.setattr(usb, "time", SimpleNamespace(sleep=lambda _: None))
    usb.reset_empty_controller(rig.key)
    assert (usb.DRIVER / "unbind").read_text() == rig.wrist.bdf
    assert (rig.wrist.pci / "reset").read_text() == "1"
    assert not (rig.peer.pci / "reset").exists()
