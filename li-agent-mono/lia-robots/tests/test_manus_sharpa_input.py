from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_robots.robots.devices import SHARPA_JOINTS, sharpa
from lia_robots.teleop import manus_sharpa as module
from lia_robots.teleop.manus_sharpa import target_message


def action(names=SHARPA_JOINTS, positions=None):
    return NS(
        features={
            "joint_names": names,
            "joint_position": np.linspace(0.01, 0.2, 22)
            if positions is None
            else positions,
        }
    )


def test_reorders_vendor_targets_and_preserves_receipt_time():
    from builtin_interfaces.msg import Time

    source = action()
    expected = source.features["joint_position"].tolist()
    source.features["joint_names"] = SHARPA_JOINTS[::-1]
    source.features["joint_position"] = expected[::-1]
    stamp = Time(sec=123, nanosec=456)
    message, adjustments = target_message(source, stamp)
    assert message.name == list(sharpa("left").joints)
    assert list(message.position) == expected
    assert message.header.stamp == stamp
    assert adjustments == []


@pytest.mark.parametrize(
    "source",
    [
        action(names=(SHARPA_JOINTS[0],) * 22),
        action(names=SHARPA_JOINTS[:-1]),
        action(names=tuple("right_" + name for name in SHARPA_JOINTS)),
        action(positions=np.full(22, np.nan)),
        action(positions=np.zeros((22, 1))),
        action(positions=np.full(22, np.inf)),
    ],
)
def test_rejects_malformed_targets(source):
    with pytest.raises(ValueError):
        target_message(source, None)


def test_projects_observed_v4_overshoot_and_reports_original_target():
    from builtin_interfaces.msg import Time

    source = action()
    index = SHARPA_JOINTS.index("index_MCP_FE")
    source.features["joint_position"][index] = -0.18367097299273302
    stamp = Time(sec=123, nanosec=456)
    message, adjustments = target_message(source, stamp)
    codec = sharpa("left")
    expected = source.features["joint_position"].copy()
    expected[index] = codec.lower[index]
    np.testing.assert_array_equal(message.position, expected)
    assert message.header.stamp == stamp
    assert len(adjustments) == 1
    assert adjustments[0]["joint"] == "left_index_MCP_FE"
    assert adjustments[0]["raw_target_rad"] == -0.18367097299273302
    assert adjustments[0]["limited_target_rad"] == codec.lower[index]
    assert adjustments[0]["correction_rad"] == pytest.approx(0.00913804299273302)


@pytest.mark.parametrize("direction", [-1, 1])
def test_projects_every_joint_to_its_own_unchanged_limit(direction):
    codec = sharpa("left")
    boundary = codec.lower if direction == -1 else codec.upper
    values = boundary + direction * 0.1
    source = action(names=SHARPA_JOINTS[::-1], positions=values[::-1])
    from builtin_interfaces.msg import Time

    message, adjustments = target_message(source, Time(sec=1))
    np.testing.assert_array_equal(message.position, boundary)
    assert len(adjustments) == 22
    assert tuple(row["joint"] for row in adjustments) == codec.joints


@pytest.fixture
def usb_paths(tmp_path):
    usb = tmp_path / "usb"
    proc = tmp_path / "proc"
    device = usb / "1-3"
    device.mkdir(parents=True)
    proc.mkdir()
    for name, value in {"serial": "A59A49C6", "busnum": "1", "devnum": "21"}.items():
        (device / name).write_text(value)
    return usb, proc


def test_available_dongle_does_not_reject_unrelated_usb_owner(usb_paths):
    usb, proc = usb_paths
    descriptors = proc / "123456789" / "fd"
    descriptors.mkdir(parents=True)
    (descriptors / "7").symlink_to("/dev/bus/usb/001/022")
    module.assert_dongle_available("A59A49C6", usb_root=usb, proc_root=proc)


def test_busy_dongle_reports_owner_without_touching_it(usb_paths):
    usb, proc = usb_paths
    descriptors = proc / "123456789" / "fd"
    descriptors.mkdir(parents=True)
    (descriptors / "7").symlink_to("/dev/bus/usb/001/021")
    with pytest.raises(RuntimeError, match="already in use by PID.*123456789"):
        module.assert_dongle_available("A59A49C6", usb_root=usb, proc_root=proc)
    assert (descriptors / "7").is_symlink()


def test_missing_configured_dongle_is_rejected(usb_paths):
    usb, proc = usb_paths
    with pytest.raises(RuntimeError, match="expected one connected Manus dongle"):
        module.assert_dongle_available("UNPLUGGED", usb_root=usb, proc_root=proc)


def test_busy_input_fails_before_v4_or_sdk_and_releases_device_lock(
    tmp_path, monkeypatch
):
    from lia_robots.core.lock import DeviceLock

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "lia"))
    (tmp_path / "Calibration_left.mcal").touch()
    monkeypatch.setattr(
        module, "load_retargeter", lambda _: pytest.fail("V4 must not start")
    )

    def busy(_):
        raise RuntimeError("dongle is already in use")

    monkeypatch.setattr(module, "assert_dongle_available", busy)
    with pytest.raises(RuntimeError, match="dongle is already in use"):
        module.run({"calibration_directory": str(tmp_path)}, 0)
    lock = DeviceLock()
    try:
        lock.acquire(["manus:integrated"])
    finally:
        lock.release()


def test_another_input_holding_device_lock_prevents_sdk_start(tmp_path, monkeypatch):
    from lia_robots.core.lock import DeviceLock, DeviceLockedError

    monkeypatch.setenv("LIA_HOME", str(tmp_path / "lia"))
    (tmp_path / "Calibration_left.mcal").touch()
    monkeypatch.setattr(
        module, "load_retargeter", lambda _: pytest.fail("V4 must not start")
    )
    lock = DeviceLock()
    lock.acquire(["manus:integrated"])
    try:
        with pytest.raises(DeviceLockedError):
            module.run({"calibration_directory": str(tmp_path)}, 0)
    finally:
        lock.release()
