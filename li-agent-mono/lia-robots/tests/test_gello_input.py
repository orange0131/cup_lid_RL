import time

import pytest

from lia_robots.teleop import gello


@pytest.fixture
def pedals(monkeypatch):
    monkeypatch.setattr(gello.os, "open", lambda *a: 99)
    monkeypatch.setattr(gello.os, "close", lambda *a: None)

    def ioctl(fd, command, value):
        if command == 0x81004506:
            value[: len(b"PCsensor FootSwitch Keyboard")] = (
                b"PCsensor FootSwitch Keyboard"
            )

    monkeypatch.setattr(gello.fcntl, "ioctl", ioctl)
    return gello.FootSwitch("fake")


def event(code, value, *, kind=1, age=0):
    stamp = time.monotonic() - age
    sec = int(stamp)
    return gello.FootSwitch.event.pack(sec, int((stamp - sec) * 1e6), kind, code, value)


def stream(monkeypatch, data):
    packets = iter([data])

    def read(*args):
        try:
            return next(packets)
        except StopIteration:
            raise BlockingIOError

    monkeypatch.setattr(gello.os, "read", read)


def test_pressed_release_and_repeat_filter(pedals, monkeypatch):
    stream(monkeypatch, event(30, 1) + event(30, 2) + event(30, 1) + event(30, 0))
    assert pedals.poll() == [(30, "pressed"), (30, "released")]
    assert pedals.down == set()


@pytest.mark.parametrize(
    "packet,match",
    [
        (b"", "disconnected"),
        (b"x", "invalid"),
        (event(3, 0, kind=0), "lost"),
        (event(30, 1, age=1), "stale"),
    ],
)
def test_bad_or_missing_events_fail_closed(pedals, monkeypatch, packet, match):
    stream(monkeypatch, packet)
    with pytest.raises(RuntimeError, match=match):
        pedals.poll()


def test_episode_start_requires_all_pedals_released(pedals, monkeypatch):
    stream(monkeypatch, event(30, 1))
    monkeypatch.setattr(pedals, "keys_down", lambda: {30})
    with pytest.raises(ValueError, match="release all"):
        pedals.neutral()


@pytest.mark.parametrize("held", [set(), {30}])
def test_episode_start_resyncs_overflow_without_replaying_old_edges(
    pedals, monkeypatch, held
):
    stream(
        monkeypatch,
        event(3, 0, kind=0, age=60)
        + event(46, 1, age=60)
        + event(0, 0, kind=0, age=60),
    )
    pedals.down = {30}
    monkeypatch.setattr(pedals, "keys_down", lambda: held.copy())
    if held:
        with pytest.raises(ValueError, match="release all"):
            pedals.neutral()
    else:
        pedals.neutral()
        assert pedals.down == set()
        stream(monkeypatch, event(30, 1) + event(30, 0))
        assert pedals.poll() == [(30, "pressed"), (30, "released")]


@pytest.mark.parametrize("packet", [b"", b"x"])
def test_episode_start_still_rejects_disconnected_or_invalid_device(
    pedals, monkeypatch, packet
):
    stream(monkeypatch, packet)
    with pytest.raises(RuntimeError, match="disconnected or invalid"):
        pedals.neutral()


def test_unverified_mapping_rejected_before_opening_devices(monkeypatch):
    monkeypatch.setattr(gello.os, "open", lambda *a: pytest.fail("must validate first"))
    with pytest.raises(ValueError, match="verified"):
        gello.GelloInput(
            {"pedal_codes": {"takeover": None, "finish": None, "resume": None}}
        )


def test_reset_reconnects_once_and_rechecks_released_pedals(monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    source = gello.GelloInput.__new__(gello.GelloInput)
    source.reader = NS(close=Mock())
    old = source.reader
    source.pedals = NS(neutral=Mock())
    source.sample = Mock(side_effect=[RuntimeError("bus stale"), (None, 0)])
    source._connect = Mock()
    source.reset()
    old.close.assert_called_once()
    source._connect.assert_called_once()
    assert source.pedals.neutral.call_count == 2
    assert source.sample.call_count == 2


def test_reset_does_not_retry_continuing_communication_failure():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    source = gello.GelloInput.__new__(gello.GelloInput)
    source.reader = NS(close=Mock())
    source.pedals = NS(neutral=Mock())
    source.sample = Mock(side_effect=RuntimeError("bus stale"))
    source._connect = Mock(side_effect=TimeoutError("not stable"))
    with pytest.raises(TimeoutError, match="not stable"):
        source.reset()
    source._connect.assert_called_once()


def test_running_poll_never_reconnects_on_stale_input():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    source = gello.GelloInput.__new__(gello.GelloInput)
    source.keys = {"takeover": 30, "finish": 48, "resume": 46}
    source.pedals = NS(poll=lambda: [], down=set())
    source.sample = Mock(side_effect=RuntimeError("bus stale"))
    source._connect = Mock()
    with pytest.raises(RuntimeError, match="bus stale"):
        source.poll()
    source._connect.assert_not_called()


@pytest.mark.parametrize("healthy", [True, False])
def test_connect_requires_sustained_fresh_input_with_bounded_wait(
    tmp_path, monkeypatch, healthy
):
    from types import SimpleNamespace as NS

    clock = [0.0]
    monkeypatch.setattr(gello.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        gello.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    cfg = NS(ready_timeout=0.5, stale_timeout=0.25, left=NS(expected_serial="fake"))
    reader = NS(
        snapshot=lambda: (
            [0.0] * 7,
            clock[0],
            None if healthy else "COMM_RX_TIMEOUT",
            1,
        )
    )
    monkeypatch.setattr(gello, "load_reader", lambda *args: (reader, cfg))
    path = tmp_path / "config.yaml"
    path.write_text("fake")
    source = gello.GelloInput.__new__(gello.GelloInput)
    source.settings = {"repository": "fake", "gello_config": str(path)}
    source.keys = {"takeover": 30, "finish": 48, "resume": 46}
    if healthy:
        source._connect()
        assert 0.3 <= clock[0] < 0.5
        assert source.identity["gello_serial"] == "fake"
    else:
        with pytest.raises(TimeoutError, match="COMM_RX_TIMEOUT"):
            source._connect()
        assert 0.5 <= clock[0] < 0.55
