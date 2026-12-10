from types import SimpleNamespace as NS

import numpy as np
import pytest

from lia_robots.teleop import gello_sharpa as module


@pytest.fixture
def inputs(monkeypatch):
    clock, closed = NS(now=0.0), []
    arm = NS(
        config=NS(ready_timeout=0.04),
        identity={},
        close=lambda: closed.append("arm"),
    )
    ros = NS(
        node=NS(create_subscription=lambda *args: None),
        close=lambda: closed.append("ros"),
    )
    monkeypatch.setattr(module, "GelloInput", lambda _: arm)
    monkeypatch.setattr(module, "Ros", lambda _: ros)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        module.time, "sleep", lambda dt: setattr(clock, "now", clock.now + dt)
    )
    return clock, closed


def test_waits_for_first_glove_frame_before_returning(inputs, monkeypatch):
    clock, closed = inputs

    def sample(self):
        if clock.now < 0.02:
            raise RuntimeError("no retargeted Sharpa glove input")
        return np.zeros(22), 1

    monkeypatch.setattr(module.GelloSharpaInput, "hand_sample", sample)
    source = module.GelloSharpaInput({})
    assert clock.now == 0.02
    assert closed == []
    source.close()
    assert closed == ["arm", "ros"]


@pytest.mark.parametrize("fault", ["missing", "malformed"])
def test_unready_glove_releases_inputs_before_hardware_can_open(
    inputs, monkeypatch, fault
):
    clock, closed = inputs
    error = RuntimeError("no glove") if fault == "missing" else ValueError("bad names")

    def sample(self):
        raise error

    monkeypatch.setattr(module.GelloSharpaInput, "hand_sample", sample)
    expected = TimeoutError if fault == "missing" else ValueError
    with pytest.raises(expected):
        module.GelloSharpaInput({})
    assert clock.now == (0.04 if fault == "missing" else 0)
    assert closed == ["arm", "ros"]
