"""Offline left Wave startup tests using the installed driver with a fake transport."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(os.environ["SHARPA_ROS_PROJECT"]) / "src"))
    from litchi_hardware.core.errors import CommandRejectedError
    from litchi_hardware.hardware.sharpa import SharpaConfig, SharpaSdkHand

    from dual import sharpa_settings

    monkeypatch.setattr(sharpa_settings, "time", Mock())
    hand = sharpa_settings.LeftWaveHand(SharpaConfig(name="left", serial="L"))
    hand._wave = Mock()
    return SimpleNamespace(
        hand=hand, wave=hand._wave, error=CommandRejectedError, base=SharpaSdkHand
    )


OK = SimpleNamespace(code=0)
FAIL = SimpleNamespace(code=1, message="get_parameter failed for joint_speed_coeff")


def test_speed_read_recovers_on_same_handle(sdk):
    sdk.wave.get_speed_coeff.side_effect = [(FAIL, 0), (OK, 0.4), (OK, 0.4)]
    assert sdk.hand._read_setting("get_speed_coeff") == 0.4
    assert sdk.wave.get_speed_coeff.call_count == 3
    sdk.wave.set_speed_coeff.assert_not_called()
    sdk.wave.set_enable_state.assert_not_called()


def test_exhausted_retry_stops(sdk):
    sdk.wave.get_speed_coeff.return_value = (FAIL, 0.3)
    with pytest.raises(sdk.error, match="get_parameter failed"):
        sdk.hand._read_setting("get_speed_coeff")
    assert sdk.wave.get_speed_coeff.call_count == 4


@pytest.mark.parametrize("a,b", [(0.3, 0.5), (-0.1, -0.1), (float("nan"), 0.3)])
def test_bad_coeff_stops(sdk, a, b):
    sdk.wave.get_current_coeff.side_effect = [(OK, a), (OK, b)]
    with pytest.raises(sdk.error, match="inconsistent"):
        sdk.hand._read_setting("get_current_coeff")


def test_enable_and_other_errors_not_retried(sdk):
    sdk.wave.get_enable_state.return_value = (FAIL, True)
    sdk.wave.get_control_mode.return_value = (SimpleNamespace(code=2, message="denied"), None)
    for getter in ("get_control_mode", "get_enable_state"):
        with pytest.raises(sdk.error):
            sdk.hand._read_setting(getter)
        getattr(sdk.wave, getter).assert_called_once()


def test_write_verification_failure_propagates(sdk):
    sdk.wave.get_speed_coeff.side_effect = [(OK, 0.4), (OK, 0.4), (FAIL, 0.3)]
    speed = sdk.hand._read_setting("get_speed_coeff")
    sdk.wave.set_speed_coeff.return_value = OK
    with pytest.raises(sdk.error, match="get_parameter failed"):
        sdk.hand._ensure_coefficient("speed", speed, 0.3)
    sdk.wave.set_speed_coeff.assert_called_once_with(0.3)
    assert sdk.wave.get_speed_coeff.call_count == 3


def test_factory_selects_left_only_on_each_attempt(sdk, monkeypatch):
    from deploy.fr3_sharpa_runtime import sdk_direct, wave_se

    monkeypatch.setenv("SHARPA_WAVE_SE_SDK", "fake")
    monkeypatch.setattr(wave_se, "prepare_sdk", lambda root: "fake")
    monkeypatch.setattr(sdk.base, "connect", lambda self: None)
    executor = sdk_direct.SharpaSdkDirectExecutor(
        sdk_direct.DirectSdkConfig(left_serial="L", right_serial="R")
    )
    for _ in range(2):
        executor.connect()
        assert type(executor.left) is type(sdk.hand)
        assert type(executor.right) is sdk.base
        assert executor.left.config.serial == "L"
        assert executor.right.config.serial == "R"
