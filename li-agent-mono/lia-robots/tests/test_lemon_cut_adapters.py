from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest
from rcl_interfaces.msg import ParameterType, ParameterValue, SetParametersResult

from lia_robots.robots.devices import G20_SLOTS, sharpa
from lia_robots.robots.franka_lsharpa_rg20 import HandPresets
from lia_robots.robots.gains import ControllerGains


def test_hand_presets_keep_units_and_omit_g20_reserved_slots():
    hands = HandPresets()
    codec = sharpa("left")
    values, tolerance = hands.resolve("sharpa_left", codec.joints, [0.1] * 22)
    assert values == dict.fromkeys(codec.joints, 0.1)
    assert tolerance == 0.01
    slots = list(range(20))
    values, tolerance = hands.resolve(
        "linker_right", [f"right_g20_channel_{i}" for i in range(20)], slots
    )
    assert values == {f"right_{name}": float(slots[i]) for i, name in G20_SLOTS}
    assert len(values) == 16 and tolerance == 1.0
    with pytest.raises(ValueError):
        hands.resolve("sharpa_left", codec.joints, [10.0] * 22)
    with pytest.raises(ValueError):
        hands.resolve(
            "linker_right",
            list(reversed([f"right_g20_channel_{i}" for i in range(20)])),
            slots,
        )


class Node:
    def __init__(self, values):
        self.values, self.writes = dict(values), []
        self.reject, self.bad_readback, self.timeout = False, False, False

    def create_client(self, kind, name):
        def call(request):
            future = Future()
            if self.timeout:
                return future
            if name.endswith("/get_parameters"):
                result = NS(
                    values=[
                        ParameterValue(
                            type=ParameterType.PARAMETER_DOUBLE,
                            double_value=self.values[n],
                        )
                        if n in self.values
                        else ParameterValue()
                        for n in request.names
                    ]
                )
            else:
                self.writes.append(request.parameters)
                if not self.reject and not self.bad_readback:
                    self.values.update(
                        {p.name: p.value.double_value for p in request.parameters}
                    )
                result = NS(
                    result=SetParametersResult(
                        successful=not self.reject, reason="rejected"
                    )
                )
            future.set_result(result)
            return future

        return NS(
            wait_for_service=lambda timeout_sec: True,
            call_async=call,
            remove_pending_request=lambda future: None,
        )


@pytest.mark.parametrize(
    "layout,key",
    [
        ("jtc", "gains.left_fr3v2_joint1.p"),
        ("isaac", "joint_gains.left_fr3v2_joint1.stiffness"),
    ],
)
def test_gain_profiles_validate_readonly_apply_and_restore(layout, key):
    nominal, cut = (
        {"gains.left_fr3v2_joint1.p": 600.0},
        {"gains.left_fr3v2_joint1.p": 900.0},
    )
    node, events = Node({key: 600.0}), []
    gains = ControllerGains(
        NS(node=node),
        "/controller",
        layout=layout,
        timeout_s=0.05,
        on_event=events.append,
    )
    gains.validate({"nominal": nominal, "cut_hold": cut})
    assert node.writes == []
    gains.apply(cut, nominal)
    assert node.values[key] == 900.0
    gains.restore()
    assert node.values[key] == 600.0
    gains.restore()
    assert len(node.writes) == 2
    assert [e["event"] for e in events] == ["gains_applied", "gains_restored"]


@pytest.mark.parametrize("fault", ["reject", "bad_readback", "timeout"])
def test_failed_gain_write_keeps_restoration_pending(fault):
    key = "gains.left_fr3v2_joint1.p"
    node = Node({key: 600.0})
    gains = ControllerGains(NS(node=node), "/controller", layout="jtc", timeout_s=0.01)
    gains.validate({"nominal": {key: 600.0}, "cut_hold": {key: 900.0}})
    setattr(node, fault, True)
    with pytest.raises((RuntimeError, TimeoutError)):
        gains.apply({key: 900.0}, {key: 600.0})
    setattr(node, fault, False)
    gains.restore()
    assert node.writes[-1][0].value.double_value == 600.0


def test_unsupported_gain_parameter_fails_without_writes():
    node = Node({})
    gains = ControllerGains(NS(node=node), "/controller", layout="jtc", timeout_s=0.01)
    with pytest.raises(ValueError, match="parameter"):
        gains.validate({"nominal": {"gains.left_fr3v2_joint1.p": 600.0}})
    assert node.writes == []


def test_gain_adapter_against_isolated_ros_parameter_server():
    import uuid
    from lia_robots.core.ros import Ros

    key = "joint_gains.left_fr3v2_joint1.stiffness"
    nominal, cut = (
        {"gains.left_fr3v2_joint1.p": 600.0},
        {"gains.left_fr3v2_joint1.p": 900.0},
    )
    with Ros("gain_test_" + uuid.uuid4().hex[:8]) as ros:
        ros.node.declare_parameter(key, 600.0)
        gains = ControllerGains(
            ros, ros.node.get_fully_qualified_name(), layout="isaac", timeout_s=2.0
        )
        gains.validate({"nominal": nominal, "cut_hold": cut})
        gains.apply(cut, nominal)
        assert ros.node.get_parameter(key).value == 900.0
        gains.restore()
        assert ros.node.get_parameter(key).value == 600.0
