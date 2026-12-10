import uuid
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from lia_robots.core.embodiment import Chain, Model
from lia_robots.core.motion import MotionLimits
from lia_robots.robots.mock import MockEmbodiment


@pytest.fixture(params=["pyroki", "moveit"])
def backend(request):
    original = MockEmbodiment().model
    model = Model(
        original.urdf.replace(
            "</robot>",
            """
      <link name="finger_link"/>
      <joint name="finger" type="revolute">
        <parent link="tcp"/><child link="finger_link"/><axis xyz="0 1 0"/>
        <limit lower="0" upper="1" velocity="1" effort="1"/>
      </joint></robot>""",
        ),
        (Chain("arm", "base", "tcp", ("a", "b"), ("shoulder", "elbow")),),
    )
    if request.param == "pyroki":
        pytest.importorskip("pyroki")
        from lia_robots.planning.pyroki import Pyroki

        yield lambda **kwargs: Pyroki(model, **kwargs), None
    else:
        pytest.importorskip("rclpy")
        from lia_robots.core.ros import Ros
        from lia_robots.planning.moveit import MoveIt
        from test_moveit_backend import Services

        prefix = "/bounds_" + uuid.uuid4().hex[:8]
        with (
            Ros(prefix[1:] + "_server") as server,
            Ros(prefix[1:] + "_client") as client,
        ):
            services = Services(server, model, prefix)
            yield (
                lambda **kwargs: MoveIt(
                    model,
                    client,
                    namespace=prefix,
                    move_group=server.node.get_fully_qualified_name(),
                    timeout_s=2.0,
                    **kwargs,
                ),
                services,
            )


def test_corrected_start_is_reported_without_changing_measurement_or_group(backend):
    create, services = backend
    solver = create(start_state_tolerance={"shoulder": 0.001, "finger": 1e-6})
    start = {"shoulder": 2.5005, "elbow": -0.2, "finger": -2.75e-10}
    original = start.copy()
    trajectory = solver.plan("arm", start, [0.4, -0.7], limits=MotionLimits(0.5, 0.8))
    assert start == original
    assert trajectory.joints == ("a", "b")
    np.testing.assert_array_equal(trajectory.positions[0], [2.5, -0.2])
    changes = {change.joint: change for change in trajectory.start_adjustments}
    assert set(changes) == {"shoulder", "finger"}
    assert changes["finger"].measured == start["finger"]
    assert changes["finger"].corrected == 0
    with pytest.raises(FrozenInstanceError):
        changes["finger"].corrected = 1
    if services:
        sent = services.calls[-1].motion_plan_request.start_state.joint_state
        assert dict(zip(sent.name, sent.position)) == {
            "shoulder": 2.5,
            "elbow": -0.2,
            "finger": 0.0,
        }


@pytest.mark.parametrize(
    "start,tolerance",
    [
        ({"shoulder": 2.5005, "elbow": 0.0, "finger": 0.0}, 0.0),
        ({"shoulder": 0.0, "elbow": 0.0, "finger": -1e-4}, 1e-6),
        ({"shoulder": 0.0, "elbow": -2.5005, "finger": 0.0}, {"shoulder": 0.001}),
        ({"shoulder": 0.0, "elbow": 0.0, "finger": np.nan}, 0.001),
        ({"shoulder": 0.0, "elbow": 0.0, "finger": np.inf}, 0.001),
    ],
)
def test_invalid_start_still_fails_before_planning(backend, start, tolerance):
    create, services = backend
    solver = create(start_state_tolerance=tolerance)
    with pytest.raises(ValueError, match="shoulder|elbow|finger"):
        solver.plan("arm", start, [0.4, -0.7], limits=MotionLimits(0.5, 0.8))
    if services:
        assert not services.calls


@pytest.mark.parametrize(
    "tolerance", [-1.0, np.nan, np.inf, {"finger": -1.0}, {"typo": 0.01}]
)
def test_bad_configuration_fails_at_construction(backend, tolerance):
    create, _ = backend
    with pytest.raises(ValueError):
        create(start_state_tolerance=tolerance)


def test_tolerance_does_not_relax_goal_limits_and_does_not_leak_between_calls(backend):
    create, _ = backend
    solver = create(start_state_tolerance=0.001)
    start = {"shoulder": -2.5005, "elbow": 0.0, "finger": 0.0}
    with pytest.raises(ValueError):
        solver.plan("arm", start, [2.5005, 0.0], limits=MotionLimits(1.0, 1.0))
    corrected = solver.plan("arm", start, [0.0, 0.0], limits=MotionLimits(1.0, 1.0))
    assert corrected.start_adjustments[0].corrected == -2.5
    start["shoulder"] = 0.0
    normal = solver.plan("arm", start, [0.0, 0.0], limits=MotionLimits(1.0, 1.0))
    assert normal.start_adjustments == ()
