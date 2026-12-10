from pathlib import Path

import pytest

from lia_workbench.agent.config import AgentConfig, RobotConfig


def test_config_requires_explicit_remote_security_and_finite_motion_bounds(tmp_path):
    robot = RobotConfig()
    local = AgentConfig(
        root=tmp_path, endpoint="unix:///tmp/robotd.sock", robots={"mock": robot}
    )
    assert local.host == "127.0.0.1"
    assert local.lease_s > local.rpc_timeout_s
    with pytest.raises(ValueError, match="HTTPS"):
        AgentConfig(
            root=tmp_path,
            endpoint="unix:///tmp/robotd.sock",
            robots={"mock": robot},
            host="0.0.0.0",
        )
    for field in ("velocity", "acceleration", "tolerance", "feedback_age_s"):
        with pytest.raises(ValueError):
            RobotConfig(**{field: float("nan")})
    with pytest.raises(ValueError):
        AgentConfig(root=tmp_path, endpoint="unix:///tmp/robotd.sock", robots={})
