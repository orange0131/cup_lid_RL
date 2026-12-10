"""Explicit robot capability and deployment configuration."""

from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class RobotConfig:
    backend: str | None = "pyroki"
    velocity: float = 0.3
    acceleration: float = 0.6
    tolerance: float = 0.02
    joint_tolerances: dict[str, float] = field(default_factory=dict)
    feedback_age_s: float = 0.5
    stop_timeout_s: float = 3.0
    operation_timeout_s: float = 30.0
    plan_valid_s: float = 30.0
    prepare_effects: str = (
        "reset connects devices, holds position and may reset the configured scene"
    )
    groups: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self):
        for name in (
            "velocity",
            "acceleration",
            "tolerance",
            "feedback_age_s",
            "stop_timeout_s",
            "operation_timeout_s",
            "plan_valid_s",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.backend not in (None, "pyroki"):
            raise ValueError("supported compute backends: pyroki or null")
        if any(
            not name
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for name, value in self.joint_tolerances.items()
        ):
            raise ValueError(
                "joint_tolerances require named finite nonnegative device-unit values"
            )
        if not self.prepare_effects or any(
            not k or not v or len(v) != len(set(v)) for k, v in self.groups.items()
        ):
            raise ValueError(
                "declare preparation effects and nonempty distinct joint groups"
            )


@dataclass(frozen=True)
class AgentConfig:
    root: Path
    endpoint: str
    robots: dict[str, RobotConfig]
    host: str = "127.0.0.1"
    port: int = 8090
    public_url: str | None = None
    token_files: dict[str, str] = field(default_factory=dict)
    source_scopes: dict[str, list[dict]] = field(default_factory=dict)
    robotd_config: Path | None = None
    robotd_token_file: Path | None = None
    lease_s: float = 90.0
    rpc_timeout_s: float = 5.0
    startup_timeout_s: float = 120.0
    shutdown_timeout_s: float = 15.0
    max_image_bytes: int = 2 * 1024**2
    max_image_edge: int = 1024
    web_dir: Path | None = None

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root).expanduser().resolve())
        if not self.robots or any(
            not name or not isinstance(config, RobotConfig)
            for name, config in self.robots.items()
        ):
            raise ValueError("robots must explicitly allow named configurations")
        if urlparse(self.endpoint).scheme not in ("unix", "ws", "wss"):
            raise ValueError("endpoint must address robotd via unix/ws/wss")
        for name in (
            "lease_s",
            "rpc_timeout_s",
            "startup_timeout_s",
            "shutdown_timeout_s",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.lease_s <= self.rpc_timeout_s:
            raise ValueError("lease_s must exceed rpc_timeout_s")
        if type(self.port) is not int or not 0 <= self.port <= 65535:
            raise ValueError("invalid port")
        for name in ("max_image_bytes", "max_image_edge"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            if (
                not self.public_url
                or urlparse(self.public_url).scheme != "https"
                or not self.token_files
            ):
                raise ValueError(
                    "remote binding requires explicit HTTPS public_url and token_files behind a trusted TLS proxy"
                )
        if self.public_url:
            parsed = urlparse(self.public_url)
            if (
                parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.path not in ("", "/")
            ):
                raise ValueError("public_url must be an origin without credentials")

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        values = json.loads(path.read_text())
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown configuration: {sorted(unknown)}")
        values["robots"] = {
            name: RobotConfig(**value) for name, value in values["robots"].items()
        }
        for key in ("root", "robotd_config", "robotd_token_file", "web_dir"):
            if values.get(key) is not None:
                values[key] = (path.parent / values[key]).resolve()
        values["token_files"] = {
            name: str((path.parent / value).resolve())
            for name, value in values.get("token_files", {}).items()
        }
        return cls(**values)
