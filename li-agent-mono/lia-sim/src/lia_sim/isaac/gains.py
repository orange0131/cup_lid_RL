"""Expose physical angular drive gains without interpreting policy behavior."""

import math
import struct

from rcl_interfaces.msg import SetParametersResult
from rclpy.parameter import Parameter


_PREFIX = "joint_gains."
_FIELDS = {"stiffness": "kp", "damping": "kd"}


def _usd_value(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("gain must be a finite nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("gain must be a finite nonnegative number")
    # Match scene.py: USD angular force drives use degrees, ROS uses radians.
    converted = value * math.pi / 180
    try:
        stored = struct.unpack("f", struct.pack("f", converted))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError("gain exceeds USD float range") from error
    if not math.isfinite(stored) or (value != 0 and stored == 0):
        raise ValueError("gain is not representable as a USD float")
    return converted


def _matches(actual, expected):
    return (
        isinstance(actual, (int, float))
        and math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=1e-7, abs_tol=0)
    )


class DriveGains:
    """Bind config joint gains to an existing Node spun on the Kit main thread.

    Each config row contains name, kp (Nm/rad), and kd (Nm s/rad). The scene
    must already have matching angular drives. Call set_parameters_atomically
    with a gain-only batch; unrelated-only batches pass through untouched.
    Humble runs callbacks newest first: register other rejecting validators
    after this object, so they run before USD writes. Existing callbacks must
    accept gain-only batches (as the standard TimeSource callback does).

    Nominal restoration is another explicit parameter batch. close() only
    unregisters the callback; it neither restores gains nor owns the Node.
    """

    def __init__(self, node, stage, joints_config):
        from pxr import UsdPhysics

        self._node = node
        self._attributes = {}
        self._closed = False
        self._fault = None
        joints = {}
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joints.setdefault(prim.GetName(), []).append(prim)
        defaults = {}
        for item in joints_config:
            name = item["name"]
            if not isinstance(name, str) or not name or "." in name:
                raise ValueError(f"Invalid joint name: {name!r}")
            matches = joints.get(name, [])
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one revolute joint named {name}: {len(matches)}"
                )
            drive = UsdPhysics.DriveAPI(matches[0], "angular")
            if not drive:
                raise ValueError(f"Missing angular drive: {name}")
            for field, key in _FIELDS.items():
                parameter_name = f"{_PREFIX}{name}.{field}"
                if parameter_name in defaults:
                    raise ValueError(f"Duplicate configured joint: {name}")
                value = item[key]
                expected = _usd_value(value)
                attr = getattr(drive, f"Get{field.title()}Attr")()
                if not attr or not _matches(attr.Get(), expected):
                    raise ValueError(
                        f"USD drive does not match configured gain: {parameter_name}"
                    )
                self._attributes[parameter_name] = attr
                defaults[parameter_name] = float(value)
        if not defaults:
            raise ValueError("At least one configured joint is required")
        # Preflight every name before declaring anything on the borrowed Node.
        for name in defaults:
            if node.has_parameter(name):
                raise ValueError(f"Gain parameter already declared: {name}")
        declared = []
        try:
            for name, value in defaults.items():
                node.declare_parameter(name, value, ignore_override=True)
                declared.append(name)
            node.add_on_set_parameters_callback(self._set_parameters)
        except Exception:
            for name in reversed(declared):
                node.undeclare_parameter(name)
            raise

    def _set_parameters(self, parameters):
        gains = [
            p
            for p in parameters
            if p.name == "joint_gains" or p.name.startswith(_PREFIX)
        ]
        if not gains:
            return SetParametersResult(successful=True)
        if self._closed or self._fault:
            return SetParametersResult(
                successful=False, reason=self._fault or "DriveGains is closed"
            )
        if len(gains) != len(parameters):
            return SetParametersResult(
                successful=False, reason="Set gains separately from other parameters"
            )
        updates = {}
        try:
            for parameter in gains:
                if parameter.name not in self._attributes:
                    raise ValueError(f"Unknown gain parameter: {parameter.name}")
                if parameter.name in updates:
                    raise ValueError(f"Duplicate gain parameter: {parameter.name}")
                if parameter.type_ != Parameter.Type.DOUBLE:
                    raise ValueError(f"Gain parameter must be DOUBLE: {parameter.name}")
                updates[parameter.name] = _usd_value(parameter.value)
            # Read every snapshot before the first write, including the failing attr.
            previous = {name: self._attributes[name].Get() for name in updates}
            if any(
                not _matches(value, value) or value < 0 for value in previous.values()
            ):
                raise ValueError("Cannot snapshot invalid USD drive gains")
        except Exception as error:
            return SetParametersResult(successful=False, reason=str(error))

        attempted = []
        try:
            for name, value in updates.items():
                attr = self._attributes[name]
                attempted.append(name)
                if not attr.Set(value):
                    raise RuntimeError(f"USD attribute Set failed: {name}")
                if not _matches(attr.Get(), value):
                    raise RuntimeError(f"USD gain readback mismatch: {name}")
        except Exception as error:
            failures = []
            for name in reversed(attempted):
                attr = self._attributes[name]
                try:
                    if attr.Get() != previous[name]:
                        attr.Set(previous[name])
                    if attr.Get() != previous[name]:
                        raise RuntimeError("restored value differs")
                except Exception as rollback_error:
                    failures.append(f"{name}: {rollback_error}")
            reason = str(error)
            if failures:
                self._fault = "USD rollback failed; restart deployment: " + "; ".join(
                    failures
                )
                reason += "; " + self._fault
            return SetParametersResult(successful=False, reason=reason)
        return SetParametersResult(successful=True)

    def close(self):
        if not self._closed:
            self._node.remove_on_set_parameters_callback(self._set_parameters)
            self._closed = True
