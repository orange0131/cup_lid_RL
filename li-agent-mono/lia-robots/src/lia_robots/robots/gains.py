"""Apply and restore joint gains through standard ROS parameter services."""

import math
from threading import Event


class ControllerGains:
    def __init__(self, ros, node, *, layout="jtc", timeout_s=5.0, on_event=None):
        from rcl_interfaces.srv import GetParameters, SetParametersAtomically

        if layout not in ("jtc", "isaac"):
            raise ValueError("gain layout must be jtc or isaac")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("gain timeout must be positive")
        self.layout, self.timeout_s, self.on_event = layout, timeout_s, on_event
        self._get_type, self._set_type = GetParameters, SetParametersAtomically
        self._get = ros.node.create_client(
            GetParameters, node.rstrip("/") + "/get_parameters"
        )
        self._set = ros.node.create_client(
            SetParametersAtomically, node.rstrip("/") + "/set_parameters_atomically"
        )
        self._restore = None

    def _parameters(self, values):
        parameters = {}
        for name, value in values.items():
            prefix, joint, field = name.split(".")
            if (
                prefix != "gains"
                or field not in ("p", "d")
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"invalid joint gain: {name}")
            if self.layout == "isaac":
                name = (
                    f"joint_gains.{joint}.{'stiffness' if field == 'p' else 'damping'}"
                )
            parameters[name] = float(value)
        return parameters

    def _call(self, client, request):
        if not client.wait_for_service(timeout_sec=self.timeout_s):
            raise TimeoutError("gain parameter service unavailable")
        future = client.call_async(request)
        done = Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(self.timeout_s):
            client.remove_pending_request(future)
            raise TimeoutError("gain parameter response timed out")
        return future.result()

    def _read(self, names):
        from rcl_interfaces.msg import ParameterType

        response = self._call(self._get, self._get_type.Request(names=list(names)))
        if len(response.values) != len(names) or any(
            value.type != ParameterType.PARAMETER_DOUBLE
            or not math.isfinite(value.double_value)
            or value.double_value < 0
            for value in response.values
        ):
            raise ValueError("controller lacks the required numeric gain parameters")
        return {
            name: value.double_value
            for name, value in zip(names, response.values, strict=True)
        }

    def validate(self, profiles):
        names = {}
        for values in profiles.values():
            names.update(self._parameters(values))
        self._read(names)

    def _write(self, values):
        from rclpy.parameter import Parameter

        parameters = self._parameters(values)
        request = self._set_type.Request(
            parameters=[
                Parameter(name, value=value).to_parameter_msg()
                for name, value in parameters.items()
            ]
        )
        result = self._call(self._set, request).result
        if not result.successful:
            raise RuntimeError(f"controller rejected gain update: {result.reason}")
        actual = self._read(parameters)
        if any(
            not math.isclose(actual[name], value, rel_tol=1e-7, abs_tol=1e-6)
            for name, value in parameters.items()
        ):
            raise RuntimeError("controller gain readback differs from requested values")

    def apply(self, values, restore):
        self._restore = dict(restore)
        self._write(values)
        if self.on_event is not None:
            self.on_event({"event": "gains_applied", "values": dict(values)})

    def restore(self):
        if self._restore is not None:
            values = self._restore
            self._write(values)
            self._restore = None
            if self.on_event is not None:
                self.on_event({"event": "gains_restored", "values": dict(values)})
