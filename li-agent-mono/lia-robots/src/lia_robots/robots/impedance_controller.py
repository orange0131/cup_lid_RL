"""Controller-manager lifecycle shared by single-arm impedance transports."""

import time

from inspect_robots.errors import SafetyAbort
from .parts import _wait


class ImpedanceController:
    def _call(self, service, verb, request):
        endpoint = self.namespace + "/controller_manager/" + verb
        client = self._ros.node.create_client(service, endpoint)
        try:
            if not client.wait_for_service(timeout_sec=3):
                raise TimeoutError(f"controller manager unavailable: {verb}")
            deadline = time.monotonic() + 4
            for attempt in range(2 if verb == "list_controllers" else 1):
                future = client.call_async(request)
                wait_until = (
                    min(deadline, time.monotonic() + 2)
                    if verb == "list_controllers" and attempt == 0
                    else deadline
                )
                try:
                    return _wait(future, wait_until)
                except TimeoutError as error:
                    if future.done():
                        return future.result()
                    client.remove_pending_request(future)
                    future.cancel()
                    if (
                        verb == "list_controllers"
                        and attempt == 0
                        and time.monotonic() < deadline
                    ):
                        continue
                    suffix = (
                        "read-only query did not return"
                        if verb == "list_controllers"
                        else "request outcome unknown; not retried"
                    )
                    raise TimeoutError(f"{endpoint} timed out: {suffix}") from error
        finally:
            self._ros.node.destroy_client(client)

    def _switch(self, activate, deactivate):
        from controller_manager_msgs.srv import SwitchController

        request = SwitchController.Request(
            activate_controllers=activate,
            deactivate_controllers=deactivate,
            strictness=SwitchController.Request.STRICT,
        )
        request.timeout.sec = 3
        if not self._call(SwitchController, "switch_controller", request).ok:
            raise RuntimeError("impedance controller switch was not confirmed")

    def prepare_controller(self, *, activate=True):
        from controller_manager_msgs.srv import (
            ConfigureController,
            ListControllers,
            LoadController,
        )

        controllers = self._call(
            ListControllers, "list_controllers", ListControllers.Request()
        ).controller
        states = {c.name: c.state for c in controllers}
        if self.previous_controller not in states:
            raise RuntimeError("the configured trajectory controller is missing")
        arm_interfaces = {name + "/effort" for name in self.codec.joints}
        for controller in controllers:
            if (
                controller.state == "active"
                and arm_interfaces.intersection(controller.claimed_interfaces)
                and controller.name not in (self.controller, self.previous_controller)
            ):
                raise SafetyAbort("another controller owns the left arm")
        if self.controller not in states:
            if not self._call(
                LoadController,
                "load_controller",
                LoadController.Request(name=self.controller),
            ).ok:
                raise RuntimeError(
                    "impedance controller missing; rebuild and restart expo-hardware"
                )
        if states.get(self.controller, "unconfigured") == "unconfigured":
            if not self._call(
                ConfigureController,
                "configure_controller",
                ConfigureController.Request(name=self.controller),
            ).ok:
                raise RuntimeError("impedance controller could not be configured")
        if not activate:
            if states.get(self.controller) == "active":
                raise SafetyAbort(
                    "impedance controller is already active; stop it before opening a new owner"
                )
            return
        if states.get(self.controller) != "active":
            deactivate = (
                [self.previous_controller]
                if states.get(self.previous_controller) == "active"
                else []
            )
            self._switch([self.controller], deactivate)
        self.switched = True

    def restore(self):
        if self.switched:
            self._switch([self.previous_controller], [self.controller])
            self.switched = False
