"""Activate standard controllers without blocking the simulation loop."""

import time

from controller_manager_msgs.srv import (
    ConfigureController,
    LoadController,
    SwitchController,
)


class Activation:
    def __init__(self, node, controllers, *, namespace="", timeout_s=60.0):
        self.node = node
        self.controllers = tuple(controllers)
        self.timeout_s = timeout_s
        self.clients = {
            kind: node.create_client(kind, namespace + "/controller_manager/" + name)
            for kind, name in [
                (LoadController, "load_controller"),
                (ConfigureController, "configure_controller"),
                (SwitchController, "switch_controller"),
            ]
        }
        self.restart()

    def restart(self):
        self.pending = None
        self.operations = []
        self.ready = False
        for name in self.controllers:
            self.operations.extend(
                [
                    (LoadController, LoadController.Request(name=name)),
                    (ConfigureController, ConfigureController.Request(name=name)),
                ]
            )
        self.operations.append(
            (
                SwitchController,
                SwitchController.Request(
                    activate_controllers=list(self.controllers),
                    strictness=SwitchController.Request.STRICT,
                ),
            )
        )
        self.deadline = time.monotonic() + self.timeout_s

    def poll(self):
        if self.ready:
            return
        if time.monotonic() > self.deadline:
            raise RuntimeError("Controller activation timed out")
        if self.pending is not None:
            if not self.pending.done():
                return
            response = self.pending.result()
            if response is None or not response.ok:
                raise RuntimeError(f"Controller activation failed: {response}")
            self.pending = None
        if not self.operations:
            self.ready = True
            print("DEPLOYMENT READY: controllers active", flush=True)
            return
        kind, request = self.operations[0]
        if self.clients[kind].service_is_ready():
            self.operations.pop(0)
            self.pending = self.clients[kind].call_async(request)
