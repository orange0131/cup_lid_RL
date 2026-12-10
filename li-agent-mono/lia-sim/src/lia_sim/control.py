"""Scene lifecycle through standard ROS simulation_interfaces services."""

import math
import time
import uuid
from contextlib import nullcontext


class SceneControl:
    """Independent scene control connection; never sends robot actions."""

    def __init__(self, timeout_s=30.0, *, dispatch_guard=nullcontext):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.timeout_s = timeout_s
        self._dispatch_guard = dispatch_guard
        self.context = self.node = self.executor = None
        self.clients = {}
        self._clock_time_ns = None
        self._clock_epoch = 0

    def __enter__(self):
        if self.node is not None:
            return self
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock

        self.context = Context()
        try:
            rclpy.init(args=[], context=self.context)
            self.node = Node("lia_scene_" + uuid.uuid4().hex, context=self.context)
            self.node.create_subscription(
                Clock, "/clock", self._receive_clock, qos_profile_sensor_data
            )
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *args):
        self.close()

    def _call(self, kind, name, request):
        if self.node is None:
            raise RuntimeError("connect SceneControl using 'with control:'")
        if name not in self.clients:
            self.clients[name] = self.node.create_client(kind, name)
        client = self.clients[name]
        deadline = time.monotonic() + self.timeout_s
        while True:
            with self._dispatch_guard():
                pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Simulator service unavailable: {name}")
            if client.wait_for_service(timeout_sec=min(0.05, remaining)):
                break
        with self._dispatch_guard():
            future = client.call_async(request)
        try:
            while not future.done() and time.monotonic() < deadline:
                with self._dispatch_guard():
                    pass
                self.executor.spin_once(
                    timeout_sec=min(0.05, max(0, deadline - time.monotonic()))
                )
            if not future.done():
                raise TimeoutError(f"Simulator response timed out: {name}")
        except BaseException:
            future.cancel()
            client.remove_pending_request(future)
            raise
        response = future.result()
        if hasattr(response.result, "successful"):
            if not response.result.successful:
                raise RuntimeError(f"{name}: {response.result.reason}")
        elif response.result.result != response.result.RESULT_OK:
            raise RuntimeError(f"{name}: {response.result.error_message}")
        return response

    def reset(self):
        from simulation_interfaces.srv import ResetSimulation

        return self._call(
            ResetSimulation,
            "/reset_simulation",
            ResetSimulation.Request(scope=ResetSimulation.Request.SCOPE_ALL),
        )

    def _receive_clock(self, message):
        stamp = message.clock.sec * 10**9 + message.clock.nanosec
        if self._clock_time_ns is not None and stamp < self._clock_time_ns - 50_000_000:
            self._clock_epoch += 1
            self._clock_time_ns = stamp
        elif self._clock_time_ns is None or stamp > self._clock_time_ns:
            self._clock_time_ns = stamp

    def reset_and_wait(self, *, clock_before_ns):
        """Wait for this simulator's clock restart after its asynchronous reset ACK.

        The caller stops/closes its robot before this call. The 50-ms clock
        ingress budget is the same as the body state clock budget; in-flight
        pre-reset clock messages cannot establish a new epoch. Device feedback
        readiness must still be checked before using the robot again.
        """
        if type(clock_before_ns) is not int or clock_before_ns <= 50_000_000:
            raise ValueError(
                "reset readiness requires an established positive simulator clock"
            )
        self._clock_time_ns = clock_before_ns
        epoch = self._clock_epoch
        deadline = time.monotonic() + self.timeout_s
        response = self.reset()
        while self._clock_epoch == epoch:
            with self._dispatch_guard():
                pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "Simulator reset did not restart its source clock before wall deadline"
                )
            self.executor.spin_once(timeout_sec=min(0.05, remaining))
        return response

    def set_state(self, state):
        from simulation_interfaces.msg import SimulationState
        from simulation_interfaces.srv import SetSimulationState

        if state not in (
            SimulationState.STATE_PLAYING,
            SimulationState.STATE_PAUSED,
            SimulationState.STATE_STOPPED,
        ):
            raise ValueError("Unknown simulation state")
        return self._call(
            SetSimulationState,
            "/set_simulation_state",
            SetSimulationState.Request(state=SimulationState(state=state)),
        )

    def step(self, steps=2):
        from simulation_interfaces.srv import StepSimulation

        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or not 0 < steps < 2**64
        ):
            raise ValueError("steps must be a positive uint64")
        return self._call(
            StepSimulation, "/step_simulation", StepSimulation.Request(steps=steps)
        )

    def entity_state(self, entity):
        from simulation_interfaces.srv import GetEntityState

        if not isinstance(entity, str) or not entity.strip():
            raise ValueError("entity must be a nonempty USD prim path")
        return self._call(
            GetEntityState, "/get_entity_state", GetEntityState.Request(entity=entity)
        ).state

    def set_seed(self, seed):
        from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
        from rcl_interfaces.srv import SetParametersAtomically

        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        request = SetParametersAtomically.Request(
            parameters=[
                Parameter(
                    name="seed",
                    value=ParameterValue(
                        type=ParameterType.PARAMETER_INTEGER, integer_value=seed
                    ),
                )
            ]
        )
        self._call(
            SetParametersAtomically, "/lia_sim/set_parameters_atomically", request
        )

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()
            self.executor = None
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        self.clients.clear()
        self._clock_time_ns = None
        if self.context is not None and self.context.ok():
            self.context.shutdown()
