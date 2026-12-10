"""Bound one-shot deployment service calls by wall time in a private ROS context."""

import math
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter


class RosClient:
    def __init__(self, name, timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.deadline = time.monotonic() + timeout
        self.context = Context()
        self.node = self.executor = None
        self.actions = []
        try:
            rclpy.init(context=self.context)
            self.node = Node(
                name,
                context=self.context,
                parameter_overrides=[Parameter("use_sim_time", value=True)],
            )
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
        except BaseException:
            self.close()
            raise

    def remaining(self):
        value = self.deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("Isaac planning deployment readiness timed out")
        if not self.context.ok():
            raise RuntimeError("Deployment ROS context stopped")
        return value

    def wait_service(self, kind, name):
        client = self.node.create_client(kind, name)
        try:
            if not client.wait_for_service(timeout_sec=self.remaining()):
                raise TimeoutError(f"Planning service unavailable: {name}")
        finally:
            self.node.destroy_client(client)

    def wait_action(self, kind, name):
        client = ActionClient(self.node, kind, name)
        self.actions.append(client)
        if not client.wait_for_server(timeout_sec=self.remaining()):
            raise TimeoutError(f"Planning action unavailable: {name}")

    def call(self, kind, name, request):
        client = self.node.create_client(kind, name)
        future = None
        try:
            if not client.wait_for_service(timeout_sec=self.remaining()):
                raise TimeoutError(f"Planning service unavailable: {name}")
            future = client.call_async(request)
            self.executor.spin_until_future_complete(
                future, timeout_sec=self.remaining()
            )
            if not future.done():
                raise TimeoutError(f"Planning service timed out: {name}")
            return future.result()
        finally:
            if future is not None and not future.done():
                client.remove_pending_request(future)
                future.cancel()
            self.node.destroy_client(client)

    def pause(self):
        self.executor.spin_once(timeout_sec=min(0.05, self.remaining()))

    def close(self):
        for client in self.actions:
            client.destroy()
        self.actions.clear()
        if self.executor is not None:
            self.executor.shutdown()
        if self.node is not None:
            self.node.destroy_node()
        if self.context.ok():
            self.context.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
