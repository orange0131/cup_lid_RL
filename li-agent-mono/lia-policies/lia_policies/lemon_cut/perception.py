"""Optional ROS perception adapter; task geometry stays in planning."""

from contextlib import ExitStack, contextmanager
import math
from threading import Event, Thread
import time
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from .planning import resolve_targets
from .policy import PolicyCancelled


class Perception:
    def __init__(
        self,
        *,
        clock,
        use_sim_time=False,
        cancelled=None,
        on_event=None,
        timeout_s=10.0,
        inference_timeout_s=300.0,
        max_capture_age_s=2.0,
    ):
        from rclpy import init
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from tf2_ros import Buffer, TransformListener

        if any(
            not math.isfinite(v) or v <= 0
            for v in (timeout_s, inference_timeout_s, max_capture_age_s)
        ):
            raise ValueError("perception deadlines must be finite and positive")
        self.clock, self.on_event = clock, on_event
        self.cancelled = cancelled if cancelled is not None else Event()
        self.timeout_s, self.inference_timeout_s, self.max_capture_age_s = (
            timeout_s,
            inference_timeout_s,
            max_capture_age_s,
        )
        self.goals, self.clients = [], []
        self.context = Context()
        self.node = self.executor = self.thread = None
        try:
            init(context=self.context)
            self.node = Node(
                "lemon_perception_" + uuid.uuid4().hex,
                context=self.context,
                parameter_overrides=[Parameter("use_sim_time", value=use_sim_time)],
            )
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self.node)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.thread = Thread(target=self.executor.spin, daemon=True)
            self.thread.start()
        except BaseException:
            self._close_resources()
            raise

    def resolve(self, config, observed):
        request_id = uuid.uuid4().hex
        with self._operation("perception", request_id, clock_id=self.clock.id):
            return self._resolve(config, observed, request_id)

    @contextmanager
    def _operation(self, kind, operation_id, **details):
        started = time.monotonic()

        def emit(suffix, **values):
            if self.on_event is not None:
                self.on_event(
                    dict(
                        event=kind + "_" + suffix,
                        operation_id=operation_id,
                        **details,
                        **values,
                    )
                )

        emit("started")
        try:
            yield
        except Exception as error:
            emit(
                "failed", duration_seconds=time.monotonic() - started, error=str(error)
            )
            raise
        else:
            emit("completed", duration_seconds=time.monotonic() - started)

    def _resolve(self, config, observed, request_id):
        from lia_interfaces.action import SegmentByText, EstimateObjectPose
        from rclpy.duration import Duration
        from rclpy.time import Time

        with self._operation(
            "segment", request_id + ":segment", parent_operation_id=request_id
        ):
            segment = self._action(
                SegmentByText,
                config["perception"]["segment_action"],
                SegmentByText.Goal(
                    command_id=request_id + ":segment", prompt="lemon", confidence=0.5
                ),
                self.inference_timeout_s,
            )
        mask = segment.segmentation_mask
        capture = _stamp_ns(mask.header.stamp)
        if capture <= 0 or not mask.width or not mask.height:
            raise ValueError("SAM3 returned no timestamped segmentation mask")
        with self._operation(
            "pose",
            request_id + ":pose",
            parent_operation_id=request_id,
            capture_ns=capture,
        ):
            result = self._action(
                EstimateObjectPose,
                config["perception"]["estimate_action"],
                EstimateObjectPose.Goal(
                    command_id=request_id + ":pose",
                    segmentation_mask=mask,
                    detection=segment.detection,
                    target_frame=config["lemon"]["pose_estimation_frame"],
                    timeout_sec=float(self.timeout_s),
                ),
                self.timeout_s * 2,
            )
        detections = result.detections.detections
        if (
            len(detections) != 1
            or not detections[0].results
            or not result.valid_depth_points
        ):
            raise ValueError("pose estimation requires one detection with valid depth")
        detection = detections[0]
        stamp = detection.header.stamp
        if _stamp_ns(stamp) != capture:
            raise ValueError("pose estimate and segmentation capture timestamps differ")
        if (
            self.clock.id != observed.extra.get("clock_id")
            or not 0 <= (self.clock.now_ns() - capture) / 1e9 <= self.max_capture_age_s
        ):
            raise ValueError("perception capture is stale or on another source clock")
        best = max(detection.results, key=lambda item: item.hypothesis.score)
        position = best.pose.pose.position
        center = (position.x, position.y, position.z)
        if not np.isfinite(center).all():
            raise ValueError("pose estimator returned nonfinite center")
        transforms = {}

        def lookup(output, source):
            with self._operation(
                "transform",
                request_id + ":tf:" + output + ":" + source,
                parent_operation_id=request_id,
                capture_ns=capture,
                output=output,
                source=source,
            ):
                transform = self.buffer.lookup_transform(
                    output,
                    source,
                    Time.from_msg(stamp),
                    timeout=Duration(seconds=self.timeout_s),
                ).transform
            p, q = transform.translation, transform.rotation
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_quat((q.x, q.y, q.z, q.w)).as_matrix()
            pose[:3, 3] = p.x, p.y, p.z
            transforms[output + "<-" + source] = pose.tolist()
            return pose

        targets = resolve_targets(config, center, detection.header.frame_id, lookup)
        if self.on_event is not None:
            self.on_event(
                dict(
                    event="perception_resolved",
                    operation_id=request_id,
                    capture_ns=capture,
                    mask_pixels=int(result.mask_pixels),
                    valid_depth_points=int(result.valid_depth_points),
                    detected_center=center,
                    detected_frame=detection.header.frame_id,
                    transforms=transforms,
                    targets={name: pose.tolist() for name, pose in targets.items()},
                )
            )
        return targets

    def _wait(self, future, timeout, *, cancelling=False):
        deadline = time.monotonic() + timeout
        while not future.done():
            if not cancelling and self.cancelled.is_set():
                raise PolicyCancelled("perception cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError("perception service deadline exceeded")
            time.sleep(0.01)
        return future.result()

    def _action(self, kind, name, goal, timeout):
        from rclpy.action import ActionClient
        from unique_identifier_msgs.msg import UUID

        client = ActionClient(self.node, kind, name)
        self.clients.append(client)
        deadline = time.monotonic() + self.timeout_s
        while not client.wait_for_server(timeout_sec=0.1):
            if self.cancelled.is_set():
                raise PolicyCancelled("perception cancelled")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"perception action unavailable: {name}")
        goal_id = UUID(uuid=list(uuid.uuid4().bytes))
        accepted = client.send_goal_async(goal, goal_uuid=goal_id)
        record = dict(
            accepted=accepted,
            handle=None,
            result=None,
            kind=kind,
            name=name,
            goal_id=goal_id,
        )
        self.goals.append(record)
        handle = self._wait(accepted, self.timeout_s)
        record["handle"] = handle
        if not handle.accepted:
            raise RuntimeError(f"perception action rejected: {name}")
        result = record["result"] = handle.get_result_async()
        response = self._wait(result, timeout)
        if response.status != 4 or not response.result.success:
            raise RuntimeError(
                f"{name}: status={response.status}, {response.result.message}"
            )
        return response.result

    def _cancel_goals(self):
        for record in self.goals:
            if record.get("terminal"):
                continue
            handle = record["handle"]
            if handle is None and record["accepted"].done():
                try:
                    handle = record["accepted"].result()
                except Exception:
                    pass
            if handle is None:
                self._cancel_unacknowledged(record)
            elif handle.accepted:
                record["handle"] = handle
                result = record["result"]
                if result is None:
                    result = record["result"] = handle.get_result_async()
                if not result.done():
                    self._wait(
                        handle.cancel_goal_async(), self.timeout_s, cancelling=True
                    )
                    self._wait(result, self.timeout_s, cancelling=True)
                record["terminal"] = True

    def close(self):
        try:
            self._cancel_goals()
        finally:
            self._close_resources()

    def _stop_executor(self):
        try:
            self.executor.shutdown(timeout_sec=self.timeout_s)
        finally:
            if self.thread is not None and self.thread.ident is not None:
                self.thread.join(timeout=self.timeout_s)
                if self.thread.is_alive():
                    self.context.try_shutdown()
                    self.thread.join(timeout=self.timeout_s)
                    if self.thread.is_alive():
                        raise TimeoutError("perception executor did not stop")

    def _close_resources(self):
        with ExitStack() as cleanup:
            cleanup.callback(self.context.try_shutdown)
            if self.node is not None:
                cleanup.callback(self.node.destroy_node)
            for client in self.clients:
                cleanup.callback(client.destroy)
            if self.executor is not None:
                cleanup.callback(self._stop_executor)

    def _cancel_unacknowledged(self, record):
        from action_msgs.srv import CancelGoal

        cancel = self.node.create_client(
            CancelGoal, record["name"] + "/_action/cancel_goal"
        )
        result_type = record["kind"].Impl.GetResultService
        result = self.node.create_client(
            result_type, record["name"] + "/_action/get_result"
        )
        try:
            for client in (cancel, result):
                if not client.wait_for_service(timeout_sec=self.timeout_s):
                    raise TimeoutError(
                        "cannot establish terminal perception outcome after lost acknowledgement"
                    )
            request = CancelGoal.Request()
            request.goal_info.goal_id = record["goal_id"]
            self._wait(cancel.call_async(request), self.timeout_s, cancelling=True)
            response = self._wait(
                result.call_async(result_type.Request(goal_id=record["goal_id"])),
                self.timeout_s,
                cancelling=True,
            )
            if response.status not in (4, 5, 6):
                raise RuntimeError("perception goal terminal state remains unknown")
            record["terminal"] = True
        finally:
            self.node.destroy_client(cancel)
            self.node.destroy_client(result)


def _stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec
