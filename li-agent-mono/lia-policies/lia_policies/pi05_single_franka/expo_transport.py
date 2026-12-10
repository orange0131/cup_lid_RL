"""Single-flight EXPO inference mailbox, separate from the local control loop."""

import threading
import time
import uuid
from collections import deque

import numpy as np


class ExpoInferenceMailbox:
    def __init__(self, metadata):
        self.metadata = metadata
        self.condition = threading.Condition()
        self.pending = self.result = None
        self.closed = False
        self.error = None
        self.rtc_enabled = metadata.get("rtc_guidance_protocol") == 1
        self.rtc_prefix_enabled = metadata.get("rtc_prefix_protocol") == 1
        self.fixed_prefix_steps = metadata.get("rtc_fixed_prefix_steps")
        if self.fixed_prefix_steps is not None and (
            not self.rtc_prefix_enabled
            or type(self.fixed_prefix_steps) is not int
            or self.fixed_prefix_steps != 10
        ):
            raise ValueError("fixed prefix must use Sharpa's trained 10 steps")
        self.action_dim = metadata.get("contract", {}).get("physical_action_dim", 7)
        self.context_provider = None
        self.durations = deque([metadata.get("rtc_inference_budget_s", 0.3)], maxlen=10)

    @property
    def inference_budget_s(self):
        with self.condition:
            return max(self.durations) + 0.05

    def infer_with_context(self, observation, receipt):
        context = None
        if self.rtc_enabled:
            if self.context_provider is None:
                raise RuntimeError("RTC reference provider is missing")
            context = self.context_provider(receipt, self.inference_budget_s)
            if self.rtc_prefix_enabled:
                context = {
                    **context,
                    "source_state_time_s": receipt["source_state_time_s"],
                    **(
                        dict(
                            source_image_time_s=min(
                                receipt["source_image_times_s"].values()
                            )
                        )
                        if receipt.get("source_image_times_s")
                        else {}
                    ),
                }
                length = context["delay_steps"] if context["has_previous"] else 0
                if type(length) is not int or not 0 <= length <= 10:
                    raise ValueError(
                        "required committed prefix exceeds Sharpa's trained 10-step range"
                    )
                receipt["rtc_prefix_request"] = dict(context)
        return self._infer(observation, context)

    def get_server_metadata(self):
        return self.metadata

    def reset(self):
        if self.closed or self.pending is not None:
            raise RuntimeError("inference mailbox is not idle")

    def infer(self, observation):
        if self.rtc_enabled:
            raise RuntimeError("RTC inference requires source timestamps")
        return self._infer(observation, None)

    def _infer(self, observation, context):
        started = time.monotonic()
        with self.condition:
            if self.closed or self.pending is not None:
                raise RuntimeError("inference mailbox closed or already in flight")
            self.pending = {"request_id": uuid.uuid4().hex, "observation": observation}
            if context is not None:
                self.pending["rtc_context"] = context
            self.result = None
            self.condition.notify_all()
            while self.result is None and not self.closed:
                self.condition.wait()
            if self.error is not None:
                raise RuntimeError(
                    "EXPO inference stream failed: " + str(self.error)
                ) from self.error
            if self.closed:
                raise RuntimeError("EXPO inference cancelled")
            result = self.result
            self.pending = self.result = None
            self.durations.append(time.monotonic() - started)
            return result

    def poll(self):
        with self.condition:
            return self.pending if self.result is None and not self.closed else None

    def deliver(self, request_id, actions, rtc_guidance=None):
        with self.condition:
            if self.closed:
                return False
            if (
                self.pending is None
                or self.pending["request_id"] != request_id
                or self.result is not None
            ):
                raise ValueError("unexpected or duplicate EXPO inference response")
            actions = np.asarray(actions, dtype=np.float32)
            if actions.shape != (50, self.action_dim) or not np.isfinite(actions).all():
                raise ValueError(
                    "EXPO must return 50 finite absolute targets in contracted joint order"
                )
            self.result = {"actions": actions.copy()}
            if self.rtc_enabled:
                context = self.pending["rtc_context"]
                if (
                    not isinstance(rtc_guidance, dict)
                    or rtc_guidance.get("protocol") != 1
                    or rtc_guidance.get("algorithm")
                    != (
                        "trained_clean_prefix"
                        if self.rtc_prefix_enabled
                        else "original_rtc_vjp_soft_mask"
                    )
                    or rtc_guidance.get("guided") != context["has_previous"]
                    or (
                        context["has_previous"]
                        and any(
                            rtc_guidance.get(key) != context[key]
                            for key in (
                                "delay_steps",
                                "overlap_steps",
                                "source_inference_id",
                            )
                        )
                    )
                ):
                    self.result = None
                    raise ValueError(
                        "missing or mismatched original RTC guidance acknowledgement"
                    )
                self.result["rtc_guidance"] = dict(rtc_guidance)
                if self.rtc_prefix_enabled:
                    length = context["delay_steps"] if context["has_previous"] else 0
                    expected = dict(
                        conditioned=bool(length),
                        prefix_length=length,
                        source_state_time_s=context["source_state_time_s"],
                        source_inference_id=context.get("source_inference_id")
                        if length
                        else None,
                    )
                    if any(rtc_guidance.get(k) != v for k, v in expected.items()) or (
                        length
                        and np.max(
                            abs(
                                actions[:length]
                                - np.asarray(context["reference_actions"])[:length]
                            )
                        )
                        > 1e-4
                    ):
                        self.result = None
                        raise ValueError(
                            "Sharpa response changed or mismatched the committed prefix"
                        )
                    self.result["rtc_prefix"] = dict(rtc_guidance)
            self.condition.notify_all()
            return True

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def fail(self, error):
        with self.condition:
            self.error = error
            self.closed = True
            self.condition.notify_all()
