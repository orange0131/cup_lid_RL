"""Time-aligned references for inference-time RTC, independent of robot transport."""

from collections import deque
import math
import threading

import numpy as np


class RtcReference:
    def __init__(self, config, labels, *, prefix_steps=None):
        if prefix_steps is not None and (
            type(prefix_steps) is not int or not 1 <= prefix_steps <= config.horizon
        ):
            raise ValueError("invalid fixed prefix length")
        self.config = config
        self.prefix_steps = prefix_steps
        self.indices = [tuple(labels).index(name) for name in config.joint_names]
        self.history = deque(maxlen=8)
        self.lock = threading.Lock()

    def clear(self):
        with self.lock:
            self.history.clear()

    def commit(self, plan, actions, receipt, origin):
        with self.lock:
            self.history.append(
                (plan, np.asarray(actions).copy(), dict(receipt), origin)
            )

    def context(self, receipt, *, source_now, monotonic_now, inference_budget_s):
        with self.lock:
            history = list(self.history)
        if not history:
            return dict(protocol=1, has_previous=False)
        cfg = self.config
        dt = 1 / cfg.control_hz
        plan, actions, old, _ = history[-1]
        stamp = receipt["source_state_time_s"]
        age = source_now - stamp
        if not math.isfinite(age) or age < -1e-6:
            raise ValueError("RTC requires a finite non-future source timestamp")
        # A ready reply may wait for the current execution window to refill.
        after = plan.refill_after_s
        if after is None:
            after = plan.duration_s * cfg.refill_ratio
        due_at = history[-1][3] + after
        adoption_wait = max(inference_budget_s, due_at - monotonic_now + dt)
        delay = max(1, math.ceil((max(0, age) + adoption_wait + cfg.lead_time_s) / dt))
        predicted_delay = delay
        if self.prefix_steps is not None:
            delay = self.prefix_steps
        grid = stamp + np.arange(1, cfg.horizon + 1) * dt
        old_grid = old["source_state_time_s"] + np.arange(1, cfg.horizon + 1) * dt
        overlap = int(np.count_nonzero(grid <= old_grid[-1] + 1e-8))
        if overlap < delay:
            raise TimeoutError("RTC reference exhausted before the predicted handoff")
        reference = np.array([np.interp(grid, old_grid, col) for col in actions.T]).T
        targets = monotonic_now - age + np.arange(1, cfg.horizon + 1) * dt
        for previous, _, _, origin in history:
            selected = (targets >= origin) & (targets <= origin + previous.duration_s)
            for i in np.flatnonzero(selected):
                reference[i] = previous.reference(targets[i] - origin)[self.indices]
        # If inference overruns the submitted trajectory the executor holds its end.
        origin = history[-1][3]
        selected = (np.arange(cfg.horizon) < delay) & (
            targets > origin + plan.duration_s
        )
        reference[selected] = plan.reference(plan.duration_s)[self.indices]
        return dict(
            protocol=1,
            has_previous=True,
            reference_actions=reference.astype(np.float32),
            delay_steps=delay,
            overlap_steps=overlap,
            source_inference_id=old["inference_id"],
            source_state_time_s=stamp,
            inference_budget_s=inference_budget_s,
            **(
                dict(predicted_delay_steps=predicted_delay)
                if self.prefix_steps is not None
                else {}
            ),
        )
