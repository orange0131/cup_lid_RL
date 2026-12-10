"""Single-left-arm pi0.5 Policy with bounded asynchronous chunk replacement."""

from contextvars import copy_context
import math
import threading
import time
import uuid

import numpy as np
from inspect_robots.policy import PolicyConfig, PolicyInfo
from inspect_robots.types import Action, ActionChunk


def letterbox(image):
    import cv2

    image = np.asarray(image)
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
        or image.dtype != np.uint8
    ):
        raise ValueError("camera must provide nonempty HWC uint8 RGB")
    h, w = image.shape[:2]
    ratio = max(w / 224, h / 224)
    nw, nh = max(1, round(w / ratio)), max(1, round(h / ratio))
    result = np.zeros((224, 224, 3), dtype=np.uint8)
    top, left = (224 - nh) // 2, (224 - nw) // 2
    result[top : top + nh, left : left + nw] = cv2.resize(
        image, (nw, nh), interpolation=cv2.INTER_AREA
    )
    return result


class Pi05SingleFrankaPolicy:
    """Emit one absolute joint target per control step; only the worker calls infer."""

    def __init__(
        self,
        info,
        *,
        client,
        config,
        source_now,
        on_inference=None,
        cancelled=lambda: False,
    ):
        self.settings, self.client = config, client
        space = info.action_space
        labels = tuple(space.semantics.dim_labels or ())
        if (
            space.shape != (len(config.joint_names),)
            or space.semantics.control_mode != "joint_pos"
            or len(set(labels)) != len(config.joint_names)
            or set(labels) != set(config.joint_names)
        ):
            raise ValueError(
                "Policy requires exactly the named model joint coordinates"
            )
        fields = {f.key: f for f in info.observation_space.state.fields}
        state = fields.get("joint_pos")
        if (
            state is None
            or state.shape != (len(config.joint_names),)
            or state.unit not in ("rad", "left_arm rad", "left_arm_hand rad")
        ):
            raise ValueError("joint_pos must declare the model measured joint radians")
        cameras = {c.name: c for c in info.observation_space.cameras}
        for name in (config.image_key, config.wrist_image_key):
            camera = cameras.get(name)
            if (
                camera is None
                or camera.channels != 3
                or min(camera.height, camera.width) <= 0
            ):
                raise ValueError(f"missing RGB camera {name}")
        if info.control_hz != config.control_hz:
            raise ValueError("embodiment and Policy control rates must match")
        if space.low is None or space.high is None:
            raise ValueError("finite device joint limits required")
        self._lower, self._upper = np.asarray(space.low), np.asarray(space.high)
        if not np.isfinite([self._lower, self._upper]).all():
            raise ValueError("finite device joint limits required")
        self._model_indices = np.array([labels.index(n) for n in config.joint_names])
        self._body_indices = np.array([config.joint_names.index(n) for n in labels])
        self.server_metadata = client.get_server_metadata()
        config.validate_metadata(self.server_metadata)
        self.info = PolicyInfo(
            "pi05_single_franka",
            space,
            info.observation_space,
            control_hz=config.control_hz,
            checkpoint=config.checkpoint_ref,
        )
        self.config = PolicyConfig(action_horizon=1, replan_interval=1)
        self._source_now, self._on_inference, self._cancelled = (
            source_now,
            on_inference,
            cancelled,
        )
        self._condition = threading.Condition()
        self._worker = None
        self._closed = False
        self._pending = self._ready = self._error = None
        self._last_sample = None
        self._targets = self._previous = None
        self._started = self._plan_started = self._starving = self._tracking = None
        self._duration = 0.0
        self._strikes = 0
        self._plan_meta = {}
        self._generation = 0

    def invalidate(self):
        with self._condition:
            self._generation += 1
            self._pending = self._ready = None
            self._last_sample = None
            self._started = None
            self._condition.notify_all()

    def reset(self, scene):
        if self._worker is not None or self._closed:
            raise RuntimeError("use a fresh RTC Policy for each episode")
        if scene.instruction != self.settings.prompt:
            raise ValueError("scene instruction differs from the trained prompt")
        self.client.reset()

    def _event(self, event):
        if self._on_inference is not None:
            self._on_inference(event)

    def _request(self, observation):
        cfg = self.settings
        if self._cancelled():
            raise RuntimeError("pi0.5 experiment cancelled")
        if observation.instruction != cfg.prompt:
            raise ValueError("observation prompt differs from training")
        state = np.asarray(observation.state["joint_pos"], dtype=np.float64)
        if state.shape != (len(cfg.joint_names),) or not np.isfinite(state).all():
            raise ValueError("finite measured model joint state required")
        now = self._source_now()
        if not math.isfinite(now):
            raise ValueError("finite source clock required")
        times = [observation.state_time]
        for stamp, timeout, name in (
            (observation.state_time, cfg.state_timeout_s, "joint state"),
            *(
                (observation.image_times.get(k, float("nan")), cfg.image_timeout_s, k)
                for k in (cfg.image_key, cfg.wrist_image_key)
            ),
        ):
            if not math.isfinite(stamp) or not 0 <= now - stamp <= timeout:
                raise ValueError(f"stale, future or missing source timestamp: {name}")
            times.append(stamp)
        return {
            "observation/state": cfg.model_state(state[self._model_indices]),
            "observation/image": letterbox(observation.images[cfg.image_key]),
            "observation/wrist_image": letterbox(
                observation.images[cfg.wrist_image_key]
            ),
            "prompt": cfg.prompt,
        }, now - min(times)

    def _infer(self, request, receipt):
        started = time.monotonic()
        self._event({**receipt, "status": "started", "input": request})
        reply = None
        try:
            contextual = getattr(self.client, "infer_with_context", None)
            reply = (
                contextual(request, receipt)
                if contextual is not None
                else self.client.infer(request)
            )
            if "rtc_guidance" in reply:
                receipt["rtc_guidance"] = reply["rtc_guidance"]
            if "rtc_prefix" in reply:
                receipt["rtc_prefix"] = reply["rtc_prefix"]
            actions = np.asarray(reply["actions"], dtype=float)
            if (
                actions.shape != (self.settings.horizon, len(self.settings.joint_names))
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    f"model must return finite ({self.settings.horizon}, {len(self.settings.joint_names)}) actions"
                )
        except Exception as error:
            self._event(
                {**receipt, "status": "failed", "output": reply, "error": str(error)}
            )
            raise
        self._event(
            {
                **receipt,
                "status": "succeeded",
                "output": reply,
                "duration_s": time.monotonic() - started,
            }
        )
        return actions

    def infer_chunk(self, observation):
        if self._worker is not None or self._closed:
            raise RuntimeError("synchronous inference requires an idle Policy")
        request, age = self._request(observation)
        return self._infer(request, self._receipt(observation, age))

    def _receipt(self, observation, age):
        return {
            "event": "pi05_inference",
            "inference_id": uuid.uuid4().hex,
            "checkpoint_ref": self.settings.checkpoint_ref,
            "source_state_time_s": observation.state_time,
            "source_image_times_s": dict(observation.image_times),
            "input_age_s": age,
        }

    def _work(self):
        try:
            next_infer = 0.0
            while True:
                with self._condition:
                    while not self._closed and (
                        self._pending is None or time.monotonic() < next_infer
                    ):
                        timeout = (
                            max(0.001, next_infer - time.monotonic())
                            if self._pending is not None
                            else None
                        )
                        self._condition.wait(timeout)
                    if self._closed:
                        return
                    request, receipt, sampled = self._pending
                    generation = self._generation
                    self._pending = None
                if self._cancelled():
                    return
                if time.monotonic() - sampled > self.settings.max_chunk_age_s:
                    continue
                actions = self._infer(request, receipt)
                with self._condition:
                    if self._closed:
                        return
                    if generation == self._generation:
                        self._ready = (actions, receipt, sampled)
                next_infer = time.monotonic() + self.settings.min_infer_interval_s
        except Exception as error:
            with self._condition:
                self._error = error

    def _select(self, ready, current, now):
        actions, receipt, sampled = ready
        cfg = self.settings
        age = now - sampled
        if age > cfg.max_chunk_age_s:
            self._event({**receipt, "status": "stale_rejected", "chunk_age_s": age})
            return False
        if np.any(actions < cfg.envelope[0] - cfg.abort_deviation) or np.any(
            actions > cfg.envelope[1] + cfg.abort_deviation
        ):
            self._strikes += 1
            self._event(
                {**receipt, "status": "envelope_rejected", "strikes": self._strikes}
            )
            if self._strikes >= 3:
                raise ValueError("three model chunks exceeded the training envelope")
            return False
        self._strikes = 0
        actions = np.clip(
            actions,
            cfg.envelope[0] - cfg.soft_margin,
            cfg.envelope[1] + cfg.soft_margin,
        )[:, self._body_indices]
        actions = np.clip(actions, self._lower, self._upper)
        dt = 1 / cfg.control_hz / cfg.speed_scale
        drop = min(
            max(cfg.drop_head, math.ceil(age / dt)),
            cfg.drop_head_max,
            cfg.horizon - cfg.min_keep_steps,
        )
        actions = actions[drop:]
        if cfg.execute_steps:
            actions = actions[: cfg.execute_steps]
        self._targets = np.concatenate([current[None], actions])
        self._duration = len(actions) * dt
        self._plan_started, self._starving = now, None
        self._plan_meta = {
            "inference_id": receipt["inference_id"],
            "drop_steps": drop,
            "chunk_age_s": age,
        }
        return True

    def submit_observation(self, observation):
        """Queue the latest observation; return whether a new sample was queued."""
        request, source_age = self._request(observation)
        now, cfg = time.monotonic(), self.settings
        if self._started is not None and now - self._started > cfg.max_runtime_s:
            raise TimeoutError("pi0.5 maximum runtime exceeded")
        with self._condition:
            if self._closed:
                raise RuntimeError("RTC Policy is closed")
            if self._error is not None:
                raise RuntimeError(
                    "asynchronous pi0.5 inference failed"
                ) from self._error
            sample = (
                observation.state_time,
                *(
                    observation.image_times[k]
                    for k in (cfg.image_key, cfg.wrist_image_key)
                ),
            )
            queued = sample != self._last_sample
            if queued:
                self._pending = (
                    request,
                    self._receipt(observation, source_age),
                    now - source_age,
                )
                self._last_sample = sample
                self._condition.notify_all()
            if self._started is None:
                self._started = now
            if self._worker is None:
                context = copy_context()
                self._worker = threading.Thread(
                    target=lambda: context.run(self._work), name="pi05-rtc", daemon=True
                )
                self._worker.start()
            return queued

    def take_ready(self):
        with self._condition:
            if self._closed:
                raise RuntimeError("RTC Policy is closed")
            if self._error is not None:
                raise RuntimeError(
                    "asynchronous pi0.5 inference failed"
                ) from self._error
            ready, self._ready = self._ready, None
            return ready

    def act(self, observation):
        self.submit_observation(observation)
        current = np.asarray(observation.state["joint_pos"], dtype=float)
        now, cfg = time.monotonic(), self.settings
        with self._condition:
            elapsed = 0 if self._plan_started is None else now - self._plan_started
            due = self._targets is None or elapsed >= self._duration * cfg.refill_ratio
            ready = self._ready if due else None
            if due:
                self._ready = None
        if ready is not None:
            self._select(ready, current, now)
        if self._targets is None:
            if now - self._started > cfg.first_chunk_timeout_s:
                raise TimeoutError("first pi0.5 action chunk timed out")
            target, meta = current.copy(), {"rtc_waiting": True}
        else:
            elapsed = now - self._plan_started
            if elapsed >= self._duration * cfg.refill_ratio:
                if self._starving is None:
                    self._starving = now
                if now - self._starving > cfg.starvation_timeout_s:
                    raise TimeoutError("pi0.5 action chunk starvation")
            position = min(
                elapsed / (1 / cfg.control_hz / cfg.speed_scale), len(self._targets) - 1
            )
            index = min(int(position), len(self._targets) - 2)
            target = self._targets[index] + (position - index) * (
                self._targets[index + 1] - self._targets[index]
            )
            meta = self._plan_meta
        if self._previous is not None:
            error = np.max(np.abs(current - self._previous))
            if error > cfg.track_error:
                self._tracking = now if self._tracking is None else self._tracking
                if now - self._tracking > cfg.track_hold_s:
                    raise ValueError(
                        "measured arm persistently diverged from the commanded target"
                    )
            else:
                self._tracking = None
            target = self._previous + np.clip(
                target - self._previous, -cfg.max_joint_step, cfg.max_joint_step
            )
        if self._previous is None:
            target = current.copy()
        target = np.clip(target, self._lower, self._upper)
        self._previous = target.copy()
        return ActionChunk([Action(target, meta=dict(meta))], control_hz=cfg.control_hz)

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._pending = self._ready = None
            self._condition.notify_all()
        try:
            self.client.close()
        finally:
            if self._worker is not None:
                self._worker.join(timeout=2.0)
                if self._worker.is_alive():
                    raise TimeoutError("pi0.5 inference worker did not stop")
