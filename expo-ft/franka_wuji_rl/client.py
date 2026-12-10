from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .rewards import RewardJudge
from .types import CAMERAS, MODEL_JOINTS, Observation, RewardContext, Transition, Verdict


class FeedbackError(RuntimeError):
    """The step completed, but its reward is unavailable. Archive, never train on it."""

    def __init__(self, transition):
        super().__init__("action completed but reward evaluation failed")
        self.transition = transition


@dataclass(frozen=True)
class ClientConfig:
    instruction: str
    control_hz: float
    cameras: tuple[str, str, str] = ("cam0", "cam1", "cam2")
    state_key: str = "joint_pos"
    max_source_skew_s: float = 0.08
    max_episode_steps: int = 200

    def __post_init__(self):
        if not self.instruction.strip() or not math.isfinite(self.control_hz) or self.control_hz <= 0:
            raise ValueError("instruction and a positive finite model control_hz are required")
        if len(self.cameras) != 3 or len(set(self.cameras)) != 3:
            raise ValueError("three distinct cameras are required, in base/left-wrist/right-wrist order")
        if not math.isfinite(self.max_source_skew_s) or self.max_source_skew_s <= 0 or self.max_episode_steps < 1:
            raise ValueError("positive skew limit and episode length are required")


class RobotClient:
    """Remote session plus task feedback; actions/observations use named model order."""

    def __init__(self, body, config: ClientConfig, reward: RewardJudge, *, action_factory=None, scene_factory=None):
        self.body, self.config, self.reward = body, config, reward
        if action_factory is None or scene_factory is None:
            from inspect_robots.types import Action
            from inspect_robots.scene import Scene
            action_factory = action_factory or Action
            scene_factory = scene_factory or Scene
        self._action, self._scene = action_factory, scene_factory
        space = body.info.action_space
        if space.shape != (54,) or space.semantics is None or space.semantics.control_mode != "joint_pos":
            raise ValueError("Franka-Wuji requires 54D absolute joint-position actions")
        labels = tuple(space.semantics.dim_labels or ())
        if len(set(labels)) != 54 or set(labels) != set(MODEL_JOINTS):
            raise ValueError("robot joint labels do not match Franka-Wuji")
        self._to_model = np.array([labels.index(name) for name in MODEL_JOINTS])
        self._to_body = np.argsort(self._to_model)
        if body.info.observation_space.state is None:
            raise ValueError("robot must declare a measured state schema")
        fields = {f.key: f for f in body.info.observation_space.state.fields}
        state = fields.get(config.state_key)
        if state is None or state.shape != (54,):
            raise ValueError(f"missing 54D state field {config.state_key}")
        unit = state.unit
        expected_groups = {"left_arm", "right_arm", "left_hand", "right_hand"}
        if unit != "rad":
            parts = [part.split() for part in unit.split(";")] if isinstance(unit, str) else []
            if (len(parts) != 4 or any(len(p) != 2 or p[1] != "rad" for p in parts)
                    or {p[0] for p in parts} != expected_groups):
                raise ValueError("every state group must explicitly declare radians")
        if not math.isclose(body.info.control_hz, config.control_hz, rel_tol=1e-6):
            raise ValueError("robot and model control_hz differ; configure robotd before training")
        if space.low is None or space.high is None:
            raise ValueError("robot must declare absolute joint bounds")
        self._low = np.broadcast_to(np.asarray(space.low, dtype=np.float64), (54,))
        self._high = np.broadcast_to(np.asarray(space.high, dtype=np.float64), (54,))
        if not np.isfinite(self._low).all() or not np.isfinite(self._high).all() or (self._low > self._high).any():
            raise ValueError("joint bounds must be finite and ordered")
        self._max_step = getattr(space.semantics, "max_step", None)
        self._observation = None
        self._episode_id = ""
        self._step = 0
        self._active = False
        self._closed = False

    @classmethod
    def connect(cls, endpoint, robot_id, config, reward, **options):
        from lia_robots.robots.remote import connect
        body = connect(endpoint, robot_id=robot_id, **options)
        try:
            return cls(body, config, reward)
        except BaseException as error:
            try:
                body.close()
            except BaseException as close_error:
                error.add_note(f"remote close also failed: {close_error!r}")
            raise

    def _convert(self, raw):
        joints = np.asarray(raw.state[self.config.state_key], dtype=np.float32)
        if joints.shape != (54,) or not np.isfinite(joints).all():
            raise ValueError("invalid measured joint state")
        images, stamps = {}, {}
        for key, camera in zip(CAMERAS, self.config.cameras, strict=True):
            frame = np.asarray(raw.images[camera])
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.size == 0 or frame.dtype != np.uint8:
                raise ValueError(f"{camera} must be a nonempty HWC uint8 RGB image")
            images[key] = frame.copy()
            stamps[key] = float(raw.image_times[camera])
        times = [float(raw.state_time), *stamps.values()]
        if not all(math.isfinite(t) for t in times) or max(times) - min(times) > self.config.max_source_skew_s:
            raise ValueError("state/image source timestamps are invalid or too far apart")
        return Observation(joints[self._to_model].copy(), images, times[0], stamps,
                           self.config.instruction, str(raw.extra.get("clock_id", "")))

    def start(self, episode_id: str):
        if self._closed:
            raise RuntimeError("client is closed")
        try:
            obs = self._convert(self.body.reset(self._scene(episode_id, self.config.instruction)))
        except BaseException as error:
            self._stop_after_error(error)
            raise
        self._observation, self._episode_id, self._step, self._active = obs, episode_id, 0, True
        return obs

    def step(self, proposed_action, *, policy_version=0, chunk_id=0, chunk_index=0):
        if not self._active:
            raise RuntimeError("start an episode before stepping; terminal episodes cannot accept actions")
        try:
            proposed = np.asarray(proposed_action, dtype=np.float32)
            if proposed.shape != (54,) or not np.isfinite(proposed).all():
                raise ValueError("action must be a finite 54D absolute joint target")
            before = self._observation
            body_target = proposed[self._to_body]
            low, high = self._low.copy(), self._high.copy()
            if self._max_step is not None:
                delta = np.array([np.inf if v is None else v for v in self._max_step])
                if delta.shape != (54,) or np.isnan(delta).any() or (delta <= 0).any():
                    raise ValueError("invalid robot max_step declaration")
                measured = before.joints[self._to_body]
                low, high = np.maximum(low, measured - delta), np.minimum(high, measured + delta)
            if (low > high).any():
                raise ValueError("measured state cannot reach legal bounds within the declared step limits")
            body_target = np.clip(body_target, low, high)
            sent = body_target[self._to_model].astype(np.float32)
            started = time.monotonic_ns()
            result = self.body.step(self._action(body_target))
            finished = time.monotonic_ns()
            after = self._convert(result.observation)
            if before.clock_id != after.clock_id or after.state_time < before.state_time:
                raise RuntimeError("observation clock changed during the episode")
            context = RewardContext(self._episode_id, self._step, before, sent, after)
            try:
                verdict = self.reward.judge(context)
                if not isinstance(verdict, Verdict):
                    raise TypeError("reward judge must return Verdict")
            except BaseException as reward_error:
                transition = Transition(context, proposed.copy(), Verdict(truncated=True, reason="reward_error"),
                                        policy_version, chunk_id, chunk_index, started, finished,
                                        metadata={"reward_unavailable": True,
                                                  "limited": not np.array_equal(sent, proposed)})
                raise FeedbackError(transition) from reward_error
            if result.terminated or result.truncated:
                verdict = Verdict(verdict.reward, terminated=bool(result.terminated),
                                  truncated=bool(result.truncated and not result.terminated),
                                  success=verdict.success and bool(result.terminated),
                                  reason=result.termination_reason or "embodiment_end")
            self._step += 1
            if self._step >= self.config.max_episode_steps and not verdict.done:
                verdict = replace(verdict, truncated=True, reason="time_limit")
            transition = Transition(context, proposed.copy(), verdict, policy_version, chunk_id, chunk_index,
                                    started, finished, metadata={"limited": not np.array_equal(sent, proposed)})
            self._observation = after
            if verdict.done:
                self._active = False
                self.body.stop()
            return transition
        except BaseException as error:
            self._stop_after_error(error)
            raise

    def _stop_after_error(self, error):
        self._active = False
        try:
            self.body.stop()
        except BaseException as stop_error:
            error.add_note(f"remote stop also failed: {stop_error!r}")

    def stop(self):
        self._active = False
        self.body.stop()

    def close(self):
        if not self._closed:
            self._closed = True
            self._active = False
            self.body.close()
