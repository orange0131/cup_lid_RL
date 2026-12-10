from types import SimpleNamespace as NS
import threading

import numpy as np
import pytest

from franka_wuji_rl.client import ClientConfig, FeedbackError, RobotClient
from franka_wuji_rl.recording import load_episode, save_episode
from franka_wuji_rl.replay import Replay
from franka_wuji_rl.rewards import HumanReward, LLMReward
from franka_wuji_rl.training import TrainingConfig, train
from franka_wuji_rl.transforms import ARM_MASK, FrankaInputs, FrankaOutputs, transform_window
from franka_wuji_rl.types import CAMERAS, MODEL_JOINTS, Episode, Observation, RewardContext, Transition, Verdict


BODY_NAMES = MODEL_JOINTS[:7] + MODEL_JOINTS[27:34] + MODEL_JOINTS[7:27] + MODEL_JOINTS[34:]


class Body:
    def __init__(self):
        self.q = np.arange(54, dtype=np.float32) / 100
        self.t = 0.
        self.sent, self.stops, self.closed = [], 0, 0
        semantics = NS(dim_labels=BODY_NAMES, control_mode="joint_pos", max_step=(.1,) * 54)
        self.info = NS(action_space=NS(shape=(54,), semantics=semantics, low=-3., high=3.),
                       observation_space=NS(state=NS(fields=[NS(key="joint_pos", shape=(54,),
                         unit="left_arm rad; right_arm rad; left_hand rad; right_hand rad")])), control_hz=10.)

    def observe(self):
        return NS(state={"joint_pos": self.q.copy()}, state_time=self.t,
                  images={k: np.full((4, 5, 3), 123, np.uint8) for k in ("cam0", "cam1", "cam2")},
                  image_times={k: self.t for k in ("cam0", "cam1", "cam2")}, extra={"clock_id": "robot"})

    def reset(self, scene):
        return self.observe()

    def step(self, action):
        self.sent.append(action.copy())
        # Execution feedback intentionally differs from the target.
        self.q += (action - self.q) / 2
        self.t += .1
        return NS(observation=self.observe(), terminated=False, truncated=False, termination_reason=None)

    def stop(self):
        self.stops += 1

    def close(self):
        self.closed += 1


def client(body=None, judge=None, limit=5):
    return RobotClient(body or Body(), ClientConfig("pick tomato", 10., max_episode_steps=limit),
                       judge or HumanReward(lambda: None), action_factory=lambda x: x,
                       scene_factory=lambda *x: x)


def observation(value):
    return Observation(np.full(54, value, np.float32),
                       {k: np.full((4, 5, 3), 123, np.uint8) for k in CAMERAS},
                       value, {k: value for k in CAMERAS}, "pick", "robot")


def episode(length=4, *, success=True, truncated=False, eid="ep"):
    ts = []
    for i in range(length):
        verdict = (Verdict(1. if success else 0., terminated=not truncated, truncated=truncated,
                           success=success and not truncated) if i == length - 1 else Verdict(.2))
        action = np.full(54, i + .5, np.float32)
        context = RewardContext(eid, i, observation(float(i)), action, observation(float(i + 1)))
        ts.append(Transition(context, action.copy(), verdict, chunk_id=1, chunk_index=i))
    return Episode(eid, tuple(ts))


def test_client_orders_clips_and_labels_executed_transition():
    body = Body()
    seen = []
    def evaluate(context):
        seen.append(context)
        return Verdict(1., terminated=True, success=True)
    c = client(body, LLMReward(evaluate))
    initial = c.start("episode")
    order = [BODY_NAMES.index(k) for k in MODEL_JOINTS]
    np.testing.assert_array_equal(initial.joints, body.q[order])
    t = c.step(initial.joints + 1, policy_version=3, chunk_id=8, chunk_index=2)
    np.testing.assert_allclose(t.context.action, initial.joints + .1, atol=1e-7)
    np.testing.assert_allclose(t.context.after.joints, initial.joints + .05, atol=1e-7)
    assert seen[0] is t.context and t.verdict.success and t.metadata["limited"]
    assert (t.policy_version, t.chunk_id, t.chunk_index) == (3, 8, 2)
    assert body.stops == 1
    with pytest.raises(RuntimeError):
        c.step(initial.joints)
    c.close(); c.close()
    assert body.closed == 1


@pytest.mark.parametrize("bad", [np.zeros(53), np.full(54, np.nan), np.full(54, np.inf)])
def test_invalid_actions_stop_without_sending(bad):
    c = client()
    c.start("ep")
    with pytest.raises(ValueError):
        c.step(bad)
    assert c.body.stops == 1 and not c.body.sent


def test_remote_failure_never_replays_command():
    c = client()
    c.start("ep")
    def fail(action):
        c.body.sent.append(action)
        raise TimeoutError("unknown execution outcome")
    c.body.step = fail
    with pytest.raises(TimeoutError):
        c.step(np.zeros(54))
    assert len(c.body.sent) == 1 and c.body.stops == 1


def test_invalid_source_times_and_control_rate():
    body = Body()
    body.info.control_hz = 2.
    with pytest.raises(ValueError, match="control_hz"):
        client(body)
    c = client()
    original = c.body.observe
    def skewed():
        raw = original()
        raw.image_times["cam2"] += 1
        return raw
    c.body.observe = skewed
    with pytest.raises(ValueError, match="timestamps"):
        c.start("ep")
    assert c.body.stops == 1


def test_reward_interface_is_nonblocking_and_validated():
    reads = iter([None, "1\n", "2\n", "q\n"])
    judge = HumanReward(lambda: next(reads))
    assert judge.judge(None) == Verdict()
    assert judge.judge(None).success
    assert judge.judge(None).terminated
    assert judge.judge(None).truncated
    with pytest.raises(TypeError):
        LLMReward(lambda _: {"success": True}).judge(None)
    with pytest.raises(ValueError):
        Verdict(success=True)


def test_episode_limit_and_reward_errors_stop():
    c = client(limit=1)
    c.start("ep")
    assert c.step(np.zeros(54)).verdict.reason == "time_limit"
    c = client(judge=LLMReward(lambda _: "invalid"))
    c.start("ep")
    with pytest.raises(FeedbackError) as caught:
        c.step(np.zeros(54))
    assert isinstance(caught.value.__cause__, TypeError)
    assert caught.value.transition.metadata["reward_unavailable"]
    assert c.body.stops == 1


def test_replay_terminal_discount_padding_eviction_and_no_cross_episode():
    replay = Replay(5, 2, 4, .5)
    replay.add(episode())
    assert replay.count() == 3 and replay.count(success_only=True) == 3
    windows = replay.sample(100)
    terminal = next(w for w in windows if w.done)
    assert terminal.reward == pytest.approx(.2 + .5)
    assert terminal.mask == 0 and terminal.next_observation.state_time == 4
    np.testing.assert_array_equal(terminal.actions[:, 0], [2.5, 3.5, 3.5, 3.5])
    replay.add(episode(3, success=False, truncated=True, eid="other"))
    assert replay.count() == 1 and replay.count(success_only=True) == 0
    assert all(w.observation.state_time == 0 and not w.done for w in replay.sample(20))


def test_short_terminal_episode_not_used_as_full_chunk():
    replay = Replay(10, 3, 4, .99)
    replay.add(episode(2))
    assert replay.count() == 0


def test_window_delta_origin_and_roundtrip():
    replay = Replay(8, 2, 4, .99)
    replay.add(episode())
    window = next(w for w in replay.sample(50) if w.observation.state_time == 1)
    row = transform_window(window, FrankaInputs())
    np.testing.assert_array_equal(row["actions"][:, 0], [.5, 1.5, 2.5, 2.5])
    np.testing.assert_array_equal(row["actions"][:, 7], [1.5, 2.5, 3.5, 3.5])
    absolute = FrankaOutputs()({"state": row["state"], "actions": row["actions"]})["actions"]
    np.testing.assert_array_equal(absolute, window.actions)
    assert ARM_MASK.sum() == 14


def test_recording_roundtrip(tmp_path):
    original = episode()
    restored = load_episode(save_episode(tmp_path, original))
    assert restored.episode_id == original.episode_id and restored.success
    for before, after in zip(original.transitions, restored.transitions, strict=True):
        assert before.verdict == after.verdict and before.chunk_index == after.chunk_index
        np.testing.assert_array_equal(before.context.action, after.context.action)
        np.testing.assert_array_equal(before.context.after.images["base"], after.context.after.images["base"])
    with pytest.raises(FileExistsError):
        save_episode(tmp_path, original)


class Backend:
    initial_snapshot = 0

    def __init__(self, fail=False):
        self.updated = threading.Event()
        self.samples, self.saved = [], []
        self.closed = False
        self.fail = fail

    def sample(self, obs, snapshot, *, only_base):
        self.samples.append((snapshot, only_base))
        return np.tile(obs.joints, (4, 1)), {"sample_time": 1.}

    def update(self, windows, actor_windows):
        assert windows and actor_windows
        if self.fail:
            self.updated.set()
            raise ValueError("test learner fault")
        self.updated.set()
        return 1, {"loss": .1}

    def save(self, version):
        self.saved.append(version)

    def close(self):
        self.closed = True


def test_async_rollout_update_publish_checkpoint_and_terminal_chunk_discard(tmp_path):
    backend = Backend()
    judge = LLMReward(lambda c: Verdict(1., terminated=True, success=True) if c.step == 2 else Verdict())
    c = client(judge=judge)
    def prepare(index):
        if index:
            assert backend.updated.wait(5)
    train(c, backend, Replay(50, 2, 4, .99),
          TrainingConfig(total_steps=6, batch_size=2, warmup_windows=1), tmp_path, prepare_episode=prepare)
    assert len(c.body.sent) == 6 and c.body.closed == 1 and backend.closed
    assert backend.saved[-1] >= 1 and backend.samples[0] == (0, True)
    assert any(not only_base for _, only_base in backend.samples)
    episodes = [load_episode(p) for p in sorted((tmp_path / "episodes").glob("*.npz"))]
    assert len(episodes) == 2 and all(len(ep.transitions) == 3 for ep in episodes)
    assert all(ep.transitions[-1].chunk_index == 0 for ep in episodes)


def test_worker_failure_is_visible_and_closes_robot(tmp_path):
    backend = Backend(fail=True)
    judge = LLMReward(lambda c: Verdict(1., terminated=True, success=True) if c.step == 2 else Verdict())
    c = client(judge=judge)
    def prepare(index):
        if index:
            assert backend.updated.wait(5)
    with pytest.raises(RuntimeError, match="learner failed"):
        train(c, backend, Replay(50, 2, 4, .99),
              TrainingConfig(total_steps=9, batch_size=2, warmup_windows=1), tmp_path, prepare_episode=prepare)
    assert c.body.stops >= 1 and c.body.closed == 1 and backend.closed


def test_failed_reward_preserves_last_executed_transition(tmp_path):
    c = client(judge=LLMReward(lambda _: "bad verdict"))
    with pytest.raises(FeedbackError):
        train(c, Backend(), Replay(50, 2, 4, .99), TrainingConfig(total_steps=4),
              tmp_path, prepare_episode=lambda _: None)
    ep = load_episode(next((tmp_path / "episodes").glob("*.npz")))
    assert len(ep.transitions) == len(c.body.sent) == 1
    assert ep.transitions[-1].metadata["reward_unavailable"]
    assert ep.transitions[-1].context.after.state_time > ep.transitions[-1].context.before.state_time


def test_client_with_real_inspect_types():
    from inspect_robots.spaces import ActionSemantics, Box, ObservationSpace, StateField, StateSpec
    from inspect_robots.types import Observation as InspectObservation, StepResult
    body = Body()
    body.info.action_space = Box((54,), np.full(54, -3.), np.full(54, 3.),
                                 ActionSemantics("joint_pos", dim_labels=BODY_NAMES, max_step=(.1,) * 54))
    body.info.observation_space = ObservationSpace(state=StateSpec((StateField("joint_pos", (54,), "rad"),)))
    observe = body.observe
    body.observe = lambda: InspectObservation(**vars(observe()))
    step = body.step
    body.step = lambda action: StepResult(observation=step(action.data).observation)
    c = RobotClient(body, ClientConfig("pick", 10.), HumanReward(lambda: "1"))
    c.start("actual-schema")
    assert c.step(np.zeros(54)).verdict.success


def test_one_episode_run_updates_before_final_checkpoint(tmp_path):
    backend = Backend()
    c = client(judge=LLMReward(lambda c: Verdict(1., terminated=True, success=True) if c.step == 2 else Verdict()))
    train(c, backend, Replay(50, 2, 4, .99), TrainingConfig(total_steps=3, batch_size=2, warmup_windows=1),
          tmp_path, prepare_episode=lambda _: None)
    assert backend.updated.is_set() and backend.saved[-1] >= 1
