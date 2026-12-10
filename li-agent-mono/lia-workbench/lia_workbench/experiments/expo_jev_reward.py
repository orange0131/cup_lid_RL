"""Capture reward history independently; classify only after a confirmed stop."""

from collections import deque
import json
from pathlib import Path
import threading
import time

from lia_policies.pi05_single_franka.jev_reward import (
    History,
    parse_milestones,
    terminal_reward,
)


class UnknownRewardOutcome(RuntimeError):
    pass


class JevEpisodeReward:
    def __init__(self, body, client, *, directory, log, review=None):
        self.body, self.client = body, client
        self.directory, self.log = Path(directory), log
        self.thread = None
        self.cancel = threading.Event()
        self.episode = 0
        self.review = review
        self.provenance = {}
        self._frozen = False

    def _capture(self):
        raw = self.body.get_observation()
        now = self.body.clock.now_ns() / 1e9
        if not 0 <= now - raw.state_time <= 0.3:
            raise ValueError("reward joint feedback is stale or in the future")
        if any(not 0 <= now - raw.image_times[k] <= 0.5 for k in ("cam0", "cam1")):
            raise ValueError("reward camera feedback is stale or in the future")
        self.samples.append(raw)
        anchor = min(raw.image_times[k] for k in ("cam0", "cam1"))
        self.sync_detail = ", ".join(
            f"{k} latest image/state offset={(raw.image_times[k] - raw.state_time) * 1000:.1f} ms"
            for k in ("cam0", "cam1")
        )
        if not self.samples[0].state_time <= anchor <= raw.state_time:
            return False
        state = min(self.samples, key=lambda item: abs(item.state_time - anchor))
        views = {
            k: min(self.samples, key=lambda item: abs(item.image_times[k] - anchor))
            for k in ("cam0", "cam1")
        }
        stamps = [state.state_time, *(views[k].image_times[k] for k in views)]
        if max(stamps) - min(stamps) > 0.1:
            return False
        origin = state.state_time if self.origin is None else self.origin
        elapsed = state.state_time - origin
        if self.history.frames and elapsed - self.history.frames[-1].elapsed < 0.075:
            return False
        self.history.add(
            elapsed,
            state.state["joint_pos"],
            {k: views[k].images[k] for k in views},
            image_times={k: views[k].image_times[k] - origin for k in views},
        )
        self.origin = origin
        self.last_capture = time.monotonic()
        return True

    def start(self):
        self.close()
        self._frozen = False
        self.episode += 1
        settings = self.client.settings
        schema = {
            key: settings[key]
            for key in ("joint_names", "task", "image_size", "detail_roi")
            if key in settings
        }
        self.history, self.origin, self.error = History(**schema), None, None
        self.samples = deque(maxlen=32)
        self.reward_events = []
        self.terminal_reward = None
        self.provenance = {}
        self.cancel.clear()
        deadline = time.monotonic() + 1.0
        while not self._capture():
            if time.monotonic() >= deadline:
                raise ValueError(
                    "reward streams could not be synchronized within 100 ms after warmup; "
                    + self.sync_detail
                )
            self.cancel.wait(0.05)
        self.started = time.monotonic()
        self.episode_seconds = self.client.settings["episode_seconds"]

        def collect():
            deadline = time.monotonic() + 0.05
            try:
                while not self.cancel.wait(max(0, deadline - time.monotonic())):
                    self._capture()
                    if time.monotonic() - self.last_capture > 0.5:
                        raise ValueError(
                            "reward synchronized history stopped advancing; "
                            + self.sync_detail
                        )
                    deadline += 0.05
                    if deadline < time.monotonic():
                        deadline = time.monotonic() + 0.05
            except Exception as error:
                self.error = error

        self.thread = threading.Thread(
            target=collect, name="cap-reward-observation", daemon=True
        )
        self.thread.start()

    def ready(self):
        if self.error is not None:
            raise RuntimeError(
                "reward history capture failed; episode has no outcome"
            ) from self.error
        return time.monotonic() - self.started >= self.episode_seconds

    def extend_episode(self, seconds):
        maximum = self.client.settings.get("max_episode_seconds", 60)
        if not 0 < maximum <= 120 or not self.episode_seconds <= seconds <= maximum:
            raise ValueError(
                f"assisted reward duration must extend to at most {maximum:g} seconds"
            )
        self.episode_seconds = seconds

    def freeze(self):
        self.close()
        if self.error is not None:
            raise RuntimeError(
                "reward history capture failed; episode has no outcome"
            ) from self.error
        if not self._frozen:
            self._capture()
            self._frozen = True

    def finish(self):
        self.freeze()
        request = self.history.request(self.client.settings)
        request["state"]["provenance"] = {
            "source": "live measured robot feedback",
            "episode": self.episode,
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        stem = self.directory / f"episode-{self.episode:04d}"
        stem.with_suffix(".request.json").write_text(
            json.dumps(request, ensure_ascii=False) + "\n"
        )
        decision, response = self.client.evaluate(request)
        stem.with_suffix(".response.json").write_text(
            json.dumps(response, ensure_ascii=False) + "\n"
        )
        stem.with_suffix(".decision.json").write_text(
            json.dumps(decision, ensure_ascii=False) + "\n"
        )
        self.log(
            {
                "event": "expo_jev_reward",
                "episode": self.episode,
                "observed_through_seconds": self.history.frames[-1].elapsed,
                "frames": len(request["state"]["frames"]),
                "decision": decision,
                "request_path": str(stem.with_suffix(".request.json")),
            }
        )
        label = decision["label"]
        terminal_outcome = decision.get("terminal_outcome", label)
        events = decision.get("milestone_events", [])
        source = "jev"
        force_review = self.client.settings.get("review_all_outcomes", False)
        if force_review and self.review is None:
            raise UnknownRewardOutcome(
                "visual reward is not calibrated; human outcome review is required"
            )
        if (label == "unknown" or force_review) and self.review is not None:
            label = self.review(
                {
                    **decision,
                    "review_reason": "visual_calibration_incomplete"
                    if force_review
                    else "uncertain",
                }
            )
            if label not in ("success", "failure", "cup_toppled", "discard"):
                raise ValueError("invalid human reward review")
            terminal_outcome = label
            if label == "cup_toppled":
                label = "failure"
            source = "human_review"
            if label != "discard":
                events, _ = parse_milestones(response, self.client.settings, request)
        if not self.client.settings.get("milestone_rewards_enabled", True):
            events = []
        self.provenance = {
            "source": source,
            "label": label,
            "terminal_outcome": terminal_outcome,
            "jev_label": decision["label"],
            "jev_outcome": decision.get("outcome"),
            "jev_outcome_probability": decision.get("outcome_probability"),
            "jev_phase_probability": decision.get("phase_probability"),
            "request_id": decision.get("request_id"),
            "resolved_at_ns": time.time_ns(),
        }
        accepted = label in ("success", "failure")
        self.terminal_reward = (
            (
                terminal_reward(self.client.settings, terminal_outcome)
                if source == "human_review"
                else decision["reward"]
            )
            if accepted
            else None
        )
        self.provenance.update(
            reward_version=self.client.settings.get("reward_version", "cap_jev_v1"),
            terminal_reward=self.terminal_reward,
            reward_probability=decision.get("reward_probability"),
        )
        resolution = {
            **self.provenance,
            "reward": self.terminal_reward,
            "milestone_source": "jev"
            if self.client.settings.get("milestone_rewards_enabled", True)
            else "disabled_uncalibrated",
            "milestone_events": events if accepted else [],
        }
        stem.with_suffix(".resolution.json").write_text(
            json.dumps(resolution, ensure_ascii=False) + "\n"
        )
        self.log(
            {"event": "expo_reward_resolution", "episode": self.episode, **resolution}
        )
        if not accepted:
            raise UnknownRewardOutcome(
                "reward outcome discarded; episode excluded from replay"
            )
        self.reward_events = events
        print(
            f"本回合任务奖励：最终={self.terminal_reward:.4f}；"
            + "、".join(f"{e['event_id']}={e['reward']:+.4f}" for e in events)
            + f"；合计={self.terminal_reward + sum(e['reward'] for e in events):.4f}（服务器另扣运动惩罚）",
            flush=True,
        )
        return label

    def close(self):
        self.cancel.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise RuntimeError("reward observation worker did not stop")
            self.thread = None
