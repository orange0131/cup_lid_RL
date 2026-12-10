"""Raw policy rollouts and human or agent phase decisions on a common timeline."""

import json
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import time

from robot_control.data_collection import DEFAULT_COLLECTION_TOPICS, RosbagCollectionRecorder


PHASE_BOUNDARIES = ("left_arrived_s", "scoop_start_s", "lift_s", "pour_ready_s")
AGENT_PHASE_BOUNDARIES = ("left_support_ready_s", "scoop_ready_s", "lemon_supported_s",
                          "pour_ready_s", "task_complete_s")


def bag_topic_counts(path: Path, *, live: bool = False) -> dict[str, int]:
    counts = {}
    for database in path.glob("*.db3"):
        # Do not race the recorder's initial switch to WAL or read a live rollback-journal DB.
        if live and not database.with_name(database.name + "-wal").exists():
            continue
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=.1)) as connection:
            for name, count in connection.execute(
                "SELECT topics.name, COUNT(messages.id) FROM topics "
                "JOIN messages ON messages.topic_id = topics.id GROUP BY topics.id"
            ):
                counts[name] = counts.get(name, 0) + count
    return counts


class PhaseRecording:
    def __init__(self, settings: dict, policy_metadata: dict):
        replacements = dict(zip(
            ("/cam0/color/image_raw", "/cam1/color/image_raw", "/cam2/color/image_raw"),
            (settings["camera_topics"][name] for name in ("cam0", "cam1", "cam2")),
        ))
        topics = [replacements.get(topic, topic) for topic in DEFAULT_COLLECTION_TOPICS
                  if not topic.startswith("/teleop/") and not topic.endswith("/points")]
        self.required = {*replacements.values(), "/left/joint_states", "/right/joint_states",
                         "/cb_left_hand_state", "/cb_right_hand_state"}
        if settings.get("mask_right_wrist"):
            right_topic = replacements["/cam2/color/image_raw"]
            topics = [topic for topic in topics if topic != right_topic]
            self.required.discard(right_topic)
        # SQLite WAL permits readiness queries without blocking the bag writer.
        self.recorder = RosbagCollectionRecorder(topics=topics, storage_preset_profile="resilient")
        self.path = None
        self.events = None
        self.automatic = bool(settings.get("auto_phases", False))
        self.started_mono_ns = time.monotonic_ns()
        self.manifest = {"schema_version": 2, "source_type": "policy_rollout_human_supervised",
                         "policy_metadata": dict(policy_metadata), "deployment_settings": dict(settings),
                         "boundary_fields": list(PHASE_BOUNDARIES),
                         "fourth_boundary": "Lemon is on the shovel above the cup, ready to pour",
                         "event_time_semantics": "terminal command received; human reaction and polling delay included",
                         "training_status": "requires_video_review",
                         "recorded_topics": topics, "required_topics": sorted(self.required)}
        self.manifest["phase_control_mode"] = "agent" if self.automatic else "human"
        if self.automatic:
            self.manifest.update(
                schema_version=3, source_type="policy_rollout_agent_controlled",
                boundary_fields=list(AGENT_PHASE_BOUNDARIES),
                event_time_semantics=(
                    "agent inference and temporal gate decision; observation_monotonic_s identifies "
                    "the source observation; decision time includes inference and filtering delay; "
                    "not a human-verified physical milestone"),
            )

    def start(self, root: Path, *, timeout_s: float = 15.0, stop_event=None) -> Path:
        task = "lemon_phase_agent_v3" if self.automatic else "lemon_phase_supervision_v2"
        info = self.recorder.start(root, task=task)
        self.path = info.path.resolve()
        self.started_mono_ns = time.monotonic_ns()
        self.manifest["recorder_started_at_ns"] = info.started_at_ns
        deadline = time.monotonic() + timeout_s
        counts = {}
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("已取消监督录制启动")
            self.check_running()
            try:
                counts = bag_topic_counts(self.path, live=True)
            except sqlite3.OperationalError:
                counts = {}
            if self.required <= counts.keys():
                self.events = (self.path / "phase_events.jsonl").open("x", encoding="utf-8")
                self._save_manifest()
                self.event("recording_ready", received_topic_counts=counts)
                return self.path
            time.sleep(.1)
        raise TimeoutError(f"监督录制未收到必需数据：{sorted(self.required - counts.keys())}")

    def check_running(self):
        if not self.recorder.running:
            detail = f"；录制日志：{self.path / 'rosbag_record.log'}" if self.path else ""
            raise RuntimeError("监督 rosbag 录制进程已退出，停止部署" + detail)

    def event(self, kind: str, **values):
        if self.events is None:
            return
        if kind in {"human_confirmation", "agent_transition", "phase_start"}:
            self.check_running()
        row = {"event": kind, "received_at_unix_ns": time.time_ns(),
               "monotonic_ns": time.monotonic_ns(), **values}
        row["session_elapsed_s"] = (row["monotonic_ns"] - self.started_mono_ns) / 1e9
        self.events.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.events.flush()
        os.fsync(self.events.fileno())

    def _save_manifest(self):
        temporary = self.path / ".phase_session.json.tmp"
        temporary.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path / "phase_session.json")

    def close(self, *, failure: str | None = None):
        if self.path is None:
            return
        try:
            self.event("recording_end", failure=failure)
        finally:
            try:
                self.recorder.stop(failure=failure)
            finally:
                if self.events is not None:
                    self.events.close()
                    self.events = None
        self.manifest["failure"] = failure
        try:
            counts = bag_topic_counts(self.path)
            self.manifest["topic_message_counts"] = counts
            self.manifest["missing_required_topics"] = sorted(self.required - counts.keys())
        except sqlite3.Error as exc:
            self.manifest["bag_inspection_error"] = str(exc)
        state_path = self.path / "collection_state.json"
        state = json.loads(state_path.read_text())
        state.update(teleoperator="human_phase_supervisor", control_config_id="pi05-phase-supervision-v2",
                     source_type="policy_rollout_human_supervised", validation_policy="requires_video_review")
        if self.automatic:
            state.update(teleoperator="phase_agent", control_config_id="pi05-phase-agent-v3",
                         source_type="policy_rollout_agent_controlled", phase_control_mode="agent")
        for field in ("topics", "source_topic_contract"):
            state[field] = {key: value for key, value in state[field].items()
                            if value["topic"] in self.recorder.topics}
        temporary = self.path / ".phase_collection_state.json.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)
        self.manifest["rosbag_returncode"] = state.get("rosbag_returncode")
        self._save_manifest()
        self.path = None
