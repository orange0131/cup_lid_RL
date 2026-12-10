"""Cup-lid decisions from measured history; no robot control or invented outcomes."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from .protocol import JOINT_NAMES, PROMPT

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
VIEWS = ("cam0", "cam1")


def reward_contract(settings):
    contract = {
        "version": settings.get("reward_version", "cap_jev_v1"),
        "minimum_probability": settings["minimum_probability"],
        "probability_weighted": settings.get("probability_weighted", False),
        "event_rewards": {
            k: v["reward"] for k, v in settings.get("milestones", {}).items()
        },
    }
    if "terminal_rewards" in settings:
        contract["terminal_rewards"] = dict(settings["terminal_rewards"])
    for key in (
        "task",
        "joint_names",
        "required_success_milestones",
        "scene_description",
        "detail_roi",
        "goal_reference_images",
        "review_all_outcomes",
        "milestone_rewards_enabled",
    ):
        if key in settings:
            contract[key] = deepcopy(settings[key])
    if "scene_description" in settings:
        contract["scoring_definition_sha256"] = hashlib.sha256(
            json.dumps(
                {
                    k: settings[k]
                    for k in ("model", "questions", "milestones", "scene_description")
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
    dependencies = {
        name: list(spec["after"])
        for name, spec in settings.get("milestones", {}).items()
        if "after" in spec
    }
    if dependencies:
        contract["milestone_dependencies"] = dependencies
    return contract


def terminal_reward(settings, outcome, *, probability=1.0):
    if outcome not in ("success", "failure", "cup_toppled"):
        return None
    if "terminal_rewards" in settings:
        return float(settings["terminal_rewards"][outcome])
    if outcome == "cup_toppled":
        raise ValueError("cup_toppled requires configured terminal rewards")
    return (
        float(probability)
        if outcome == "success" and settings.get("probability_weighted")
        else float(outcome == "success")
    )


def _passes(probability, settings):
    threshold = settings["minimum_probability"]
    return (
        probability > threshold
        if settings.get("probability_weighted")
        else probability >= threshold
    )


def load_key(path=".env"):
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            parts = shlex.split(line, comments=True)
            if parts and parts[0] == "export":
                parts = parts[1:]
            if len(parts) == 1 and parts[0].startswith("OPENROUTER_API_KEY="):
                key = parts[0].split("=", 1)[1]
                if key:
                    return key
    raise ValueError("OPENROUTER_API_KEY is missing from environment and .env")


def encode_image(rgb, size=(448, 280)):
    import cv2

    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("reward requires RGB uint8 camera images")
    canvas_width, canvas_height = size
    height, width = image.shape[:2]
    scale = min(canvas_width / width, canvas_height / height)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    h, w = resized.shape[:2]
    top, left = (canvas_height - h) // 2, (canvas_width - w) // 2
    canvas[top : top + h, left : left + w] = resized
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    if not ok:
        raise ValueError("reward JPEG encoding failed")
    return {
        "type": "image",
        "format": "jpg",
        "data_base64": base64.b64encode(encoded).decode("ascii"),
    }


@dataclass(frozen=True)
class Frame:
    elapsed: float
    joints: tuple
    assets: dict
    image_times: dict
    executed_target: tuple | None = None


class History:
    def __init__(
        self,
        *,
        joint_names=JOINT_NAMES,
        task=PROMPT,
        image_size=(448, 280),
        detail_roi=None,
    ):
        self.joint_names = tuple(joint_names)
        self.task = task
        self.image_size = tuple(image_size)
        self.detail_roi = detail_roi
        if (
            not self.joint_names
            or any(not isinstance(name, str) or not name for name in self.joint_names)
            or len(set(self.joint_names)) != len(self.joint_names)
            or not isinstance(task, str)
            or not task.strip()
            or len(self.image_size) != 2
            or any(type(v) is not int for v in self.image_size)
            or not 280 <= self.image_size[0] <= 448
            or self.image_size[1] != 280
        ):
            raise ValueError("invalid reward observation schema or image size")
        self.frames = deque(maxlen=1201)

    def add(self, elapsed, joints, images, *, image_times=None, executed_target=None):
        q = np.asarray(joints, dtype=float)
        if q.shape != (len(self.joint_names),) or not np.isfinite(q).all():
            raise ValueError(
                "reward requires finite measured joints in the declared order"
            )
        if not math.isfinite(elapsed) or not 0 <= elapsed <= 120:
            raise ValueError("reward episode must be within 120 seconds")
        if self.frames and elapsed <= self.frames[-1].elapsed:
            raise ValueError("reward capture times must strictly increase")
        if set(images) != set(VIEWS):
            raise ValueError("single-arm reward requires exactly cam0 and cam1")
        stamps = image_times or dict.fromkeys(VIEWS, elapsed)
        if set(stamps) != set(VIEWS) or any(
            not math.isfinite(t) or abs(t - elapsed) > 0.1 for t in stamps.values()
        ):
            raise ValueError(
                "reward image/state timestamps are not synchronized within 100 ms"
            )
        if executed_target is not None:
            target = np.asarray(executed_target, dtype=float)
            if target.shape != q.shape or not np.isfinite(target).all():
                raise ValueError("executed target must match the measured joint schema")
            executed_target = tuple(target)
        assets = {key: encode_image(images[key], self.image_size) for key in VIEWS}
        if self.detail_roi is not None:
            roi = self.detail_roi
            image = images[roi["camera"]]
            x0, y0, x1, y1 = roi["box_xyxy"]
            if (
                list(image.shape) != roi["source_shape"]
                or not 0 <= x0 < x1 <= image.shape[1]
                or not 0 <= y0 < y1 <= image.shape[0]
            ):
                raise ValueError(
                    "reward detail ROI differs from calibrated camera geometry"
                )
            assets["target_detail"] = encode_image(image[y0:y1, x0:x1], self.image_size)
        self.frames.append(
            Frame(
                float(elapsed),
                tuple(q),
                assets,
                dict(stamps),
                executed_target,
            )
        )

    def request(self, settings, *, at=None):
        if not self.frames:
            raise ValueError("empty reward history")
        at = self.frames[-1].elapsed if at is None else float(at)
        if at < 1.5 or at > self.frames[-1].elapsed + 0.075:
            raise ValueError("reward needs a complete recent 1.5-second history")
        early = np.arange(0, max(0, at - 2) + 1e-8, 2).tolist() if at >= 2 else []
        max_early = settings.get("max_early_frames", 20)
        if type(max_early) is not int or not 1 <= max_early <= 60:
            raise ValueError("max_early_frames must be an integer in [1, 60]")
        stride = max(1, math.ceil(len(early) / max_early))
        early = early[::stride]
        targets = early + [at - 1.5 + i / 10 for i in range(16)]
        selected = []
        for target in targets:
            frame = min(self.frames, key=lambda item: abs(item.elapsed - target))
            if abs(frame.elapsed - target) > 0.075 or frame.elapsed > at + 1e-8:
                raise ValueError(
                    f"missing reward observation near episode t={target:.3f}s"
                )
            if not selected or frame is not selected[-1]:
                selected.append(frame)
        assets, frames = {}, []
        for index, frame in enumerate(selected):
            views = {}
            keys = (
                (*VIEWS, "target_detail")
                if "target_detail" in frame.assets and at - frame.elapsed <= 1.500001
                else VIEWS
            )
            for camera in keys:
                ref = f"cap_frame_{index:04d}_{camera}"
                views[camera] = ref
                assets[ref] = frame.assets[camera]
            entry = {
                "frame_id": f"frame_{index:04d}",
                "seconds_ago": round(at - frame.elapsed, 6),
                "episode_seconds": frame.elapsed,
                "views": views,
                "joint_positions": list(frame.joints),
                "view_seconds_ago": {
                    k: round(at - v, 6) for k, v in frame.image_times.items()
                },
            }
            if frame.executed_target is not None:
                entry["executed_joint_target"] = list(frame.executed_target)
            frames.append(entry)
        payload = {
            "model": settings["model"],
            "state": {
                "task": self.task,
                "joint_names": list(self.joint_names),
                "joint_units": "radian",
                "joint_positions_source": "measured feedback",
                "view_descriptions": {"cam0": "fixed overview", "cam1": "left wrist"},
                "history_early_stride_seconds": 2 * stride,
                "frames": frames,
            },
            "assets": assets,
            "questions": deepcopy(settings["questions"]),
        }
        for name, milestone in settings.get("milestones", {}).items():
            payload["questions"]["milestone_" + name] = {
                "type": "choice",
                "instructions": milestone["instructions"]
                + " 关节姿态和命令不能代替视觉证据。看不清或无法定位首次确认帧选 unknown。",
                "criteria": {
                    **{
                        frame[
                            "frame_id"
                        ]: f"首次明确确认出现在 episode_seconds={frame['episode_seconds']:.3f} 的这帧。"
                        for frame in frames
                    },
                    "not_reached": "历史证据足以确认本回合尚未达到该里程碑。",
                    "unknown": "遮挡、缺失前后证据或定位不确定，无法可靠判定。",
                },
            }
        if "scene_description" in settings:
            payload["state"]["scene_description"] = settings["scene_description"]
        if self.detail_roi is not None:
            payload["state"]["target_detail_description"] = dict(
                description="Recent target_detail is a magnified crop of the same fixed-camera frame, not another observation.",
                **self.detail_roi,
            )
        goals = []
        for i, reference in enumerate(settings.get("goal_reference_images", [])):
            raw = Path(reference["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
                raise ValueError("reward goal reference changed after calibration")
            ref = f"goal_reference_{i}"
            payload["assets"][ref] = dict(
                type="image", format="jpg", data_base64=base64.b64encode(raw).decode()
            )
            goals.append(ref)
        if goals:
            payload["state"]["goal_reference_images"] = dict(
                description="User-confirmed completed assembly examples from other episodes; only illustrate the goal appearance. Never count them as current-episode progress, order or release evidence.",
                images=goals,
            )
        if (
            len(json.dumps(payload).encode()) > 30 * 1024 * 1024
            or len(assets) * math.prod(self.image_size) * 3 > 40 * 1024 * 1024
        ):
            raise ValueError(
                "reward request exceeds the conservative image/body budget"
            )
        return payload


def parse_milestones(response, settings, request):
    frames = {frame["frame_id"]: frame for frame in request["state"]["frames"]}
    events, judgments = [], {}
    for name, spec in settings.get("milestones", {}).items():
        dependencies = spec.get("after", ["lift"] if name in ("at_cup", "drop") else [])
        if (
            not isinstance(dependencies, (list, tuple))
            or len(set(dependencies)) != len(dependencies)
            or any(dependency not in judgments for dependency in dependencies)
        ):
            raise ValueError("milestone dependencies must name preceding milestones")
        question = "milestone_" + name
        answer = response.get("answers", {}).get(question, {})
        choice = answer.get("choice")
        if (
            answer.get("type") != "choice"
            or choice not in request["questions"][question]["criteria"]
        ):
            raise ValueError(f"invalid Jev {question} answer")
        probabilities = answer.get("probabilities", {})
        criteria = request["questions"][question]["criteria"]
        if not isinstance(probabilities, dict) or choice not in probabilities:
            raise ValueError(f"invalid Jev {question} probabilities")
        if (
            any(
                key not in criteria
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
                for key, value in probabilities.items()
            )
            or sum(probabilities.values()) > 1 + 1e-6
        ):
            raise ValueError(f"invalid Jev {question} probability")
        timeline = sorted(
            (frame["episode_seconds"], key, probabilities.get(key, 0))
            for key, frame in frames.items()
            if frame["episode_seconds"] > 0
        )
        reached_probability = min(1.0, sum(item[2] for item in timeline))
        judgments[name] = {
            "choice": choice,
            "probability": probabilities[choice],
            "reached_probability": reached_probability,
            "awarded": False,
        }
        if not _passes(reached_probability, settings):
            continue
        cumulative = 0.0
        for stamp, evidence_frame, probability in timeline:
            cumulative += probability
            if _passes(cumulative, settings):
                break
        judgments[name].update(
            confirmation_probability=cumulative,
            confirmed_by_seconds=stamp,
            evidence_frame=evidence_frame,
        )
        if any(
            not any(
                event["event_id"] == dependency and event["episode_seconds"] < stamp
                for event in events
            )
            for dependency in dependencies
        ):
            continue
        events.append(
            {
                "event_id": name,
                "episode_seconds": stamp,
                "reward": spec["reward"] * reached_probability
                if settings.get("probability_weighted")
                else spec["reward"],
                "base_reward": spec["reward"],
                "probability": reached_probability,
                "confirmation_probability": cumulative,
                "reached_probability": reached_probability,
                "evidence_frame": evidence_frame,
            }
        )
        judgments[name]["awarded"] = True
    return events, judgments


def parse_decision(response, settings, request=None):
    answers = response.get("answers", {})
    choices = {}
    for name in ("phase", "outcome"):
        answer = answers.get(name, {})
        choice = answer.get("choice")
        expected = settings["questions"][name]["criteria"]
        if answer.get("type") != "choice" or choice not in expected:
            raise ValueError(f"invalid Jev {name} answer")
        probabilities = answer.get("probabilities", {})
        p = probabilities.get(choice)
        if (
            isinstance(p, bool)
            or not isinstance(p, (int, float))
            or not math.isfinite(p)
            or not 0 <= p <= 1
        ):
            raise ValueError(f"invalid Jev {name} probability")
        choices[name] = (choice, float(p))
    phase, phase_p = choices["phase"]
    outcome, outcome_p = choices["outcome"]
    success_probability = min(outcome_p, phase_p)
    label = "unknown"
    terminal_outcome = None
    if outcome == "success" and phase == "5" and _passes(success_probability, settings):
        label = "success"
        terminal_outcome = "success"
    elif (
        outcome == "not_success"
        and _passes(outcome_p, settings)
        and phase not in ("5", "unknown")
    ):
        label = "failure"
        terminal_outcome = "failure"
    elif (
        outcome == "cup_toppled"
        and "terminal_rewards" in settings
        and _passes(outcome_p, settings)
    ):
        label = "failure"
        terminal_outcome = "cup_toppled"
    events, judgments = (
        parse_milestones(response, settings, request)
        if request is not None
        else ([], {})
    )
    required = settings.get("required_success_milestones", [])
    if any(name not in settings.get("milestones", {}) for name in required):
        raise ValueError("required success milestones must be configured")
    if label == "success" and not set(required).issubset(e["event_id"] for e in events):
        label, terminal_outcome = "unknown", None
    if label == "unknown":
        events = []
        for judgment in judgments.values():
            judgment["awarded"] = False
    reward = terminal_reward(
        settings, terminal_outcome, probability=success_probability
    )
    return {
        "label": label,
        "terminal_outcome": terminal_outcome,
        "phase": phase,
        "phase_probability": phase_p,
        "outcome": outcome,
        "outcome_probability": outcome_p,
        "reward": reward,
        "reward_probability": success_probability if label == "success" else outcome_p,
        "milestone_events": events,
        "milestone_judgments": judgments,
        "episode_return": reward + sum(event["reward"] for event in events)
        if reward is not None
        else None,
        "request_id": response.get("id"),
        "usage": response.get("usage"),
    }


class DecisionsClient:
    def __init__(self, key, settings):
        self._key, self.settings = key, settings

    def _post(self, request):
        req = Request(
            ENDPOINT,
            data=json.dumps(request).encode(),
            method="POST",
            headers={
                "Authorization": "Bearer " + self._key,
                "Content-Type": "application/json",
                "TypeSafe-Danger-Zone-Images": "true",
                "TypeSafe-Danger-Zone-Long-Context": "true",
            },
        )
        try:
            with urlopen(req, timeout=self.settings["timeout_seconds"]) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError("oversized Decisions response")
            result = json.loads(raw)
        except HTTPError as error:
            try:
                detail = (
                    json.loads(error.read(8192)).get("error", {}).get("message", "")
                )
            except (ValueError, AttributeError):
                detail = ""
            detail = str(detail).replace(self._key, "[REDACTED]")[:300]
            raise RuntimeError(
                f"OpenRouter Decisions returned HTTP {error.code}: {detail}; no reward assigned"
            ) from None
        except (URLError, TimeoutError) as error:
            raise RuntimeError(
                f"OpenRouter Decisions transport failed ({type(error).__name__}); no reward assigned"
            ) from None
        return result

    def check_access(self):
        result = self._post(
            {
                "model": self.settings["model"],
                "state": "Connection test only; no robot execution.",
                "questions": {
                    "ready": {
                        "type": "choice",
                        "instructions": "Select ok.",
                        "criteria": {"ok": "Connection test"},
                    }
                },
            }
        )
        if result.get("answers", {}).get("ready", {}).get("choice") != "ok":
            raise ValueError("Jev access check returned an invalid answer")

    def evaluate(self, request):
        started = time.monotonic()
        result = self._post(request)
        decision = parse_decision(result, self.settings, request)
        decision["latency_seconds"] = time.monotonic() - started
        return decision, result
