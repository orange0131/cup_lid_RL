"""Conservative, forward-only phase transitions from fresh observations."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PhaseTransitionSettings:
    tau_s: float = 0.4
    threshold: float = 0.75
    completion_threshold: float = 0.85
    margin: float = 0.20
    min_dwell_s: tuple[float, ...] = (2.0, 2.0, 2.0, 2.0, 2.0)
    sustain_s: float = 1.0
    completion_sustain_s: float = 1.5
    min_observations: int = 3
    max_gap_s: float = 1.5

    def __post_init__(self):
        for name in ("tau_s", "sustain_s", "completion_sustain_s", "max_gap_s"):
            value = getattr(self, name)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("threshold", "completion_threshold", "margin"):
            value = getattr(self, name)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or not 0 < value <= 1):
                raise ValueError(f"{name} must be in (0, 1]")
        if (not isinstance(self.min_observations, int) or isinstance(self.min_observations, bool)
                or self.min_observations < 3):
            raise ValueError("min_observations must be an integer >= 3")
        dwell = self.min_dwell_s
        if isinstance(dwell, (int, float)) and not isinstance(dwell, bool):
            dwell = (dwell,) * 5
        if (not isinstance(dwell, (list, tuple)) or len(dwell) != 5
                or any(not isinstance(v, (int, float)) or isinstance(v, bool)
                       or not math.isfinite(v) or v < 0 for v in dwell)):
            raise ValueError("min_dwell_s must contain five finite nonnegative durations")
        object.__setattr__(self, "min_dwell_s", tuple(float(v) for v in dwell))


@dataclass(frozen=True)
class PhaseTransitionResult:
    phase: int
    previous_phase: int
    changed: bool
    raw_probabilities: tuple[float, ...]
    smoothed_probabilities: tuple[float, ...]
    candidate_duration_s: float
    candidate_count: int
    phase_elapsed_s: float
    reason: str


class PhaseTransitionGate:
    """Only accept sustained evidence for the adjacent phase, ending at class 5.

    ``observation_time`` is the monotonic reference time of a new synchronized
    observation, not inference completion time. Duplicate frames cannot vote.
    Invalid input raises ValueError so a caller can hold/stop the robot.
    """

    def __init__(self, settings: PhaseTransitionSettings | None = None):
        self.settings = settings or PhaseTransitionSettings()
        self.phase = 0
        self._previous_time = None
        self._entered_at = None
        self._smoothed = None
        self._candidate_since = None
        self._candidate_count = 0

    def update(self, probabilities, observation_time: float) -> PhaseTransitionResult:
        try:
            raw = tuple(float(v) for v in probabilities)
            timestamp = float(observation_time)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Expected six probabilities and a finite observation_time") from exc
        if (len(raw) != 6 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in raw)
                or not math.isclose(sum(raw), 1.0, rel_tol=0, abs_tol=1e-3)):
            raise ValueError("Expected six finite normalized probabilities in [0, 1]")
        if not math.isfinite(timestamp):
            raise ValueError("observation_time must be finite")
        if self._previous_time is not None and timestamp < self._previous_time:
            raise ValueError("observation_time moved backwards")
        raw = tuple(v / sum(raw) for v in raw)
        previous_phase = self.phase
        if self._entered_at is None:
            self._entered_at = timestamp
        elapsed = timestamp - self._entered_at

        def result(reason, duration=0.0, count=None, smoothed=None):
            return PhaseTransitionResult(
                self.phase, previous_phase, self.phase != previous_phase, raw,
                smoothed if smoothed is not None else self._smoothed or raw,
                duration, self._candidate_count if count is None else count, elapsed, reason,
            )

        if self._previous_time == timestamp:
            duration = 0.0 if self._candidate_since is None else timestamp - self._candidate_since
            return result("duplicate_observation", duration)
        gap = (self._previous_time is not None
               and timestamp - self._previous_time > self.settings.max_gap_s)
        if gap:
            self._smoothed = None
            self._candidate_since = None
            self._candidate_count = 0
        if self._smoothed is None:
            self._smoothed = raw
        else:
            alpha = -math.expm1(-(timestamp - self._previous_time) / self.settings.tau_s)
            self._smoothed = tuple(a + alpha * (b - a) for a, b in zip(self._smoothed, raw))
        self._previous_time = timestamp
        if self.phase == 5:
            return result("complete")
        next_phase = self.phase + 1
        threshold = self.settings.completion_threshold if next_phase == 5 else self.settings.threshold
        sustain = self.settings.completion_sustain_s if next_phase == 5 else self.settings.sustain_s
        other_probability = max(p for i, p in enumerate(self._smoothed) if i != next_phase)
        confident = (self._smoothed[next_phase] >= threshold
                     and self._smoothed[next_phase] - other_probability >= self.settings.margin)
        if elapsed < self.settings.min_dwell_s[self.phase] or not confident:
            self._candidate_since = None
            self._candidate_count = 0
            return result("minimum_dwell" if elapsed < self.settings.min_dwell_s[self.phase]
                          else "insufficient_confidence")
        if self._candidate_since is None:
            self._candidate_since = timestamp
        self._candidate_count += 1
        duration = timestamp - self._candidate_since
        if duration + 1e-9 < sustain or self._candidate_count < self.settings.min_observations:
            return result("observation_gap" if gap else "confirming", duration)
        evidence, count = self._smoothed, self._candidate_count
        self.phase = next_phase
        self._entered_at = timestamp
        self._smoothed = None
        self._candidate_since = None
        self._candidate_count = 0
        return result("transition" if next_phase < 5 else "complete", duration, count, evidence)
