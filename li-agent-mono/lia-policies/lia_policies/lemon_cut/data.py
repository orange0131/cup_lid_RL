"""Task configuration and recorded joint trajectories."""

import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TrajectoryPoint:
    time_from_start_s: float
    positions: tuple[float, ...]


@dataclass(frozen=True)
class RecordedTrajectory:
    joint_names: tuple[str, ...]
    points: tuple[TrajectoryPoint, ...]


def load_trajectory(raw: bytes, config: dict) -> RecordedTrajectory:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    fields = reader.fieldnames
    mapping = config["joint_mapping"]
    timestamp_column = config["timestamp_column"]
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("CSV header is empty or duplicated")
    if not set((timestamp_column, *mapping.values())) <= set(fields):
        raise ValueError("CSV missing time/joint columns")
    points = []
    previous = -1.0
    for line, row in enumerate(reader, 2):
        if None in row or None in row.values():
            raise ValueError(f"CSV row {line}: wrong column count")
        seconds = float(row[timestamp_column])
        positions = tuple(float(row[column]) for column in mapping.values())
        if not math.isfinite(seconds) or seconds < 0 or seconds <= previous:
            raise ValueError(
                f"CSV row {line}: time must be finite, nonnegative and increasing"
            )
        if not all(math.isfinite(value) for value in positions):
            raise ValueError(f"CSV row {line}: nonfinite positions")
        points.append(TrajectoryPoint(seconds, positions))
        previous = seconds
    if not points:
        raise ValueError("CSV trajectory is empty")
    return RecordedTrajectory(tuple(mapping), tuple(points))


@dataclass(frozen=True)
class PolicyData:
    config: dict
    trajectory: RecordedTrajectory
    post_push_trajectory: RecordedTrajectory

    @classmethod
    def load(cls, path=None, *, data_dir=None):
        path = (
            Path(path or Path(__file__).parent / "config/four_cut.yaml")
            .expanduser()
            .resolve()
        )
        config = yaml.safe_load(path.read_text())
        recordings = []
        for key in ("cut_csv", "post_push_cut_csv"):
            csv_path = Path(config[key]["csv_paths"][0]).expanduser()
            csv_path = (
                Path(data_dir).expanduser() / csv_path.name
                if data_dir is not None
                else path.parent / csv_path
            )
            recordings.append(load_trajectory(csv_path.read_bytes(), config[key]))
        return cls(config, *recordings)
