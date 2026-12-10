import csv
import io
from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from lia_policies.lemon_cut.data import PolicyData


@pytest.fixture
def assets(tmp_path):
    root = files("lia_policies.lemon_cut")
    config = yaml.safe_load((root / "config/four_cut.yaml").read_text())
    folder = tmp_path / "data"
    folder.mkdir()
    for key in ("cut_csv", "post_push_cut_csv"):
        spec = config[key]
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow([spec["timestamp_column"], *spec["joint_mapping"].values()])
        for index in range(3):
            writer.writerow([index / 10, *[index / 1000] * 14])
        raw = stream.getvalue().encode()
        name = Path(spec["csv_paths"][0]).name
        (folder / name).write_bytes(raw)
        spec["csv_paths"] = ["data/" + name]
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path, folder


@pytest.fixture
def data(assets):
    path, folder = assets
    return PolicyData.load(path, data_dir=folder)
