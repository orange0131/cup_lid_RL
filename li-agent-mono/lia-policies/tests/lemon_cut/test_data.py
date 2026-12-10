import csv
from pathlib import Path

import pytest

from lia_policies.lemon_cut.data import PolicyData, load_trajectory


def test_baseline_is_portable_and_preserves_both_recordings(
    monkeypatch, tmp_path, assets
):
    monkeypatch.chdir(tmp_path)
    config_path, folder = assets
    data = PolicyData.load(config_path, data_dir=folder)
    assert data.config["command_id"] == "lemon_cut_sharpa_push_recut_v3"
    for key, recording in [
        ("cut_csv", data.trajectory),
        ("post_push_cut_csv", data.post_push_trajectory),
    ]:
        config = data.config[key]
        path = folder / Path(config["csv_paths"][0]).name
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert recording.joint_names == tuple(config["joint_mapping"])
        assert len(recording.points) == len(rows)
        for row, point in zip(rows, recording.points, strict=True):
            assert point.positions == tuple(
                float(row[name]) for name in config["joint_mapping"].values()
            )
            assert point.time_from_start_s == float(row["timestamp"])


@pytest.mark.parametrize(
    "raw",
    [
        "timestamp,a\n0,1\n0,2\n",
        "timestamp,a\n-1,1\n",
        "timestamp,a\n0,nan\n",
        "timestamp,a\ninf,1\n",
        "timestamp,a\n",
        "timestamp,b\n0,1\n",
        "timestamp,a,a\n0,1,2\n",
        "timestamp,a\n0,1,2\n",
    ],
)
def test_invalid_trajectory_is_rejected(raw):
    with pytest.raises(ValueError):
        load_trajectory(
            raw.encode(),
            {"timestamp_column": "timestamp", "joint_mapping": {"joint": "a"}},
        )


def test_missing_private_assets_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError, match="sharpa_4cut"):
        PolicyData.load(data_dir=tmp_path)


def test_edited_trajectory_can_be_loaded_without_updating_a_manifest(assets):
    config_path, folder = assets
    name = "sharpa_4cut_y3_gap4_5_5_nb.csv"
    path = folder / name
    rows = path.read_text().splitlines()
    values = rows[-1].split(",")
    values[1] = "0.123"
    rows[-1] = ",".join(values)
    path.write_text("\n".join(rows) + "\n")
    data = PolicyData.load(config_path, data_dir=folder)
    assert data.trajectory.points[-1].positions[0] == 0.123


def test_missing_supplementary_cut_prevents_loading(tmp_path, assets):
    config_path, folder = assets
    name = "sharpa_4cut_y3_gap4_5_5_nb.csv"
    (tmp_path / name).write_bytes((folder / name).read_bytes())
    with pytest.raises(FileNotFoundError, match="sharpa_post_push"):
        PolicyData.load(config_path, data_dir=tmp_path)


def test_csv_paths_are_relative_to_the_config_file(monkeypatch, tmp_path, assets):
    config_path, _ = assets
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    data = PolicyData.load(config_path)
    assert len(data.trajectory.points) == len(data.post_push_trajectory.points) == 3
