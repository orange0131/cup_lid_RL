import json
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from single_franka.data import load
from single_franka.model import Inputs, Outputs
from single_franka.schema import CAMERAS, JOINTS, PROMPT, observation


def test_single_arm_model_mapping_has_two_real_views_and_a_masked_slot():
    head = np.full((400, 640, 3), 72, np.uint8)
    wrist = np.full((530, 848, 3), 91, np.uint8)
    raw = observation(np.arange(7), head, wrist)
    raw["actions"] = np.tile(np.arange(7), (50, 1))
    mapped = Inputs()(raw)
    assert mapped["image_mask"] == {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "right_wrist_0_rgb": False,
    }
    assert not mapped["image"]["right_wrist_0_rgb"].any()
    assert mapped["image"]["base_0_rgb"].shape == (224, 224, 3)
    np.testing.assert_array_equal(mapped["state"], np.arange(7))
    assert Outputs()({"actions": np.zeros((50, 32))})["actions"].shape == (50, 7)


@pytest.fixture
def data(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    features = {
        key: {"shape": [7], "names": [n + ".position" for n in JOINTS]}
        for key in ("action", "observation.state")
    }
    info = {
        "codebase_version": "v2.1",
        "fps": 20,
        "features": features,
        "data_path": "data/{episode_index}.parquet",
        "video_path": "videos/{video_key}/{episode_index}.avi",
    }
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    (tmp_path / "meta/tasks.jsonl").write_text(json.dumps({"task": PROMPT}) + "\n")
    pq.write_table(
        pa.table({"observation.state": [[0.1] * 7, [0.2] * 7]}),
        tmp_path / "data/0.parquet",
    )
    for key in CAMERAS:
        path = tmp_path / "videos" / key
        path.mkdir(parents=True)
        video = cv2.VideoWriter(
            str(path / "0.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (32, 24)
        )
        video.write(np.full((24, 32, 3), 50, np.uint8))
        video.release()
    return tmp_path


def test_sft_data_provides_initialization_only_without_fabricating_success(data):
    rows = load(data, NS(language_instruction=PROMPT, seed_replay=False))
    assert len(rows) == 1 and not rows[0]["is_success"] and rows[0]["rewards"] == 0


def test_only_explicit_synthetic_validation_can_seed_a_software_fixture(data):
    with pytest.raises(ValueError, match="unlabelled SFT"):
        load(
            data,
            NS(
                language_instruction=PROMPT,
                seed_replay=True,
                synthetic_validation=False,
            ),
        )
    rows = load(
        data,
        NS(
            language_instruction=PROMPT,
            seed_replay=True,
            synthetic_validation=True,
            validation_frames=64,
        ),
    )
    assert (
        len(rows) == 64 and rows[-1]["dones"] and sum(r["rewards"] for r in rows) == 1
    )
    assert all(r['vla_eligible'] and not r['episode_human_assisted'] for r in rows)


def test_other_robot_joint_orders_are_rejected(data):
    path = data / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"]["action"]["names"].reverse()
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="order"):
        load(data, NS(language_instruction=PROMPT, seed_replay=False))
