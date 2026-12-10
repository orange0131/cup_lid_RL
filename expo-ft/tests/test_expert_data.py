import json
import os
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from openpi import transforms

from expo_ft.agents.alg.batch_utils import prepare_vla_supervision
from expo_ft.agents.vla.pi05 import Pi05Agent
from single_franka.expert_data import (
    SuccessExpertPool,
    bind_expert_contract,
    select_latest,
    validate_mix,
)
from single_franka.model import get_config
from single_franka.rtc_model import identity
from single_franka.schema import CAMERAS, JOINTS, PROMPT, letterbox


@pytest.fixture(scope="module")
def config():
    root = Path(
        os.environ.get("EXPO_SFT_CHECKPOINT", ".deploy/checkpoints/pi05_single_RTC")
    )
    values = identity(root)
    return get_config(
        assets_dir=str(root / "assets"),
        asset_id=values["asset_id"],
        rtc_checkpoint=True,
    )


@pytest.fixture
def recorded(tmp_path):
    root = tmp_path / "source"
    (root / "meta").mkdir(parents=True)
    info = dict(
        codebase_version="v2.1",
        fps=20,
        total_episodes=3,
        chunks_size=1000,
        data_path="data/{episode_index:06d}.parquet",
        video_path="videos/{video_key}/{episode_index:06d}.mp4",
        features={
            key: dict(shape=[7], names=[n + ".position" for n in JOINTS])
            for key in ("observation.state", "action")
        },
    )
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/tasks.jsonl").write_text(
        json.dumps(dict(task_index=0, task=PROMPT)) + "\n"
    )
    episodes = []
    for ep, start in enumerate((20_000_000_000, 30_000_000_000, 10_000_000_000)):
        n = 52 + ep
        states = np.arange(n * 7, dtype=np.float32).reshape(n, 7) * 0.001
        actions = np.concatenate([states[1:], states[-1:]])
        times = start + np.arange(n) * 50_000_000
        table = pa.table(
            {
                "observation.state": states.tolist(),
                "action": actions.tolist(),
                "frame_index": np.arange(n),
                "episode_index": np.full(n, ep),
                "timestamp": np.arange(n, dtype=np.float32) / 20,
                "source_timestamp_ns": times,
            }
        )
        path = root / f"data/{ep:06d}.parquet"
        path.parent.mkdir(exist_ok=True)
        pq.write_table(table, path)
        for camera in CAMERAS:
            path = root / f"videos/{camera}/{ep:06d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (16, 12)
            )
            assert writer.isOpened()
            for frame in range(n):
                image = np.zeros((12, 16, 3), np.uint8)
                image[:] = (frame + 30, 70, 160)
                writer.write(image)
            writer.release()
        episodes.append(
            dict(
                episode_index=ep,
                length=n,
                source_start_ns=int(times[0]),
                source_end_ns=int(times[-1]),
                tasks=[PROMPT],
                task_index=0,
            )
        )
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(ep) + "\n" for ep in episodes)
    )
    return root


def test_latest_means_capture_time_not_episode_number_or_copy_time(recorded):
    selection = select_latest(recorded, count=2)
    assert [ep["episode_index"] for ep in selection["episodes"]] == [0, 1]
    assert selection["total_frames"] == 105
    assert selection["eligible_windows"] == 7


def test_pool_uses_full_sft_delta_windows_and_keeps_sources_unchanged(recorded, config):
    manifest = select_latest(recorded, count=2)
    pool = SuccessExpertPool(manifest, config)
    saved_actions = pool.episodes[0]["actions"].copy()
    sample = pool._sample_window(
        2
    )  # Last valid window of episode 0; never crosses into 1.
    again = pool._sample_window(2)
    data = config.data.create(config.assets_dirs, config.model)
    unnormalized = transforms.Unnormalize(
        data.norm_stats, use_quantiles=data.use_quantile_norm
    )({"actions": sample["actions"][..., :7], "state": sample["state"][:7]})
    absolute = unnormalized["actions"] + unnormalized["state"]
    np.testing.assert_allclose(absolute, saved_actions[2:52], atol=2e-6)
    np.testing.assert_array_equal(pool.episodes[0]["actions"], saved_actions)
    np.testing.assert_array_equal(again["actions"], sample["actions"])
    cap = cv2.VideoCapture(str(recorded / f"videos/{CAMERAS[0]}/000000.mp4"))
    for _ in range(3):
        ok, frame = cap.read()
    cap.release()
    assert ok
    expected = (
        letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).astype(np.float32) / 127.5 - 1
    )
    np.testing.assert_allclose(sample["image"]["base_0_rgb"], expected)
    batch = pool.sample(16)
    assert batch["actions"].shape == (16, 50, 32)
    assert batch["state"].shape == (16, 32)
    assert batch["tokenized_prompt"].shape == (16, 256)
    assert not batch["image_mask"]["right_wrist_0_rgb"].any()
    assert not {"rewards", "dones", "masks", "next_state", "is_hil"}.intersection(batch)
    actor = Pi05Agent.__new__(Pi05Agent)
    actor.model_config, actor.action_dim = config.model, 7
    observation, actions = actor.prepare_batch_for_actor(
        prepare_vla_supervision(batch, 32, 7, 50)
    )
    assert observation.state.shape == (16, 32)
    assert actions.shape == (16, 50, 32)
    np.testing.assert_array_equal(actions[..., :7], batch["actions"][..., :7])
    assert select_latest(recorded, count=2) == manifest


def test_resume_pins_selection_mix_and_normalization(recorded, tmp_path):
    manifest = select_latest(
        recorded, count=2, model_contract={"normalization_sha256": "one"}
    )
    run = tmp_path / "run"
    run.mkdir()
    settings = dict(expert_batch_size=16, online_success_batch_size=48)
    bind_expert_contract(run, manifest, settings, resuming=False)
    bind_expert_contract(run, manifest, settings, resuming=True)
    for changed, mix in (
        (manifest, {**settings, "expert_batch_size": 32}),
        ({**manifest, "model_contract": {"normalization_sha256": "two"}}, settings),
        (None, None),
    ):
        with pytest.raises(ValueError, match="start a new EXPO_RUN_NAME"):
            bind_expert_contract(run, changed, mix, resuming=True)
    empty = tmp_path / "old_run"
    empty.mkdir()
    with pytest.raises(ValueError, match="start a new EXPO_RUN_NAME"):
        bind_expert_contract(empty, manifest, settings, resuming=True)


def test_changed_files_and_wrong_action_semantics_are_rejected(recorded, config):
    manifest = select_latest(recorded, count=2)
    path = recorded / "data/000000.parquet"
    table = pq.read_table(path)
    columns = table.to_pydict()
    columns["action"][0][0] += 0.1
    pq.write_table(pa.table(columns), path)
    with pytest.raises(ValueError, match="source changed"):
        SuccessExpertPool(manifest, config)
    with pytest.raises(ValueError, match="next-state SFT semantics"):
        SuccessExpertPool(select_latest(recorded, count=2), config)


@pytest.mark.parametrize("latest_episodes", [20, 50])
def test_fixed_experiment_rejects_other_mixtures_and_rl_seed(latest_episodes):
    settings = dict(
        enabled=True,
        latest_episodes=latest_episodes,
        expert_batch_size=16,
        online_success_batch_size=48,
    )
    args = dict(
        batch_size=64,
        offline_ratio=0,
        actor_success_only=True,
        model_cls="EXPOLearner",
        seed_replay=False,
    )
    assert validate_mix(settings, **args) == settings
    for count in (0, -1, 20.5, "20", True):
        with pytest.raises(ValueError, match="positive integer"):
            validate_mix({**settings, "latest_episodes": count}, **args)
    for changes in (
        dict(batch_size=8),
        dict(offline_ratio=0.25),
        dict(seed_replay=True),
        dict(actor_success_only=False),
        dict(model_cls="RealTimeEXPOFTLearner"),
    ):
        with pytest.raises(ValueError):
            validate_mix(settings, **{**args, **changes})
    assert validate_mix(dict(enabled=False), **args) is None
