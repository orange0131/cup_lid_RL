import json
from pathlib import Path

import numpy as np
import pytest

from single_franka.motion_reward import apply_motion_reward, bind_reward_version


SETTINGS = json.loads(
    (
        Path(__file__).parents[1] / "configs/reward/two_lid_sharpa.motion.json"
    ).read_text()
)


def episode(arm, hand, *, human=False):
    return [
        dict(
            actions=np.concatenate((q, h)),
            rewards=float(i == len(arm) - 1),
            is_hil=human,
            action_metadata=dict(
                control_source="human" if human else "policy",
                control_epoch=0,
                action_source="submitted_trajectory_reference",
                reference_at_monotonic_s=10 + i / 30,
            ),
        )
        for i, (q, h) in enumerate(zip(arm, hand))
    ]


def test_two_minute_cost_is_bounded_and_arm_cost_is_not_diluted_by_hand():
    arm = np.tile((np.arange(3600) % 2)[:, None], (1, 7))
    rows = episode(arm, np.zeros((3600, 22)))
    result, metrics = apply_motion_reward(rows, SETTINGS)
    assert 0.099 < metrics["reward/motion_penalty"] <= 0.1
    assert sum(row["rewards"] for row in result) == pytest.approx(
        1 - metrics["reward/motion_penalty"]
    )
    assert metrics["motion/evaluated_steps"] == 3599


def test_finger_closing_and_human_takeover_do_not_earn_arm_motion_penalties():
    alternate = np.arange(20) % 2
    rows = episode(np.zeros((20, 7)), np.tile(alternate[:, None], (1, 22)))
    assert apply_motion_reward(rows, SETTINGS)[1]["reward/motion_penalty"] == 0
    rows = episode(np.tile(alternate[:, None], (1, 7)), np.zeros((20, 22)), human=True)
    assert apply_motion_reward(rows, SETTINGS)[1]["reward/motion_penalty"] == 0


def test_old_reward_cannot_resume_under_new_schema(tmp_path):
    bind_reward_version(tmp_path, {}, resuming=False)
    with pytest.raises(ValueError, match="saved replay"):
        bind_reward_version(tmp_path, SETTINGS, resuming=True)
    rows = episode(np.zeros((2, 7)), np.zeros((2, 22)))
    rows[0]["actions"] = np.zeros(7)
    with pytest.raises(ValueError, match="29-joint"):
        apply_motion_reward(rows, SETTINGS)
