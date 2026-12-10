import numpy as np
import pytest

pytest.importorskip("jax")

from expo_ft.agents.alg.batch_utils import (
    prepare_actor_sampling_batch,
    prepare_actor_sampling_batch_delayed,
)


def test_pi05_bootstrap_tokens_follow_the_selected_next_observation():
    batch = {
        "next_image": {},
        "next_image_mask": {},
        "next_states": np.array([2.0]),
        "next_delayed_image": {},
        "next_delayed_image_mask": {},
        "next_delayed_states": np.array([1.0]),
        "tokenized_prompt": np.array([10]),
        "tokenized_prompt_mask": np.array([True]),
        "next_tokenized_prompt": np.array([20]),
        "next_tokenized_prompt_mask": np.array([True]),
        "next_delayed_tokenized_prompt": np.array([15]),
        "next_delayed_tokenized_prompt_mask": np.array([True]),
    }
    assert prepare_actor_sampling_batch(batch)["tokenized_prompt"].item() == 20
    assert prepare_actor_sampling_batch_delayed(batch)["tokenized_prompt"].item() == 15
