import json

import flax.nnx as nnx
import jax
import numpy as np
import pytest

from single_franka.model import get_config
from single_franka.training_contract import bind_training_contract
from expo_ft.utils.train_utils import FlexibleCheckpointWeightLoader


def config():
    return get_config(assets_dir="/unused", lora_finetune=True)


def test_both_gemma_bases_freeze_but_lora_siglip_and_external_projections_train():
    cfg = config()
    assert cfg.model.paligemma_variant == "gemma_2b_lora"
    assert cfg.model.action_expert_variant == "gemma_300m_lora"
    trainable = nnx.filterlib.to_predicate(cfg.trainable_filter)
    value = nnx.Param(np.ones(1, np.float32))
    for expert in ("q_einsum", "q_einsum_1"):
        path = ("PaliGemma", "llm", "layers", "attn", expert)
        assert not trainable(path + ("w",), value)
        assert trainable(path + ("lora_a",), value)
        assert trainable(path + ("lora_b",), value)
    assert not trainable(("PaliGemma", "llm", "embedder", "input_embedding"), value)
    for path in [
        ("PaliGemma", "img", "Transformer", "kernel"),
        ("PaliGemma", "img", "head", "kernel"),
        ("action_in_proj", "kernel"), ("action_out_proj", "kernel"),
        ("time_mlp_in", "kernel"), ("time_mlp_out", "kernel"),
    ]:
        assert trainable(path, value), path


def test_full_sft_restore_preserves_base_and_zeroes_only_new_adapter_b(monkeypatch):
    source = {"w": np.arange(6, dtype=np.float32).reshape(2, 3)}
    monkeypatch.setattr("expo_ft.utils.train_utils._restore_pi05_params", lambda _: source)
    shape = dict(w=jax.ShapeDtypeStruct((2, 3), np.float32),
                 lora_a=jax.ShapeDtypeStruct((2, 1), np.float32),
                 lora_b=jax.ShapeDtypeStruct((1, 3), np.float32))
    result = FlexibleCheckpointWeightLoader("unused", zero_init_missing_lora=True).load(shape)
    np.testing.assert_array_equal(result["w"], source["w"])
    assert isinstance(result["lora_a"], jax.ShapeDtypeStruct)
    np.testing.assert_array_equal(result["lora_b"], np.zeros((1, 3)))
    x = np.array([[2.0, 3.0]], np.float32)
    np.testing.assert_array_equal(x @ result["w"] + x @ np.ones((2, 1)) @ result["lora_b"], x @ source["w"])
    source["lora_b"] = np.full((1, 3), 0.25, np.float32)
    resumed = FlexibleCheckpointWeightLoader("unused", zero_init_missing_lora=True).load(shape)
    np.testing.assert_array_equal(resumed["lora_b"], source["lora_b"])


def test_new_schema_rejects_old_full_ft_resume_and_roundtrips_lora(tmp_path):
    with pytest.raises(ValueError, match="new run"):
        bind_training_contract(tmp_path, config(), resuming=True)
    bind_training_contract(tmp_path, config(), resuming=False)
    bind_training_contract(tmp_path, config(), resuming=True)
    path = tmp_path / "vla_training.json"
    row = json.loads(path.read_text())
    row["paligemma_variant"] = "gemma_2b"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="schema changed"):
        bind_training_contract(tmp_path, config(), resuming=True)
