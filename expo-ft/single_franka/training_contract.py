"""Pin the trainable model schema separately from the deployed action contract."""

import json
import math
from pathlib import Path

from flax import traverse_util


def training_contract(config):
    model = config.model
    uses_lora = "lora" in model.paligemma_variant or "lora" in model.action_expert_variant
    return dict(
        version=1, paligemma_variant=model.paligemma_variant,
        action_expert_variant=model.action_expert_variant,
        action_horizon=model.action_horizon,
        trainable_policy=("non_lora_llm_frozen; adapters_and_all_outside_llm_trainable"
                          if uses_lora else "full_model"),
        zero_init_missing_lora_b=uses_lora,
    )


def bind_training_contract(directory, config, *, resuming):
    path = Path(directory) / "vla_training.json"
    expected = training_contract(config)
    if resuming:
        if not path.exists() or json.loads(path.read_text()) != expected:
            raise ValueError("VLA training schema changed; start a new run from SFT instead of resuming full-FT")
    else:
        path.write_text(json.dumps(expected, indent=2) + "\n")


def bind_sampling_contract(directory, *, autonomous_only, allow_missing, resuming):
    path = Path(directory) / "vla_sampling.json"
    expected = dict(version=2, autonomous_only=bool(autonomous_only),
                    complete_action_windows=bool(autonomous_only),
                    missing_success="skip_until_online_success" if allow_missing else "wait",
                    rl_readiness="replay_only" if allow_missing else "replay_and_vla")
    if resuming:
        if not path.exists() or json.loads(path.read_text()) != expected:
            raise ValueError("VLA sampling policy changed; start a new run instead of mixing supervision rules")
    else:
        path.write_text(json.dumps(expected, indent=2) + "\n")


def parameter_report(state, config):
    flat = traverse_util.flatten_dict(state.params.to_pure_dict(), sep="/")
    trainable = traverse_util.flatten_dict(
        state.params.filter(config.trainable_filter).to_pure_dict(), sep="/"
    )
    rows = []
    groups = {}
    for path, value in flat.items():
        group = "lora" if "lora" in path else "siglip" if "/img/" in path else "llm_base" if "/llm/" in path else "other"
        count = math.prod(value.shape)
        active = path in trainable
        row = dict(path=path, shape=list(value.shape), dtype=str(value.dtype),
                   parameters=count, trainable=active, group=group)
        rows.append(row)
        summary = groups.setdefault(group, dict(total=0, trainable=0))
        summary["total"] += count
        summary["trainable"] += count if active else 0
    return dict(contract=training_contract(config), groups=groups, leaves=rows)
