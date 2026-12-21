"""Frozen pi05 plus an explicitly pinned, bounded IQL correction."""

import os
from pathlib import Path
import numpy as np
from .setup import IDENTITY, sha
from .replay import PROMPTS


def verify(meta):
    if meta.get("dual_policy") != os.environ.get("DUAL_POLICY", "base"):
        raise ValueError("Local editor version mismatch")
    if meta["train_rtc"]["record_sha256"] != IDENTITY:
        raise ValueError("Unexpected deployment identity")


def correct(actions, state, prompt, prefix, weights):
    x = np.r_[state, np.eye(3)[PROMPTS.index(prompt)]].astype(np.float32)
    for i in range(3):
        x = np.tanh(weights[f"{i * 2}.weight"] @ x + weights[f"{i * 2}.bias"])
    result = np.array(actions, copy=True)
    # Only adjust the uncommitted suffix. Ramp in the learned one-step target.
    proposal = state + x * 0.1
    diff = np.clip(proposal - result[prefix], -0.002, 0.002)
    ramp = np.minimum(np.arange(1, 51 - prefix) / 5, 1)
    result[prefix:] += ramp[:, None] * diff
    if not np.isfinite(result).all():
        raise ValueError("Invalid correction")
    return result


class Editor:
    def __init__(self, base, weights):
        self.received_ns = None
        self.base = base
        self.weights = weights

    def infer(self, obs, **kwargs):
        state = np.array(obs["observation/state"], copy=True)
        prompt = obs["prompt"]
        self.base.received_ns = self.received_ns
        result = self.base.infer(obs, **kwargs)
        context = kwargs.get("rtc_context")
        if context is not None:
            result["actions"] = correct(
                result["actions"], state, prompt, context.inference_delay_steps, self.weights
            )
        return result


def attach(base, meta):
    version = os.environ.get("DUAL_POLICY", "base")
    meta["dual_policy"] = version
    verify(meta)
    if version == "base":
        return base
    file = Path(os.environ["DUAL_EDITOR"])
    if sha(file) != version:
        raise ValueError("Invalid editor digest")
    with np.load(file, allow_pickle=False) as archive:
        if archive["identity"].item() != IDENTITY:
            raise ValueError("Editor checkpoint mismatch")
        return Editor(base, dict(archive))
