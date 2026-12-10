"""Lightweight view of a pi05 train state for rollout inference."""
import dataclasses


def inference_state(state):
    # _bind_model consumes params, not EMA. Preserve that policy choice and leave
    # the learner's original state intact; optimizer moments never enter rollout.
    return dataclasses.replace(state, opt_state=(), ema_params=None)
