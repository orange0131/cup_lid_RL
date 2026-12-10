"""Committed action-prefix protocol for the checkpoint-bound Sharpa service."""

import math

import numpy as np

from .transport import SingleFrankaClient


class SharpaPrefixClient(SingleFrankaClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.context_provider = None
        contract = self.metadata.get("contract", {})
        self.rtc_prefix_enabled = contract.get("rtc_prefix_protocol") == 1
        try:
            if "rtc_prefix_protocol" in contract and not self.rtc_prefix_enabled:
                raise ValueError("unsupported Sharpa prefix protocol")
            if self.rtc_prefix_enabled:
                self.inference_budget_s = float(contract["rtc_inference_budget_s"])
                if (
                    contract.get("rtc_prefix_max_steps") != 10
                    or not math.isfinite(self.inference_budget_s)
                    or not 0 < self.inference_budget_s < 10 / 30 - 0.05
                ):
                    raise ValueError("invalid Sharpa prefix timing contract")
        except BaseException:
            self.close()
            raise

    def infer_with_context(self, request, receipt):
        if not self.rtc_prefix_enabled:
            return self.infer(request)
        context = (
            self.context_provider(receipt, self.inference_budget_s)
            if self.context_provider is not None
            else dict(protocol=1, has_previous=False)
        )
        context = {**context, "source_state_time_s": receipt["source_state_time_s"]}
        length = context["delay_steps"] if context["has_previous"] else 0
        if type(length) is not int or not 0 <= length <= 10:
            raise ValueError(
                "required committed prefix exceeds the checkpoint's 10-step training range"
            )
        receipt["rtc_prefix_request"] = dict(context)
        result = self.infer({**request, "rtc_prefix_context": context})
        info = result.get("rtc_prefix", {})
        expected = dict(
            protocol=1,
            algorithm="trained_clean_prefix",
            conditioned=context["has_previous"],
            prefix_length=length,
            source_state_time_s=context["source_state_time_s"],
            source_inference_id=context.get("source_inference_id") if length else None,
        )
        if any(info.get(key) != value for key, value in expected.items()):
            raise ValueError("missing or mismatched Sharpa prefix acknowledgement")
        if length:
            reference = np.asarray(context["reference_actions"])
            actions = np.asarray(result["actions"])
            if (
                reference.shape != (50, 29)
                or actions.shape != (50, 29)
                or not np.isfinite(actions).all()
                or not np.isfinite(reference).all()
                or np.max(abs(actions[:length] - reference[:length])) > 1e-4
            ):
                raise ValueError(
                    "returned prefix differs from the committed absolute reference"
                )
        return result
