"""Pi05 adaptations kept outside the original EXPO-FT sources."""
from contextvars import ContextVar
from pathlib import Path

import numpy as np

from expo_ft.agents.vla.pi05 import Pi05Agent, _jitted_pack_observation
from openpi.training import config as cfg
from openpi.models.pi0_config import Pi0Config
from openpi import transforms
from openpi.shared import normalize

from .transforms import FrankaInputs, FrankaOutputs


def franka_config(norm_path, horizon=50):
    """54D, two-arm delta / absolute-hand profile from Lia's pi05_car contract.

    Check against the original SFT config before deployment. --config-factory
    accepts that original config if it has additional preprocessing.
    """
    model = Pi0Config(pi05=True, action_dim=54, action_horizon=horizon,
                      paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    data = cfg.DataConfig(
        norm_stats=normalize.deserialize_json(Path(norm_path).read_text()),
        use_quantile_norm=True,
        data_transforms=transforms.Group(inputs=[FrankaInputs()], outputs=[FrankaOutputs()]),
        model_transforms=cfg.ModelTransformFactory()(model),
    )
    from openpi.training.optimizer import CosineDecaySchedule
    return cfg.TrainConfig(name="franka_wuji_online", model=model, data=FixedData(data),
                           freeze_filter=model.get_freeze_filter(), ema_decay=None,
                           lr_schedule=CosineDecaySchedule(warmup_steps=0, peak_lr=2.5e-5,
                                                          decay_steps=100000, decay_lr=2.5e-5))


class FixedData:
    def __init__(self, config):
        self.config = config

    def create(self, assets_dirs, model_config):
        return self.config


class FrankaPi05(Pi05Agent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._origin = ContextVar("franka_pi05_normalized_origin")

    def transform(self, raw):
        return self.input_model_transforms(self.input_transforms(raw))

    def process_raw_inputs(self, raw_observations, action_dim, resize_size, normalize=True):
        if not normalize:
            raise ValueError("online inference requires normalization")
        raw = {k: np.asarray(v).copy() for k, v in raw_observations.items()}
        raw["actions"] = np.zeros((self.model_config.action_horizon, action_dim), dtype=np.float32)
        inputs = self.transform(raw)
        self._origin.set(np.asarray(inputs["state"]).copy())
        packed = _jitted_pack_observation(inputs)
        return {k: packed.get(k) for k in ("image", "image_mask", "state", "tokenized_prompt",
                                          "tokenized_prompt_mask", "token_ar_mask", "token_loss_mask")}

    def process_transformed_outputs(self, transformed_actions, unnormalize=True):
        if not unnormalize:
            raise ValueError("robot outputs must be unnormalized")
        origin = self._origin.get()
        n = transformed_actions.shape[0]
        padded = np.asarray(self._pad_actions(transformed_actions.reshape(n, -1)))
        return np.stack([self.output_transforms({"state": origin.copy(), "actions": action.copy()})["actions"]
                         for action in padded])
