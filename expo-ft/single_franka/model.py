"""Single-arm absolute and pinned RTC/delta model recipes."""

import dataclasses

import numpy as np

from .schema import vector


@dataclasses.dataclass(frozen=True)
class Inputs:
    def __call__(self, data):
        head, wrist = (
            np.asarray(data[key])
            for key in ("observation/image", "observation/wrist_image")
        )
        for image in (head, wrist):
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError("cap inputs require pre-letterboxed 224x224 RGB")
        result = {
            "state": vector(data["observation/state"]),
            "image": {
                "base_0_rgb": head,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": np.zeros_like(head),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
        }
        if "actions" in data:
            result["actions"] = vector(data["actions"])
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        return result


@dataclasses.dataclass(frozen=True)
class Outputs:
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"], dtype=np.float32)[..., :7]}


def get_config(
    name="pi05_single_franka_cap_expo",
    *,
    assets_dir,
    asset_id="cup_insert_v1_20hz_300ep",
    rtc_checkpoint=False,
    lora_finetune=False,
    **kwargs,
):
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.training import config as oc, optimizer

    values = None
    if rtc_checkpoint:
        from .rtc_model import ExpoRTCConfig, identity
        from pathlib import Path

        values = identity(Path(assets_dir).parent)
        if asset_id != values["asset_id"]:
            raise ValueError("RTC checkpoint requires its own delta normalization asset")
        Pi0Config = ExpoRTCConfig

    @dataclasses.dataclass(frozen=True)
    class Data(oc.DataConfigFactory):
        delta_action_mask: tuple = (True,) * 7 if rtc_checkpoint else ()

        def create(self, assets_dirs, model_config):
            return dataclasses.replace(
                self.create_base_config(assets_dirs, model_config),
                data_transforms=transforms.Group(
                    inputs=[
                        Inputs(),
                        *(
                            [transforms.DeltaActions(self.delta_action_mask)]
                            if self.delta_action_mask
                            else []
                        ),
                    ],
                    outputs=[
                        *(
                            [transforms.AbsoluteActions(self.delta_action_mask)]
                            if self.delta_action_mask
                            else []
                        ),
                        Outputs(),
                    ],
                ),
                model_transforms=oc.ModelTransformFactory()(model_config),
                action_sequence_keys=("action",),
                prompt_from_task=True,
            )

    model = Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=50,
        max_token_len=256,
        discrete_state_input=True,
        paligemma_variant="gemma_2b_lora" if lora_finetune else "gemma_2b",
        action_expert_variant="gemma_300m_lora" if lora_finetune else "gemma_300m",
        **({"rtc_max_delay": 10} if rtc_checkpoint else {}),
    )
    return oc.TrainConfig(
        name=name,
        model=model,
        data=Data(
            repo_id="single_franka/cup_grasping_v1",
            assets=oc.AssetsConfig(assets_dir=assets_dir, asset_id=asset_id),
        ),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        wandb_enabled=False,
        lr_schedule=optimizer.CosineDecaySchedule(
            **(
                {
                    key: values[key]
                    for key in ("warmup_steps", "peak_lr", "decay_steps", "decay_lr")
                }
                if values
                else dict(
                    warmup_steps=250, peak_lr=2.5e-5, decay_steps=7500, decay_lr=2.5e-6
                )
            )
        ),
        **(
            {
                "optimizer": optimizer.AdamW(
                    b1=0.9,
                    b2=0.95,
                    eps=1e-8,
                    weight_decay=values["weight_decay"],
                    clip_gradient_norm=values["clip_gradient_norm"],
                )
            }
            if values
            else {}
        ),
    )
