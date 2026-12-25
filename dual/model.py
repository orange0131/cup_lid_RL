"""EXPO-FT Sharpa recipe for the station's native 58D checkpoint."""

import dataclasses
import json
from pathlib import Path
import numpy as np
from .setup import IDENTITY, sha
from .replay import PROMPTS

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
FIELDS = ("observation/image", "observation/left_wrist_image", "observation/right_wrist_image")
DELTA = ((True,) * 7 + (False,) * 22) * 2
WINDOW = 8


def contract(root):
    path = Path(root) / "deployment_identity.json"
    if sha(path) != IDENTITY:
        raise ValueError("Wrong dual checkpoint")
    p = json.loads(path.read_text())["run_metadata"]["pi05-plan.json"]
    facts = p["config"]["dataset"]["inspection"]["facts"]
    v = p["vectors"]
    if not (
        v["fps"] == 30
        and tuple(facts["prompts"]) == PROMPTS
        and tuple(p["config"]["runtime"]["task_spec"]["action_supervision"]["delta_mask"]) == DELTA
        and [v["camera_roles"][f"observation.images.cam{i}"] for i in range(3)] == list(CAMERAS)
        and p["values"]["rtc_max_delay"] == 10
        and p["values"]["action_horizon"] == 50
    ):
        raise ValueError("Unexpected dual data contract")
    return p


@dataclasses.dataclass(frozen=True)
class Inputs:
    def __call__(self, data):
        state = np.array(data["observation/state"], np.float32, copy=True)
        prompt = str(data["prompt"])
        images = {key: np.asarray(data[name]) for key, name in zip(CAMERAS, FIELDS, strict=True)}
        if (
            state.shape != (58,)
            or not np.isfinite(state).all()
            or prompt not in PROMPTS
            or any(x.ndim != 3 or x.shape[-1] != 3 or x.dtype != np.uint8 for x in images.values())
        ):
            raise ValueError("Invalid 58D three-camera observation")
        out = dict(state=state, prompt=prompt, image=images, image_mask=dict.fromkeys(CAMERAS, np.True_))
        if "actions" in data:
            actions = np.array(data["actions"], np.float32, copy=True)
            if actions.shape[-2:] != (50, 58) or not np.isfinite(actions).all():
                raise ValueError("Invalid dual supervision")
            out["actions"] = actions
        return out


@dataclasses.dataclass(frozen=True)
class Outputs:
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"], np.float32)}


def get_config(name="pi05_dual_sharpa_expo_lora", *, assets_dir, **kwargs):
    from openpi import transforms
    from openpi.training import config as oc, optimizer
    from single_franka.rtc_model import ExpoRTCConfig

    values = contract(Path(assets_dir).parent)["values"]
    model = ExpoRTCConfig(
        pi05=True,
        action_dim=58,
        action_horizon=50,
        max_token_len=256,
        discrete_state_input=True,
        rtc_max_delay=10,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )

    @dataclasses.dataclass(frozen=True)
    class Data(oc.DataConfigFactory):
        delta_action_mask: tuple = DELTA
        physical_state_indices: tuple = tuple(range(58))

        def create(self, assets_dirs, model_config):
            base = self.create_base_config(assets_dirs, model_config)
            if not base.norm_stats or any(
                base.norm_stats[k].mean.shape != (58,) for k in ("actions", "state")
            ):
                raise ValueError("Expected 58D checkpoint normalization")
            return dataclasses.replace(
                base,
                data_transforms=transforms.Group(
                    inputs=[Inputs(), transforms.DeltaActions(DELTA)],
                    outputs=[transforms.AbsoluteActions(DELTA), Outputs()],
                ),
                model_transforms=oc.ModelTransformFactory(default_prompt=PROMPTS[0])(model_config),
                action_sequence_keys=("action",),
                prompt_from_task=True,
            )

    return oc.TrainConfig(
        name=name,
        model=model,
        freeze_filter=model.get_freeze_filter(),
        data=Data(
            repo_id="deployment/shaketea-subtask",
            assets=oc.AssetsConfig(assets_dir=str(assets_dir), asset_id=values["asset_id"]),
        ),
        lr_schedule=optimizer.CosineDecaySchedule(
            **{k: values[k] for k in ("warmup_steps", "peak_lr", "decay_steps", "decay_lr")}
        ),
        optimizer=optimizer.AdamW(
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=values["weight_decay"],
            clip_gradient_norm=values["clip_gradient_norm"],
        ),
        ema_decay=None,
        wandb_enabled=False,
    )


def recipe(root):
    from configs.model.expo_ft_pi_config import get_config as base

    cfg = base()
    cfg.pi05_config_name = "pi05_dual_sharpa_expo_lora"
    cfg.pi05_config_factory = "dual.model:get_config"
    cfg.pi05_weight_loader_path = str(root / "params")
    cfg.pi05_assets_dir = str(root / "assets")
    cfg.pi05_asset_id = contract(root)["values"]["asset_id"]
    cfg.pi05_config_kwargs = dict(assets_dir=cfg.pi05_assets_dir)
    cfg.edit_scale = 0.02
    cfg.freeze_pi05_encoder = True
    cfg.actor_success_only = cfg.vla_autonomous_only = cfg.vla_allow_missing = True
    cfg.action_dim, cfg.replan_steps = 58, WINDOW
    cfg.critic_update_loop = "host"
    return cfg
