from pathlib import Path
import os

from configs.model.expo_single_franka import get_config as base_config
from single_franka.rtc_model import identity


def get_config():
    cfg = base_config()
    cfg.edit_scale = 0.02
    checkpoint = Path(os.environ["EXPO_SFT_CHECKPOINT"])
    values = identity(checkpoint)
    cfg.pi05_config_name = "pi05_single_franka_rtc_expo_lora"
    cfg.pi05_asset_id = values["asset_id"]
    cfg.pi05_config_kwargs = dict(
        assets_dir=str(checkpoint / "assets"),
        asset_id=values["asset_id"],
        rtc_checkpoint=True,
        lora_finetune=True,
    )
    # This controls shared-prefix candidate sampling, not the optimizer's
    # trainable parameters. SigLIP remains trainable via get_freeze_filter().
    cfg.freeze_pi05_encoder = True
    cfg.vla_autonomous_only = True
    cfg.vla_allow_missing = True
    return cfg
