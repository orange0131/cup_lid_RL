import os
from pathlib import Path

from configs.model.expo_ft_pi_config import get_config as base_config


def get_config():
    cfg = base_config()
    checkpoint = Path(os.environ["EXPO_SFT_CHECKPOINT"]).resolve()
    cfg.pi05_config_name = "pi05_single_franka_cap_expo"
    cfg.pi05_config_factory = "single_franka.model:get_config"
    cfg.pi05_weight_loader_path = str(checkpoint / "params")
    cfg.pi05_assets_dir = str(checkpoint / "assets")
    cfg.pi05_asset_id = "cup_insert_v1_20hz_300ep"
    cfg.pi05_config_kwargs = dict(
        assets_dir=cfg.pi05_assets_dir, asset_id=cfg.pi05_asset_id
    )
    cfg.actor_success_only = True
    cfg.freeze_pi05_encoder = True
    return cfg
