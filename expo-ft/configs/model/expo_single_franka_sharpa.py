import os
from pathlib import Path

from configs.model.expo_ft_pi_config import get_config as base_config
from single_franka.sharpa_model import read_contract


def get_config():
    cfg = base_config()
    root = Path(os.environ["EXPO_SFT_CHECKPOINT"])
    contract = read_contract(root)
    cfg.pi05_config_name = "pi05_sharpa_expo_lora"
    cfg.pi05_config_factory = "single_franka.sharpa_rl:get_config"
    cfg.pi05_weight_loader_path = str(root / "params")
    cfg.pi05_assets_dir, cfg.pi05_asset_id = str(root / "assets"), contract.asset_id
    cfg.pi05_config_kwargs = dict(
        assets_dir=cfg.pi05_assets_dir, asset_id=contract.asset_id, lora_finetune=True
    )
    cfg.edit_scale = 0.02
    cfg.freeze_pi05_encoder = True
    cfg.actor_success_only = cfg.vla_autonomous_only = cfg.vla_allow_missing = True
    cfg.action_dim, cfg.replan_steps = 29, 8
    cfg.critic_update_loop = "host"
    return cfg
