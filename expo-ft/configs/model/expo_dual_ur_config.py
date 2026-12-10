"""EXPO initialization from the arm-only 17500 SFT policy."""
import os
from pathlib import Path
from configs.model.expo_ft_pi_config import get_config as base_config


def get_config():
    c = base_config()
    checkpoint = Path(os.environ.get('EXPO_SFT_CHECKPOINT', Path(__file__).resolve().parents[2] / '17500')).resolve()
    c.pi05_config_name = 'pi05_dual_ur_arm12_full'
    c.pi05_config_factory = 'dual_ur.model:get_config'
    c.pi05_weight_loader_path = str(checkpoint / 'params')
    c.pi05_assets_dir = str(checkpoint / 'assets')
    c.pi05_asset_id = 'ur_o30/lemon_wrist_nextstate_no_stationary'
    c.pi05_config_kwargs = dict(repo_id=c.pi05_asset_id, assets_dir=c.pi05_assets_dir,
                               asset_id=c.pi05_asset_id)
    c.freeze_pi05_encoder = True
    c.actor_success_only = True
    return c
