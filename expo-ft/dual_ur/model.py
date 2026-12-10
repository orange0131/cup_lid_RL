"""OpenPI configuration extension; no edits to the vendored OpenPI are required."""
import dataclasses

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.training import config as oc
from openpi.training import optimizer, weight_loaders

from dual_ur.policy import LemonArmInputs, LemonArmOutputs, LemonRepack

NAME = "pi05_dual_ur_arm12_full"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"


@dataclasses.dataclass(frozen=True)
class LemonDataConfig(oc.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[LemonRepack()]),
            data_transforms=transforms.Group(inputs=[LemonArmInputs()], outputs=[LemonArmOutputs()]),
            model_transforms=oc.ModelTransformFactory()(model_config),
            action_sequence_keys=("action",),
            prompt_from_task=True,
        )


def get_config(name=NAME, *, repo_id="dual_ur", assets_dir=None, asset_id="dual_ur",
               weight_loader_path=None, batch_size=8, fsdp_devices=1, steps=20_000):
    if name != NAME:
        raise ValueError(f"Unsupported server config: {name}")
    return oc.TrainConfig(
        name=NAME, project_name="dual-ur-expo-ft", exp_name="sft",
        model=Pi0Config(pi05=True, action_dim=32, action_horizon=50,
                        max_token_len=256, discrete_state_input=True),
        data=LemonDataConfig(repo_id=repo_id,
                            assets=oc.AssetsConfig(assets_dir=assets_dir, asset_id=asset_id)),
        weight_loader=weight_loaders.CheckpointWeightLoader(weight_loader_path or BASE_PARAMS),
        batch_size=batch_size, fsdp_devices=fsdp_devices, num_workers=4,
        num_train_steps=steps, save_interval=1000, keep_period=5000,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2.5e-5, decay_steps=20_000, decay_lr=2.5e-6),
        # TrainConfig defaults freeze nothing. Preserve the supplied full-FT + EMA setup.
        ema_decay=0.99, wandb_enabled=False,
        policy_metadata={"action_dim": 12, "state_dim": 12,
                         "action_semantics": "absolute_joint_target_rad"},
    )
