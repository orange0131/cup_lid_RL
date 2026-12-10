"""Checkpoint-bound 30 Hz left FR3 + 22-joint Sharpa inference transforms."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclasses.dataclass(frozen=True)
class Contract:
    checkpoint: Path
    asset_id: str
    config_name: str
    prompt: str
    joint_names: tuple
    state_indices: tuple
    identity_sha256: str
    norm_sha256: str


def read_contract(checkpoint):
    root = Path(checkpoint).resolve()
    identity_file = root / "deployment_identity.json"
    document = json.loads(identity_file.read_text())
    plan = document["run_metadata"]["pi05-plan.json"]
    values, vectors = plan["values"], plan["vectors"]
    spec = plan["config"]["runtime"]["task_spec"]
    facts = plan["config"]["dataset"]["inspection"]["facts"]
    indices = tuple(range(7)) + tuple(range(14, 36))
    if (plan["module"], plan["training_mode"], values["action_semantics"],
            values["action_horizon"], values["rtc_max_delay"], vectors["fps"],
            tuple(vectors["state_indices"]["58"]), tuple(vectors["action_indices"]),
            tuple(spec["action_supervision"]["delta_mask"])) != (
        "company_tasks.pi05.cup_sharpa.baseline.cup_sharpa_fullft_v2", "fullft", "delta",
        50, 10, 30, indices, tuple(range(29)), (True,) * 7 + (False,) * 22,
    ):
        raise ValueError("expected left FR3/Sharpa v2: 30 Hz, 29 actions, arm-only delta, H=50, RTC=10")
    joints = tuple(spec["source_protocol"]["baseline_metadata"]["fullft"]["joint_names"])
    if (len(joints) != 29 or len(set(joints)) != 29
            or tuple(facts["state_names"][i] for i in indices) != tuple(n + ".position" for n in joints)
            or tuple(facts["action_names"]) != tuple(n + (".position" if i < 7 else ".command")
                                                       for i, n in enumerate(joints))
            or facts["raw_state_dim"] != 58 or facts["action_dim"] != 29 or facts["fps"] != 30):
        raise ValueError("Sharpa measured-state / commanded-action joint order mismatch")
    prompts = facts["prompts"]
    if len(prompts) != 1 or not isinstance(prompts[0], str) or not prompts[0].strip():
        raise ValueError("a unique recorded training prompt is required")
    runtime = Path(__file__).with_name("checkpoint_runtime")
    manifest = json.loads((runtime / "source_manifest.json").read_text())
    for name, entry in manifest["files"].items():
        lock = "task_lock" if name == "action_supervision.py" else "source_lock"
        if (plan["runtime"][lock].get(entry["training_path"]) != entry["source_sha256"]
                or (name != "action_supervision.py" and
                    hashlib.sha256((runtime / name).read_bytes()).hexdigest() != entry["local_sha256"])):
            raise ValueError("Sharpa checkpoint differs from pinned training runtime: " + name)
    norm_file = root / "assets" / values["asset_id"] / "norm_stats.json"
    norm = json.loads(norm_file.read_text())["norm_stats"]
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            data = np.asarray(norm[key][field])
            if data.shape != (29,) or not np.isfinite(data).all():
                raise ValueError("Sharpa checkpoint requires finite 29D normalization statistics")
    return Contract(root, values["asset_id"], plan["config_name"], prompts[0], joints, indices,
                    hashlib.sha256(identity_file.read_bytes()).hexdigest(),
                    hashlib.sha256(norm_file.read_bytes()).hexdigest())


@dataclasses.dataclass(frozen=True)
class Inputs:
    contract: Contract

    def __call__(self, data):
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (58,) or not np.isfinite(state).all():
            raise ValueError("Sharpa input requires 58D measured position/velocity state in declared order")
        images = [np.asarray(data[k]) for k in ("observation/image", "observation/wrist_image")]
        if any(x.ndim != 3 or x.shape[-1] != 3 or x.dtype != np.uint8 for x in images):
            raise ValueError("Sharpa cameras require HWC uint8 RGB")
        prompt = data.get("prompt", self.contract.prompt)
        if prompt != self.contract.prompt:
            raise ValueError("prompt differs from the recorded Sharpa training task")
        result = dict(
            state=state[list(self.contract.state_indices)].copy(),
            image=dict(base_0_rgb=images[0], left_wrist_0_rgb=images[1], right_wrist_0_rgb=np.zeros_like(images[1])),
            image_mask=dict(base_0_rgb=np.True_, left_wrist_0_rgb=np.True_, right_wrist_0_rgb=np.False_),
            prompt=prompt,
        )
        if "actions" in data:
            actions = np.array(data["actions"], dtype=np.float32, copy=True)
            if not actions.ndim or actions.shape[-1] != 29 or not np.isfinite(actions).all():
                raise ValueError("Sharpa supervision requires 29D actions")
            result["actions"] = actions
        return result


@dataclasses.dataclass(frozen=True)
class Outputs:
    def __call__(self, data):
        actions = np.asarray(data["actions"], dtype=np.float32)[..., :29]
        if actions.shape != (50, 29) or not np.isfinite(actions).all():
            raise ValueError("Sharpa model must return finite 50x29 absolute joint targets")
        return {"actions": actions}


def build_config(contract):
    from openpi import transforms
    from openpi.training import config as oc
    from single_franka.checkpoint_runtime.pi0_config import Pi0Config

    delta_mask = (True,) * 7 + (False,) * 22

    @dataclasses.dataclass(frozen=True)
    class Data(oc.DataConfigFactory):
        delta_action_mask: tuple = delta_mask
        physical_state_indices: tuple = contract.state_indices

        def create(self, assets_dirs, model_config):
            return dataclasses.replace(
                self.create_base_config(assets_dirs, model_config),
                data_transforms=transforms.Group(
                    inputs=[Inputs(contract), transforms.DeltaActions(delta_mask)],
                    outputs=[transforms.AbsoluteActions(delta_mask), Outputs()],
                ),
                model_transforms=oc.ModelTransformFactory(default_prompt=contract.prompt)(model_config),
                action_sequence_keys=("action",), prompt_from_task=True,
            )

    return oc.TrainConfig(
        name=contract.config_name,
        model=Pi0Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=256,
                        discrete_state_input=True, rtc_max_delay=10),
        data=Data(repo_id="deployment/cup_sharpa", assets=oc.AssetsConfig(
            assets_dir=str(contract.checkpoint / "assets"), asset_id=contract.asset_id)),
        ema_decay=None, wandb_enabled=False,
    )
