"""Load 17500 and infer synthetic (50,12) actions. No robot or RPC imports."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    args=p.parse_args()
    from dual_ur.model import get_config
    from openpi.policies.policy_config import create_trained_policy
    root=args.checkpoint.resolve(); asset='ur_o30/lemon_wrist_nextstate_no_stationary'
    config=get_config(repo_id=asset,assets_dir=str(root/'assets'),asset_id=asset,
                      weight_loader_path=str(root/'params'))
    stats=json.loads((root/'assets'/asset/'norm_stats.json').read_text())['norm_stats']
    from configs.task.lemon_dual_ur import get_config as task_config
    obs={'observation/state':np.asarray(stats['state']['mean'],np.float32),
         'prompt':task_config().language_instruction}
    for key in ('image','left_wrist_image','right_wrist_image'):
        obs[f'observation/{key}']=np.full((224,224,3),128,np.uint8)
    policy=create_trained_policy(config,root)
    actions=np.asarray(policy.infer(obs)['actions'])
    assert actions.shape==(50,12) and np.isfinite(actions).all(),actions.shape
    print(json.dumps(dict(shape=list(actions.shape),finite=True,robot_connected=False)))


if __name__=='__main__':main()
