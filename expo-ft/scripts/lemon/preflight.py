"""Read-only checkpoint, dataset and bundle contract checks; never imports ROS."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

from dual_ur.data import inspect_dataset

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path(os.environ.get('EXPO_SFT_CHECKPOINT', ROOT/'17500')))
    p.add_argument('--dataset', type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--num-demos", type=int, default=2)
    p.add_argument('--require-training-deps', action='store_true')
    args = p.parse_args()
    checkpoint = args.checkpoint.resolve()
    norm = checkpoint/'assets/ur_o30/lemon_wrist_nextstate_no_stationary/norm_stats.json'
    for f in [checkpoint/'params/_METADATA', norm]:
        if not f.is_file(): raise FileNotFoundError(f)
    import numpy as np
    stats = json.loads(norm.read_text())['norm_stats']
    for key in ('state','actions'):
        for name in ('mean','std','q01','q99'):
            a=np.asarray(stats[key][name]);assert a.shape==(12,) and np.isfinite(a).all(), (key,name)
    expected = 'c283be8ed19e1d8d709f3530b260a963d27fe5f4bb1796035bbaaf003f031b64'
    actual = hashlib.sha256(norm.read_bytes()).hexdigest()
    if actual != expected: raise ValueError('17500 norm stats differ from supplied deployment bundle')
    result = {'checkpoint':str(checkpoint), 'norm_sha256':actual,
              'model':dict(pi05=True,action_dim=32,action_horizon=50,max_token_len=256),
              'robot':dict(action_dim=12,state_dim=12,replan_steps=8,control_hz=10),
              'model_inference_verified':False,'robot_connected':False}
    if args.dataset:
        info=inspect_dataset(args.dataset)
        result['dataset']={k:info[k] for k in ('total_episodes','total_frames','fps')}
    missing=[m for m in ('jax','flax','orbax','openpi','openpi_client') if importlib.util.find_spec(m) is None]
    if args.manifest:
        if not args.dataset: raise ValueError('--manifest requires --dataset')
        from configs.task.lemon_dual_ur import get_config
        from dual_ur.data import process_dual_ur_dataset
        task=get_config();task.demo_manifest=str(args.manifest)
        rows=process_dual_ur_dataset(args.dataset,task,num_data=args.num_demos)
        result['validated_demo_transitions']=len(rows)
        result['demo_successes']=sum(row['rewards'] for row in rows)
        if len(rows)<50: raise ValueError('Seed demos must contain enough transitions for the 50-step model horizon')
    result['missing_training_dependencies']=missing
    print(json.dumps(result,indent=2))
    if args.require_training_deps and missing: raise SystemExit('Install server environment first')


if __name__=='__main__':main()
