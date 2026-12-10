"""Create outcome manifests from user-confirmed successful recordings, without relabeling split fragments."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace


def select_episodes(episodes, recommended):
    selected, pending = [], []
    for ep in episodes:
        idx = ep['episode_index']
        if ep['length'] < 51 or idx not in recommended:
            reason = 'too_short_or_excluded_by_dataset_quality_report'
        elif ep.get('segment_id') != 'full':
            reason = 'split_fragment_requires_its_own_outcome_review'
        else:
            selected.append({'episode_index': idx, 'success': True,
                             'outcome_source': 'user_confirmed_successful_dataset',
                             'source_recording_id': ep.get('source_recording_id')})
            continue
        pending.append({'episode_index': idx, 'reason': reason})
    return selected, pending


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--user-confirmed-success', action='store_true', required=True)
    p.add_argument('--validate-all', action='store_true')
    args = p.parse_args()
    root = args.dataset.resolve(); out = args.output.resolve()
    if out == root or root in out.parents:
        raise ValueError('Write derived manifests outside the source dataset')
    out.mkdir(parents=True, exist_ok=True)
    episodes = [json.loads(s) for s in (root/'meta/episodes.jsonl').read_text().splitlines()]
    recommended = set(json.loads((root/'training_selection.json').read_text())['recommended_episode_indices'])
    selected, pending = select_episodes(episodes, recommended)
    manifest = dict(schema_version=1, action_semantics='absolute_joint_target_rad',
                    action_source='executed_joint_command', continuous_frames=True,
                    outcome_note='Dataset success reported by user; no independent per-video success audit. Split fragments excluded. Terminal reward is attached to the last available transition, not a measured event timestamp.',
                    episodes=selected)
    (out/'success_manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    (out/'pending_episodes.json').write_text(json.dumps(pending, indent=2)+'\n')
    print(json.dumps({'selected': len(selected), 'pending': len(pending), 'manifest': str(out/'success_manifest.json')}), flush=True)
    if not args.validate_all:
        return
    from dual_ur.data import process_dual_ur_dataset
    from configs.task.lemon_dual_ur import get_config
    task = get_config(); task.demo_manifest = str(out/'validation_one_episode.json')
    report = dict(dataset=str(root), status='running', verified=[], errors=[], transitions=0,
                  success_labels_source='user', full_video_decode=True)
    for ep in selected:
        one = dict(manifest, episodes=[ep])
        Path(task.demo_manifest).write_text(json.dumps(one))
        try:
            rows = process_dual_ur_dataset(root, task)
            assert sum(r['rewards'] for r in rows) == 1
            assert sum(r['dones'] for r in rows) == 1 and rows[-1]['dones']
            assert all(r['actions'].shape == (12,) for r in rows)
            report['verified'].append(ep['episode_index']); report['transitions'] += len(rows)
            del rows
        except Exception as exc:
            report['errors'].append({'episode_index': ep['episode_index'], 'error': repr(exc)})
        gc.collect()
        (out/'data_validation.json').write_text(json.dumps(report, indent=2)+'\n')
        print('validated', ep['episode_index'], 'errors', len(report['errors']), flush=True)
    report['status'] = 'passed' if not report['errors'] else 'failed'
    (out/'data_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='verified'}),flush=True)
    if report['errors']: raise SystemExit(1)

if __name__ == '__main__': main()
