"""Read continuous arm-command LeRobot episodes for EXPO replay (not SFT next-state labels)."""
import json
from pathlib import Path

import cv2
import numpy as np

from dual_ur.schema import ARM_NAMES, ARM_INDICES, CAMERAS, policy_observation


def inspect_dataset(root):
    root = Path(root)
    info = json.loads((root/'meta/info.json').read_text())
    features = info['features']
    if features['action']['shape'] != [12] or tuple(features['action']['names']) != ARM_NAMES:
        raise ValueError('Dataset action columns must be left six then right six joint positions')
    state = features['observation.state']
    indices = list(ARM_INDICES) if state['shape'] == [52] else list(range(12))
    if state['shape'] not in ([12], [52]) or tuple(state['names'][i] for i in indices) != ARM_NAMES:
        raise ValueError('Dataset arm-state name/order mismatch')
    for k in CAMERAS:
        if features[f'observation.images.{k}']['dtype'] != 'video':
            raise ValueError(f'Expected {k} video')
    return info


def process_dual_ur_dataset(root, task_config, num_data=0):
    import pyarrow.parquet as pq
    root = Path(root)
    info = inspect_dataset(root)
    manifest_path = task_config.demo_manifest
    if not manifest_path:
        raise ValueError('Set EXPO_DEMO_MANIFEST: audited episode outcomes and executed-action provenance required')
    manifest = json.loads(Path(manifest_path).read_text())
    if (manifest.get('schema_version') != 1 or manifest.get('action_semantics') != 'absolute_joint_target_rad'
            or manifest.get('action_source') != 'executed_joint_command'
            or manifest.get('continuous_frames') is not True):
        raise ValueError('Demos require actual executed absolute joint commands and continuous frames; next-state SFT labels are not transitions')
    if any(s in str(root).lower() for s in ('nextstate', 'next_state', 'no_stationary')):
        raise ValueError('Filtered/next-state datasets cannot be used as continuous command replay')
    episodes = manifest.get('episodes', [])
    if not episodes:
        raise ValueError('Audited episode manifest is empty')
    if len({e['episode_index'] for e in episodes}) != len(episodes):
        raise ValueError('Duplicate episode ids')
    if num_data > 0:
        episodes = episodes[:num_data]
    rows = []
    fps = float(info['fps'])
    if not np.isfinite(fps) or fps <= 0 or abs(fps-task_config.control_hz) > 1e-6:
        raise ValueError('Dataset FPS and task control_hz must match')
    for ep in episodes:
        idx = ep['episode_index']
        if type(idx) is not int or idx < 0 or type(ep.get('success')) is not bool:
            raise ValueError('Episode requires nonnegative integer index and explicit boolean success')
        args = dict(episode_index=idx, episode_chunk=idx//info['chunks_size'])
        table = pq.read_table(root/info['data_path'].format(**args))
        actions = np.asarray(table['action'].to_pylist(), np.float32)
        states = np.asarray(table['observation.state'].to_pylist(), np.float32)
        ts = np.asarray(table['timestamp'].to_pylist(), float).reshape(-1)
        fi = np.asarray(table['frame_index'].to_pylist()).reshape(-1)
        n = len(actions)
        if n < 2 or actions.shape != (n, 12) or not np.isfinite(actions).all() or not np.isfinite(states).all():
            raise ValueError(f'Invalid state/actions in episode {idx}')
        if not np.array_equal(fi, np.arange(n)) or not np.isfinite(ts).all() or not np.allclose(np.diff(ts), 1/fps, atol=0.005):
            raise ValueError(f'Non-contiguous frame/time sequence in episode {idx}')
        caps = {}
        try:
            for key in CAMERAS:
                video = root/info['video_path'].format(video_key=f'observation.images.{key}', **args)
                cap = cv2.VideoCapture(str(video)); caps[key] = cap
                if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .01:
                    raise ValueError(f'Invalid video/FPS: {video}')
                if round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
                    raise ValueError(f'Video/Parquet length mismatch: {video}')
            for t in range(n):
                images = {}
                for key, cap in caps.items():
                    ok, frame = cap.read()
                    if not ok: raise ValueError(f'Cannot decode {key} episode {idx} frame {t}')
                    images[key] = frame
                # Episode's last observation labels the preceding action. Do not
                # invent a transition beyond the final available observation.
                obs = policy_observation(states[t], images, task_config.language_instruction,
                                         color_order='BGR', resize_size=task_config.image_size)
                if t < n-1:
                    terminal = t == n-2
                    rows.append(dict(observations=obs, actions=actions[t],
                        rewards=float(terminal and ep['success']), masks=float(not terminal),
                        dones=terminal, is_hil=False, is_success=ep['success']))
        finally:
            for cap in caps.values(): cap.release()
    return rows
