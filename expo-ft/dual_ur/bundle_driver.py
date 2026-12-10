"""Reuse the supplied 17500 ROS adapters. Does not start robot/hand drivers.

Construction connects only when the explicitly selected bridge is instantiated.
Reset is operator-assisted: the original bundle has no autonomous lemon reset.
"""
import importlib
import importlib.util
import sys
import threading
import time
from pathlib import Path

import numpy as np

from dual_ur.schema import vector12


def load_bundle(overlay):
    overlay = Path(overlay).resolve()
    existing = sys.modules.get('robot_control')
    if existing is not None and Path(existing.__file__).resolve().parent != overlay:
        raise RuntimeError('Another robot_control package is loaded; use an isolated client process')
    if existing is None:
        spec = importlib.util.spec_from_file_location('robot_control', overlay/'__init__.py',
                                                     submodule_search_locations=[str(overlay)])
        module = importlib.util.module_from_spec(spec)
        sys.modules['robot_control'] = module
        spec.loader.exec_module(module)
    sys.path.insert(0, str(overlay/'tools'))
    return importlib.import_module('deploy_lemon_pi05')


class BundleDriver:
    def __init__(self, overlay, deployment_config, watchdog_timeout_s=1.0):
        self.module = load_bundle(overlay)
        self.settings = self.module.load_settings(Path(deployment_config))
        if not self.settings.get('keep_hands_current') or self.settings.get('with_depth'):
            raise ValueError('This arm-only bridge requires keep_hands_current=true and RGB cameras')
        from robot_control.config import load_config
        from robot_control.arm.ur_adapter import UrArmAdapter
        config = load_config(self.settings['robot_config'])
        pairs = {pair.hand.side: pair for pair in config.pairs if pair.enabled}
        if set(pairs) != {'left', 'right'}:
            raise ValueError('Expected left/right UR pair configuration')
        self.arms = {side: UrArmAdapter(pairs[side].arm) for side in ('left', 'right')}
        self.camera = None
        self.generations = None
        self.last_dashboard = 0.
        self.wall_to_monotonic = time.monotonic() - time.time()
        self.timeout = float(watchdog_timeout_s)
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('watchdog timeout must be positive')
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.last_command = None
        self.fault = None
        try:
            for arm in self.arms.values(): arm.connect()
            self.camera = self.module.RgbCameras(self.settings)
            for side, arm in self.arms.items():
                arm.check_motion_ready(f'{side} EXPO bridge preflight')
                if not arm.trajectory_available(2.):
                    raise RuntimeError(f'{side}: trajectory interface unavailable')
            self.get_observation()
        except Exception:
            self.close()
            raise
        self.watchdog = threading.Thread(target=self._watchdog, daemon=True)
        self.watchdog.start()

    def _watchdog(self):
        while not self.stop_event.wait(.05):
            with self.lock:
                if self.last_command is not None and time.monotonic()-self.last_command > self.timeout:
                    self.fault = RuntimeError('No command within watchdog timeout; held position; restart episode explicitly')
                    try: self.hold()
                    except Exception as exc: self.fault = exc

    def _ready(self):
        if self.fault is not None: raise RuntimeError(str(self.fault))
        snapshots = {s: a.stream_state(max_age=.5) for s, a in self.arms.items()}
        for side, state in snapshots.items():
            if state['program_running'] is not True or float(state['speed_scaling'] or 0) <= .001 or not state['limits']:
                raise RuntimeError(f'{side}: control program, speed scaling or limits invalid')
        now = time.monotonic()
        if now-self.last_dashboard > self.settings.get('dashboard_check_period_s', 2.):
            for side, arm in self.arms.items():
                arm.check_motion_ready(f'{side} EXPO bridge', require_steady=False,
                                       verify_identity=False, dashboard_cache_seconds=1.)
            self.last_dashboard = now
        return snapshots

    def get_observation(self):
        images, generations = self.camera.snapshot(self.generations)
        snapshots = self._ready()
        state_stamp = min(time.monotonic()-v['feedback_age_s'] for v in snapshots.values())
        with self.camera.condition:
            stamps = {}
            ids = {}
            for key, gen in generations.items():
                matched = next((f for f in self.camera.frames[key] if f[3] == gen), None)
                if matched is None: raise RuntimeError('Selected camera frame expired from buffer')
                ids[key] = matched[1]  # Source capture stamp, not RPC or receipt generation.
                stamps[key] = matched[1]/1e9 + self.wall_to_monotonic
        self.generations = generations
        return {'joint_positions': np.concatenate([snapshots[s]['joint_positions_rad'] for s in ('left', 'right')]),
                'state_timestamp_s': state_stamp, 'image': images,
                'camera_timestamp_s': stamps, 'camera_frame_id': ids}

    def send_joint_positions(self, action):
        action = vector12(action)
        with self.lock:
            snapshots = self._ready()
            self.camera.assert_fresh()
            targets = {}
            for side, part in (('left', slice(0, 6)), ('right', slice(6, 12))):
                targets[side], _ = self.module.bounded_arm_target(
                    action[part], snapshots[side]['joint_positions'],
                    self.settings['max_arm_step_deg'], self.arms[side].config.joint_limit_deg)
            try:
                for side in ('left', 'right'):
                    self.arms[side].publish_joint_stream_target(targets[side], duration=self.settings['trajectory_duration_s'])
            except Exception:
                self.hold()
                raise
            self.last_command = time.monotonic()
            return np.radians(np.concatenate([targets['left'], targets['right']]))

    def hold(self):
        with self.lock:
            self.last_command = None
            errors = []
            for arm in self.arms.values():
                if arm.node is not None:
                    try: arm.hold_current_position(duration=self.settings['trajectory_duration_s'])
                    except Exception as exc: errors.append(exc)
            if errors: raise RuntimeError(f'Hold failed: {errors}')

    def reset(self):
        self.hold()
        input('请手动复位机械臂并准备一片柠檬、空杯和抓铲姿态；确认机器人已可控后按 Enter 开始本轮：')
        self.fault = None
        self.generations = None
        self._ready()

    def close(self):
        self.stop_event.set()
        if hasattr(self, "watchdog") and threading.current_thread() is not self.watchdog:
            self.watchdog.join(timeout=2.)
        try:
            self.hold()
        finally:
            if self.camera is not None: self.camera.close()
            for arm in self.arms.values(): arm.close()
