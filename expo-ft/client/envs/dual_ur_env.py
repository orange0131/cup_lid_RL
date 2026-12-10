"""Arm-only UR environment around an explicitly supplied hardware bridge.

This module contains no ROS/RTDE addresses or hand commands. The bridge owns
robot connections, reset/hold and the already validated hand controller.
"""
import importlib
import json
import time
from pathlib import Path

import numpy as np

from dual_ur.schema import CAMERAS, arm_state, policy_observation, vector12
from client.real_utils.lemon_reward import LemonRewardEvaluator


class DualUREnv:
    def __init__(self, *, driver_config_path, language_instruction, control_hz,
                 auto_reset_steps=600, image_size=224, **kwargs):
        if not driver_config_path:
            raise ValueError('Set EXPO_UR_DRIVER_CONFIG to a bridge JSON; no hardware driver is assumed')
        path = Path(driver_config_path).resolve()
        cfg = json.loads(path.read_text())
        if cfg.get('schema_version') != 1 or cfg.get('color_order') not in ('RGB', 'BGR'):
            raise ValueError('Bridge config requires schema_version=1 and explicit RGB/BGR')
        if cfg.get('control_hz') != control_hz or control_hz <= 0 or auto_reset_steps <= 0:
            raise ValueError('Task and validated bridge control_hz must match; episode limit must be positive')
        self.cfg = cfg
        self.control_hz = control_hz
        self.auto_reset_steps = auto_reset_steps
        self.image_size = image_size
        self.prompt = language_instruction
        self.lower = vector12(cfg['joint_lower'], 'joint_lower')
        self.upper = vector12(cfg['joint_upper'], 'joint_upper')
        self.max_delta = vector12(cfg['max_joint_delta'], 'max_joint_delta')
        if np.any(self.lower >= self.upper) or np.any(self.max_delta <= 0):
            raise ValueError('Set validated per-joint bounds and positive per-command delta limits')
        self.max_age = float(cfg.get('max_observation_age_s', 0.5))
        self.empty_timeout = float(cfg.get('empty_confirm_timeout_s', 30))
        if not np.isfinite([self.max_age, self.empty_timeout]).all() or min(self.max_age, self.empty_timeout) <= 0:
            raise ValueError('Positive observation age/empty timeout required')
        reward_path = (path.parent / cfg['reward_config']).resolve()
        self.reward_evaluator = LemonRewardEvaluator(reward_path)
        if self.reward_evaluator.detector.config['color_order'] != cfg['color_order']:
            raise ValueError('Reward and bridge color_order must match (no implicit conversion)')
        module, name = cfg['factory'].split(':')
        factory = getattr(importlib.import_module(module), name)
        self.backend = factory(**cfg.get('kwargs', {}))
        for method in ('reset', 'get_observation', 'send_joint_positions', 'hold', 'close'):
            if not callable(getattr(self.backend, method, None)):
                raise TypeError(f'Bridge missing {method}()')
        self.done = False
        self.steps = 0
        self.prev_obs = None
        self.info = {}

    def hold(self):
        self.backend.hold()

    def _read(self):
        raw = self.backend.get_observation()
        state = arm_state(raw['joint_positions'])
        now = time.monotonic()
        stamps = [raw['state_timestamp_s']] + [raw['camera_timestamp_s'][k] for k in CAMERAS]
        if any(not np.isfinite(t) or t > now + 0.05 or now-t > self.max_age for t in stamps):
            raise ValueError('Stale/non-monotonic-clock observation: bridge timestamps must use local monotonic seconds')
        for k in CAMERAS:
            if k not in raw['image'] or k not in raw['camera_frame_id']:
                raise ValueError(f'Missing captured frame or frame id for {k}')
        self.prev_obs = raw
        return policy_observation(state, raw['image'], self.prompt,
                                  color_order=self.cfg['color_order'], resize_size=self.image_size)

    def _reward_obs(self):
        key = self.reward_evaluator.detector.config['camera_key']
        raw = self.prev_obs
        return {'image': {key: raw['image']['cam0']},
                'camera_timestamp_s': {key: raw['camera_timestamp_s']['cam0']},
                'camera_frame_id': {key: raw['camera_frame_id']['cam0']}}

    def reset(self):
        self.backend.hold()
        self.backend.reset()  # Existing operator/robot reset, not an invented zero pose.
        self.reward_evaluator.reset()
        self.steps = 0
        self.done = False
        self.info = {}
        start = time.monotonic()
        try:
            while time.monotonic()-start < self.empty_timeout:
                obs = self._read()
                self.reward_evaluator.get_info_for_step(self._reward_obs())
                if self.reward_evaluator.detector.armed:
                    return obs
                time.sleep(1 / self.control_hz)
            raise TimeoutError('Reset did not observe a stable empty cup; check cup, frame timestamps and calibration')
        except Exception:
            self.backend.hold()
            raise

    def get_observation(self):
        try:
            return self._read()
        except Exception:
            self.backend.hold()
            raise

    def get_info_for_step(self):
        if self.prev_obs is None:
            raise RuntimeError('Read an observation before scoring')
        override = self.prev_obs.get('manual_result')
        result = self.reward_evaluator.get_info_for_step(
            self._reward_obs(), timeout=self.steps >= self.auto_reset_steps,
            failure=override == 'failure', manual_success=override == 'success')
        self.done = result[0]
        self.info = dict(self.reward_evaluator.last_info)
        if self.done:
            self.backend.hold()
        return result

    def step(self, action):
        try:
            if self.done or self.prev_obs is None or not self.reward_evaluator.detector.armed:
                raise RuntimeError('Cannot move before empty-cup reset or after termination')
            command = vector12(action)
            if time.monotonic() - self.prev_obs['state_timestamp_s'] > self.max_age:
                raise ValueError('Joint state expired during inference; refusing action')
            current = arm_state(self.prev_obs['joint_positions'])
            if np.any(command < self.lower) or np.any(command > self.upper):
                raise ValueError('Joint target outside configured bounds')
            if np.any(np.abs(command-current) > self.max_delta):
                if self.cfg.get('clip_joint_delta', False):
                    command = current + np.clip(command-current, -self.max_delta, self.max_delta)
                else:
                    raise ValueError('Joint target exceeds configured per-command delta')
            executed = vector12(self.backend.send_joint_positions(command.copy()), 'executed command')
            self.steps += 1
            return {'executed_action': executed.copy()}
        except Exception:
            self.backend.hold()
            raise

    def close(self):
        try:
            self.backend.hold()
        finally:
            self.backend.close()
