"""Exercise actual environment/RPC methods without robot SDKs or sockets."""
import ast
import asyncio
import logging
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from client.real_utils.lemon_reward import LemonInCupDetector, LemonRewardEvaluator
from test_lemon_reward import scene, feed

ROOT = Path(__file__).resolve().parents[1]


def make_env(scene):
    path, empty, inside, *_ = scene

    class RobotStub:
        def __init__(self, **kwargs):
            self.camera_reader = SimpleNamespace(set_trajectory_mode=lambda: None)
            self.camera_index = 0
            self.frames = [empty] * 10 + [inside] * 20

        def reset(self, **kwargs):
            self.camera_index = 0

        def get_observation(self):
            i = self.camera_index
            self.camera_index += 1
            return {'image': {'main': self.frames[min(i, len(self.frames)-1)]},
                    'camera_timestamp_s': i / 10, 'camera_frame_id': i,
                    'robot_state': {'cartesian_position': [0, 0, 0], 'gripper_position': 0}}

        def close(self):
            pass

    source = ROOT / 'client/envs/droid_env.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'DroidEnv')
    ns = dict(RobotEnv=RobotStub, np=np, cv2=cv2, time=time,
              LemonRewardEvaluator=LemonRewardEvaluator,
              success_detector_manual=lambda: 'keep_going',
              process_image_for_obs=lambda image, **kwargs: image)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), ns)
    env = ns['DroidEnv'](lemon_detector_config=path, side_camera_id='main',
                         wrist_camera_id='main', ignore_auto_reset=True,
                         bounds=np.array([[-1, 1]]*3))
    return env, ns


def test_full_environment_reset_clears_terminal_state_and_info(scene):
    env, _ = make_env(scene)
    for episode in range(2):
        env.reset()
        assert (env.done, env.success, env.reward, env.info) == (False, False, 0, {})
        rewards = []
        for _ in range(30):
            env.get_observation()
            result = env.get_info_for_step()
            rewards.append(result[2])
        assert sum(rewards) == 1
        assert result == (True, True, 0, 0)
        assert env.info['reason'] == 'episode_already_ended'


def test_environment_manual_failure_overrides_visual_success(scene):
    env, ns = make_env(scene)
    env.reset()
    ns['success_detector_manual'] = lambda: 'reset'
    assert env.get_info_for_step() == (True, False, 0, 0)
    ns['success_detector_manual'] = lambda: 'success'
    assert env.get_info_for_step() == (True, False, 0, 0)
    env.reset()
    assert env.get_info_for_step() == (True, True, 1, 0)
    assert env.get_info_for_step() == (True, True, 0, 0)


def test_real_rpc_observation_path_emits_one_reward_and_reset_rearms(scene):
    env, _ = make_env(scene)
    env.reset()
    class Closed(Exception):
        pass

    class SocketStub:
        remote_address = 'test'
        transport = SimpleNamespace(get_extra_info=lambda name: None)

        def __init__(self):
            self.responses = []
            self.requests = iter(
                [{'operation': 'get_observation', 'env_id': 'test'} for _ in range(30)]
                + [{'operation': 'get_info_for_step', 'env_id': 'test'},
                   {'operation': 'reset', 'env_id': 'test'}]
                + [{'operation': 'get_observation', 'env_id': 'test'} for _ in range(30)])

        async def recv(self):
            try:
                return next(self.requests)
            except StopIteration:
                raise Closed()

        async def send(self, response):
            self.responses.append(response)

    source = ROOT / 'client/run_client.py'
    handler = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.AsyncFunctionDef) and n.name == '_handle_environment_request')
    ns = dict(_task_config=None, _env_create_counter=0, _env_storage={'test': env},
              logging=logging, socket=socket,
              websockets=SimpleNamespace(exceptions=SimpleNamespace(ConnectionClosed=Closed)),
              msgpack_numpy=SimpleNamespace(Packer=lambda: SimpleNamespace(pack=lambda obj: obj),
                                           unpackb=lambda obj: obj))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[handler], type_ignores=[])), str(source), 'exec'), ns)
    websocket = SocketStub()
    asyncio.run(ns['_handle_environment_request'](websocket))
    responses = websocket.responses
    assert len(responses) == 62
    assert all(r['status'] == 'success' for r in responses)
    assert sum(r.get('reward', 0) for r in responses[:30]) == 1
    assert responses[30]['reward'] == 0 and responses[30]['done']
    assert responses[31]['done'] is False  # reset response
    assert sum(r.get('reward', 0) for r in responses[32:]) == 1
    assert all(r['mask'] == 0 for r in responses if r.get('reward'))


def test_malformed_images_fail_closed_and_diagnostics_identify_guard(scene):
    path, empty, _, occluded, _ = scene
    d = LemonInCupDetector(path)
    for images in [None, [], 'not an image mapping']:
        result = d.evaluate({'image': images, 'camera_timestamp_s': 0})
        assert result.reward == 0 and not result.success
        d.reset_sequence()
    feed(d, empty, 0)
    result = feed(d, occluded, 1)[-1]
    assert result.reason == 'guard_changed' and not result.success
