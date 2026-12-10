#!/usr/bin/env python3
"""UI-owned grab → Pi0.5 scoop → place sequence; stdin: complete / stop."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'tools'))
from deploy_lemon_pi05 import Pi05Client, Pi05Deployment, RgbCameras, load_settings
from compare_pi05_joints import JointTrace
from robot_control.action_library import ActionLibrary, validate_hand_point

CONFIG = PROJECT_ROOT / 'robot_control/config/lemon_pi05_haomin_17500_single_prompt.yaml'
PI05_ROOT = PROJECT_ROOT.parent / 'pi05'
CHECKPOINT = Path('/home/descfly/Downloads/pi05_haomin_copy/17500')
ACTION_NAMES = ('接茶汤（抓铲子）', '接茶汤（放铲子）')
EVENT_PREFIX = 'LEMON_WORKFLOW '


def event(stage, message):
    print(EVENT_PREFIX + json.dumps({'stage': stage, 'message': message}, ensure_ascii=False), flush=True)


def load_plan(config=CONFIG):
    settings = load_settings(config)
    if settings.get('auto_phases') or settings.get('phase_tasks_file'):
        raise ValueError('此流程必须使用单 prompt 配置')
    if not settings.get('expected_policy_checkpoint_sha256'):
        raise ValueError('必须指定 17500 checkpoint 指纹')
    if settings['max_run_seconds'] is not None:
        raise ValueError('流程必须由完成按钮结束推理，不支持定时转入放铲')
    validate_hand_point(settings['left_hand_hold'])
    settings['policy_start_transition_s'] = 1.0
    settings['workflow_speed_fractions'] = {'hardcode': 1.0, 'policy': .25}
    library = ActionLibrary(settings['action_library'])
    actions = []
    for name in ACTION_NAMES:
        definition = library.get_action('right_arm_hand', name)
        velocity = float(definition.get('default_velocity_deg_s', 10))
        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError(f'{name} 的速度必须为正数')
        actions.append({'name': name, 'points': library.combined_points(name), 'velocity': velocity})
    return settings, actions


class WorkflowDeployment(Pi05Deployment):
    def __init__(self, settings):
        super().__init__(settings)
        self.scoop_complete = threading.Event()
        self.scooping = threading.Event()
        self.operator_instruction = '在 UI 点击完成以继续放铲，或点击中止整套流程'
        self._workflow_speed_fraction = None
        self.motion_started = False

    def hold(self):
        if self.motion_started:
            super().hold()

    def preflight(self):
        self.check_cancelled()
        if self.motion_started:
            raise RuntimeError('动作开始后不自动恢复控制程序，请中止后重新启动完整流程')
        states = {side: arm.status('完整流程启动检查') for side, arm in self.arms.items()}
        for side, state in states.items():
            if (state['mode'] != 'RUNNING' or state['safety'] not in {'NORMAL', 'REDUCED'}
                    or not state['remote'] or not state['steady'] or not state['limits']):
                raise RuntimeError(f'{side}：必须处于 Remote、安全正常且停稳，才能启动完整流程')
            if state['program_running'] is None:
                raise RuntimeError(f'{side}：尚未收到外部控制程序状态，不能启动完整流程')
        # All ROS clients and the model are connected before restoring a stopped program.
        for side, arm in self.arms.items():
            self.check_cancelled()
            if states[side]['program_running'] is False:
                event('recovering', f'{side}：外部控制程序已停止，正在恢复；尚未开始抓铲')
                arm.resend_robot_program(cancel_event=self.stop_event)
        event('preflight', '等待双臂控制程序、速度反馈和静止状态连续稳定 1 秒')
        deadline, stable_since = time.monotonic() + 5, None
        while time.monotonic() < deadline:
            self.check_cancelled()
            snapshots = [arm.stream_state(max_age=.5) for arm in self.arms.values()]
            if all(state['program_running'] is True and state['steady']
                   and state['speed_scaling'] is not None and math.isfinite(state['speed_scaling'])
                   and 0.001 < state['speed_scaling'] <= 1.005
                   and state['speed_scaling_age_s'] is not None and state['speed_scaling_age_s'] <= .5
                   for state in snapshots):
                stable_since = time.monotonic() if stable_since is None else stable_since
                if time.monotonic() - stable_since >= 1:
                    super().preflight()
                    return
            else:
                stable_since = None
            self.stop_event.wait(.05)
        raise TimeoutError('双臂外部控制程序或速度反馈未稳定，未开始抓铲；请检查 Driver 日志')

    def set_workflow_speed(self, fraction):
        self.check_cancelled()
        for arm in self.arms.values():
            arm.check_motion_ready('切换完整流程速度')
        event('speed', f'正在将双臂速度切换为 {fraction:.0%}，等待实际反馈')
        for side, arm in self.arms.items():
            self.check_cancelled()
            actual = arm.set_speed_slider_fraction(fraction, cancel_event=self.stop_event)
            event('speed', f'{side}：速度滑块已设为 {fraction:.0%}，有效速度反馈 {actual:.1%}')
        self.check_cancelled()
        self._workflow_speed_fraction = fraction

    def runtime_ready(self):
        snapshots = super().runtime_ready()
        fraction = self._workflow_speed_fraction
        if fraction is not None:
            for side, state in snapshots.items():
                age, actual = state.get('speed_scaling_age_s'), state.get('speed_scaling')
                if (age is None or age > .5 or actual is None or not math.isfinite(actual)
                        or actual <= 0 or actual > fraction + .005):
                    raise RuntimeError(f'{side}：有效速度反馈 {actual!r} 或反馈时效异常，'
                                       f'当前流程上限 {fraction:.0%}，中止执行')
        return snapshots

    def operator_stop_requested(self):
        return self.stop_event.is_set() or self.scoop_complete.is_set()

    def check_cancelled(self):
        if self.stop_event.is_set():
            raise InterruptedError('流程已中止，不执行后续动作')

    def execute_saved(self, action):
        for index, point in enumerate(action['points'], 1):
            self.check_cancelled()
            self.runtime_ready()
            event('point', f"{action['name']}：第 {index}/{len(action['points'])} 点")
            if len(point) == 6:
                self.arms['right'].move_joint(point, velocity=action['velocity'], wait=True,
                                              smooth=True, cancel_event=self.stop_event)
            else:
                self.hands.clients['right'].move_position(point, wait=True,
                                                          cancel_event=self.stop_event)

    def settle_after_policy(self):
        # Normal completion lets the last short target finish; abort still holds immediately in cleanup.
        deadline, stable_since = time.monotonic() + 10, None
        targets = getattr(self, '_last_policy_targets', {})
        while time.monotonic() < deadline:
            self.check_cancelled()
            snapshots = self.runtime_ready()
            if all(snapshot['steady'] and (
                side not in targets or max(abs(a - b) for a, b in zip(
                    snapshot['joint_positions'], targets[side])) <= self.arms[side].config.goal_tolerance_deg
            ) for side, snapshot in snapshots.items()):
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= .5:
                    for arm in self.arms.values():
                        arm.release_stream_publisher()
                    return
            else:
                stable_since = None
            self.stop_event.wait(.05)
        raise TimeoutError('推理结束后双臂未停稳，不执行放铲')

    def run_sequence(self, actions):
        self.set_workflow_speed(self.settings['workflow_speed_fractions']['hardcode'])
        self.check_cancelled()
        self.motion_started = True
        event('pickup', ACTION_NAMES[0])
        self.execute_saved(actions[0])
        self.check_cancelled()
        event('support', '左手切换为抵柠檬手型')
        self.hands.clients['left'].move_position(self.settings['left_hand_hold'], wait=True,
                                                  cancel_event=self.stop_event)
        self.check_cancelled()
        self.set_workflow_speed(self.settings['workflow_speed_fractions']['policy'])
        self.scooping.set()
        event('scooping', 'Pi0.5 铲取中；完成后点击“铲取完成，继续放铲”；中止不会放铲')
        try:
            self.run_policy()
        finally:
            self.scooping.clear()
        self.check_cancelled()
        if not self.scoop_complete.is_set():
            raise RuntimeError('推理未收到完成确认，不执行放铲')
        event('settling', '已确认铲取完成，正在等待双臂停稳')
        self.settle_after_policy()
        self.check_cancelled()
        self.set_workflow_speed(self.settings['workflow_speed_fractions']['hardcode'])
        event('place', ACTION_NAMES[1])
        self.execute_saved(actions[1])
        self.check_cancelled()


def verify_server(settings):
    client = Pi05Client(settings['server_host'], settings['server_port'], 3)
    try:
        client.connect()
        if client.metadata['checkpoint_sha256'] != settings['expected_policy_checkpoint_sha256']:
            raise ValueError('8001 端口的模型不是指定 17500 checkpoint；请先关闭或更换该服务')
    finally:
        client.close()


def ensure_server(settings, log_dir, stop):
    try:
        with socket.create_connection((settings['server_host'], settings['server_port']), timeout=1):
            pass
    except ConnectionRefusedError:
        pass
    else:
        verify_server(settings)
        event('server', '已复用匹配的 17500 推理服务；结束时保留该外部服务')
        return None
    python = PI05_ROOT / '.venv/bin/python'
    script = PI05_ROOT / 'scripts/serve_lemon_arm12_policy.py'
    if not python.is_file() or not script.is_file() or not (CHECKPOINT / 'params').is_dir():
        raise FileNotFoundError('17500 权重或 Pi05 Python/推理脚本不存在')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', JAX_PLATFORMS='cuda',
               XLA_PYTHON_CLIENT_MEM_FRACTION='0.65', HF_HUB_OFFLINE='1', PYTHONUNBUFFERED='1')
    # The model uses Python 3.11; do not import ROS's Python 3.12 packages.
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    with (log_dir / 'inference.log').open('w') as log:
        server = subprocess.Popen([str(python), str(script), '--checkpoint', str(CHECKPOINT),
                                   '--port', str(settings['server_port'])], cwd=PI05_ROOT,
                                  env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        event('server', '正在加载 17500 推理服务，详见 inference.log')
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if stop.is_set():
                raise InterruptedError('加载模型时中止')
            if server.poll() is not None:
                raise RuntimeError('模型服务启动失败，请查看 inference.log')
            try:
                verify_server(settings)
                return server
            except (ConnectionRefusedError, TimeoutError):
                stop.wait(.5)
        raise TimeoutError('模型服务未在 300 秒内就绪')
    except BaseException:
        stop_server(server)
        raise


def stop_server(server):
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)


def read_commands(deployment):
    for line in sys.stdin:
        if line.strip() == 'complete' and deployment.scooping.is_set():
            deployment.scoop_complete.set()
        elif line.strip() == 'stop':
            break
    else:
        if deployment.stop_event.is_set():
            return
    deployment.stop_event.set()
    os.kill(os.getpid(), signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir', type=Path)
    parser.add_argument('--check', action='store_true', help='只检查配置和动作，不连接机器人')
    args = parser.parse_args()
    settings, actions = load_plan()
    if args.check:
        print(json.dumps({'checkpoint': str(CHECKPOINT), 'prompt': settings['prompt'],
                          'actions': actions, 'left_hand_hold': settings['left_hand_hold'],
                          'workflow_speed_fractions': settings['workflow_speed_fractions'],
                          'action_chunk_size': settings['action_chunk_size']}, ensure_ascii=False, indent=2))
        return 0
    if args.log_dir is None:
        parser.error('必须由 UI 提供 --log-dir')
    root = args.log_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    # A second UI must not start another copy of this sequence.
    lock = PROJECT_ROOT / 'log/lemon_workflow.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('w') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(root, settings, actions)


def run(root, settings, actions):
    (root / 'plan.json').write_text(json.dumps({'settings': settings, 'actions': actions},
                                               ensure_ascii=False, indent=2), encoding='utf-8')
    deployment = WorkflowDeployment(settings)
    server, trace, failure = None, None, None
    started = time.time()

    def interrupt(_signum, _frame):
        deployment.stop_event.set()
        raise InterruptedError('用户中止流程')

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        threading.Thread(target=read_commands, args=(deployment,), daemon=True).start()
        event('cameras', '等待 cam0、cam1、cam2 新鲜同步图像；缺失时检查 UI 相机 Driver 日志')
        deployment.camera = RgbCameras(settings)
        deployment.camera.snapshot(timeout_s=settings['camera_startup_timeout_s'])
        deployment.check_cancelled()
        server = ensure_server(settings, root, deployment.stop_event)
        deployment.check_cancelled()
        event('preflight', '检查双臂、双手、三路相机与模型指纹')
        deployment.connect()
        # Validate all saved arm targets before the first movement.
        limit = deployment.arms['right'].config.joint_limit_deg
        if any(abs(x) > limit for a in actions for p in a['points'] if len(p) == 6 for x in p):
            raise ValueError('保存动作包含超出右臂限位的点')
        trace = JointTrace(root / 'joints', deployment.arms, settings, deployment.policy.metadata)
        trace.start()
        deployment.joint_trace = trace.command
        deployment.run_sequence(actions)
    except BaseException as exc:
        failure = str(exc) or type(exc).__name__
        event('failed', failure)
    finally:
        deployment.stop_event.set()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for arm in deployment.arms.values():
            try:
                arm.cancel_active_motion()
            except Exception as exc:
                failure = failure or str(exc)
                event('failed', f'取消轨迹异常：{exc}')
        if failure and deployment.motion_started:
            for client in deployment.hands.clients.values():
                try:
                    state = client.get_state()
                    if state is not None and time.monotonic() - state.received_at < client.config.state_timeout:
                        client.move_position(state.positions, wait=False)
                except Exception as exc:
                    event('failed', f'手部保持异常：{exc}')
        try:
            if trace is not None:
                trace.stop()
        except Exception as exc:
            event('failed', f'轨迹日志关闭异常：{exc}')
        try:
            deployment.close()
        except Exception as exc:
            failure = failure or str(exc)
            event('failed', f'退出清理异常：{exc}')
        finally:
            stop_server(server)
            (root / 'result.json').write_text(json.dumps({'started': started, 'ended': time.time(),
                'success': failure is None, 'failure': failure}, ensure_ascii=False, indent=2), encoding='utf-8')
    if failure is None:
        event('done', '抓铲 → 铲柠檬 → 放铲已完成')
    return 1 if failure else 0


if __name__ == '__main__':
    raise SystemExit(main())
