#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Linker Hand O30i ROS 2 driver node.

The node starts in read-only mode by default.  Real hardware movement must be
enabled explicitly after the operator has checked the USB/CANFD mapping and the
reported hand side.
"""

import json
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header, String
from tabulate import tabulate

from .core.canfd.linker_hand_o30i_control import LinkerHandO30IController, NAMES_EN
from .utils.color_msg import ColorMsg

INIT_POSE = [33, 23, 96, 176, 212, 162, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20]
# 厂商协议中 0 并不代表停止：0 映射约 8000，255 映射约 12000。
# 这里只给出显式启用启动运动时的保守默认值；默认不会发送该命令。
SAFE_STARTUP_VELOCITY = [20] * 20


class LinkerHand(Node):
    def __init__(self, name):
        super().__init__(name)
        self.declare_parameter('hand_type', 'left')
        self.declare_parameter('hand_joint', 'O30I')
        self.declare_parameter('is_touch', False)
        self.declare_parameter('canfd_device', 0)
        self.declare_parameter('comm_type', 'libcanbus')
        self.declare_parameter('channel', 'can0')
        self.declare_parameter('bitrate', 1000000)
        self.declare_parameter('dbitrate', 5000000)
        self.declare_parameter('auto_setup', True)
        self.declare_parameter('read_only', True)
        self.declare_parameter('move_on_startup', False)
        self.declare_parameter('startup_pose', INIT_POSE)
        self.declare_parameter('startup_velocity', SAFE_STARTUP_VELOCITY)
        self.declare_parameter('state_rate', 45.0)
        self.declare_parameter('touch_rate', 30.0)
        self.declare_parameter('touch_fingers', [1, 2, 3, 4, 5])
        self.declare_parameter('touch_publish_matrix', True)

        self.hand_type = self.get_parameter('hand_type').value
        self.hand_joint = self.get_parameter('hand_joint').value
        self.is_touch = self.get_parameter('is_touch').value
        self.canfd_device = self.get_parameter('canfd_device').value
        self.comm_type = self.get_parameter('comm_type').value
        self.channel = self.get_parameter('channel').value
        self.bitrate = self.get_parameter('bitrate').value
        self.dbitrate = self.get_parameter('dbitrate').value
        self.auto_setup = self.get_parameter('auto_setup').value
        self.read_only = self.get_parameter('read_only').value
        self.move_on_startup = self.get_parameter('move_on_startup').value
        self.startup_pose = list(self.get_parameter('startup_pose').value)
        self.startup_velocity = list(self.get_parameter('startup_velocity').value)
        self.state_rate = max(1.0, float(self.get_parameter('state_rate').value))
        self.touch_rate = max(0.1, float(self.get_parameter('touch_rate').value))
        self.touch_fingers = [
            int(value) for value in self.get_parameter('touch_fingers').value
        ]
        self.touch_publish_matrix = bool(
            self.get_parameter('touch_publish_matrix').value
        )
        self._closing = False
        self._stop_event = threading.Event()
        self.run_thread = None
        self.touch_thread = None
        self.linker_hand = None
        self._rate_meter = {}
        self._last_touch_warning = 0.0
        self.touch_read_failures = 0

        if self.hand_type not in ('left', 'right'):
            raise ValueError("hand_type 必须是 'left' 或 'right'")
        if self.move_on_startup and self.read_only:
            raise ValueError('read_only=true 时不能设置 move_on_startup=true')

        try:
            self.init_hand()
        except Exception:
            if self.linker_hand is not None:
                self.linker_hand.close()
            raise
        self.num_joints = self.linker_hand.num_joints
        self.last_pose = [-1] * self.num_joints
        self.last_sparse_pose = None
        self.last_vel = [-1] * self.num_joints
        self.last_effort = [-1] * self.num_joints
        self.motion_ready = False
        self._target_publish_divider = 0
        self.init_topics()
        self.run_thread = threading.Thread(target=self.run, daemon=True)
        self.run_thread.start()
        if self.is_touch and self.touch_fingers:
            self.touch_thread = threading.Thread(target=self.run_touch, daemon=True)
            self.touch_thread.start()

    def init_hand(self):
        self.linker_hand = LinkerHandO30IController(
            hand_type=self.hand_type, canfd_device=self.canfd_device,
            comm_type=self.comm_type, channel=self.channel,
            bitrate=self.bitrate, dbitrate=self.dbitrate,
            auto_setup=self.auto_setup, probe_sensor=self.is_touch)

        if not self.linker_hand.is_connected:
            raise RuntimeError(
                f'O30i 通信连接失败：backend={self.comm_type}, '
                f'canfd_device={self.canfd_device}, channel={self.channel}')

        hand_info = self.linker_hand.hand_info or self.linker_hand.get_device_info()
        table_data = [[key, value] for key, value in hand_info.items()]
        print(tabulate(table_data, headers=[], tablefmt='plain', stralign='left'), flush=True)

        uid = hand_info.get('设备唯一标识')
        model = hand_info.get('产品型号') or 'unknown'
        reported_side = (hand_info.get('左右手') or '').strip().lower()
        sensor_type = (hand_info.get('传感器类型') or '').strip()
        if not uid:
            raise RuntimeError('设备未返回唯一标识，请检查 CANFD 设备编号、接线和供电')
        # V1.1.0 tactile firmware leaves the legacy ``左右手`` field empty,
        # while its immutable UID still carries ``-L-`` or ``-R-``.  Use that
        # hardware identity so a changed USB enumeration cannot silently swap
        # the physical hands.
        uid_side = None
        uid_upper = str(uid).upper()
        if '-L-' in uid_upper:
            uid_side = 'left'
        elif '-R-' in uid_upper:
            uid_side = 'right'
        if not reported_side and uid_side:
            reported_side = uid_side
        side_aliases = {
            'left': ('left', '左', '左手'),
            'right': ('right', '右', '右手'),
        }
        if reported_side and not any(
                alias in reported_side for alias in side_aliases[self.hand_type]):
            raise RuntimeError(
                f'左右手映射错误：节点配置为 {self.hand_type}，设备报告为 {reported_side}')
        if self.is_touch and sensor_type != 'TSSP_JZG':
            raise RuntimeError(
                f'触觉硬件不匹配：期望 TSSP_JZG，设备报告为 {sensor_type or "空"}')

        if self.move_on_startup:
            if len(self.startup_pose) != self.linker_hand.num_joints:
                raise ValueError('startup_pose 长度与有效关节数不一致')
            if len(self.startup_velocity) != self.linker_hand.num_joints:
                raise ValueError('startup_velocity 长度与有效关节数不一致')
            self.get_logger().warning('已显式启用 move_on_startup，准备写入启动姿态')
            self.linker_hand.set_target_velocity(self.startup_velocity)
            time.sleep(0.1)
            self.linker_hand.set_target_position(self.startup_pose)
            time.sleep(0.1)

        mode = '只读监测' if self.read_only else '允许运动命令'
        ColorMsg(msg=f"✅ {model}-{reported_side or self.hand_type} 已连接（{mode}）", color="green")

    def init_topics(self):
        self.hand_setting_sub = self.create_subscription(String,'/cb_hand_setting_cmd', self.hand_setting_cb, 10)
        # 控制命令订阅
        self.hand_cmd_sub = self.create_subscription(JointState, f'/cb_{self.hand_type}_hand_control_cmd', self.hand_control_cb,10)
        # joint state状态发布
        self.hand_state_pub = self.create_publisher(JointState, f'/cb_{self.hand_type}_hand_state',10)
        self.hand_target_state_pub = self.create_publisher(
            JointState, f'/cb_{self.hand_type}_hand_target_state', 10)
        # 判断是否存在触觉数据，如果存在则创建触觉数据发布器
        if self.is_touch == True:
            self.matrix_touch_pub = self.create_publisher(String, f'/cb_{self.hand_type}_hand_matrix_touch', 10)
            self.matrix_touch_mass_pub = self.create_publisher(String, f'/cb_{self.hand_type}_hand_matrix_touch_mass', 10)
            self._resolve_touch_fingers()
        else:
            self.touch_fingers = []
        # 其他信息发布
        self.hand_info_pub = self.create_publisher(String, f'/cb_{self.hand_type}_hand_info', 10)
        ColorMsg(msg=f"✅ Topics话题初始化完毕", color="green")

    def _resolve_touch_fingers(self):
        available = self.linker_hand.get_available_sensors()
        requested = list(dict.fromkeys(self.touch_fingers))
        self.touch_fingers = [finger for finger in requested if finger in available]
        skipped = [finger for finger in requested if finger not in available]
        if skipped:
            self.get_logger().warning(
                f'触觉传感器 {skipped} 不可用，已跳过；可用传感器: {available}'
            )
        if not self.touch_fingers:
            self.get_logger().error(
                f'is_touch=true，但没有可发布的传感器；探测结果: {available}'
            )
            return
        self.get_logger().info(
            f'触觉连续采集已启用: fingers={self.touch_fingers}, '
            f'target={self.touch_rate:.1f}Hz'
        )

    def hand_control_cb(self, msg):
        if self.read_only:
            self.get_logger().warning('read_only=true，已拒绝灵巧手运动命令')
            return
        if msg.position:
            if msg.name:
                if len(msg.name) != len(msg.position):
                    self.get_logger().error('稀疏位置命令的 name/position 长度不一致')
                    return
                unknown = [name for name in msg.name if name not in self.linker_hand.joint_names]
                if unknown:
                    self.get_logger().error(f'稀疏位置命令包含未知关节: {unknown}')
                    return
                if len(set(msg.name)) != len(msg.name):
                    self.get_logger().error('稀疏位置命令包含重复关节名')
                    return
                self.last_sparse_pose = {
                    name: max(0, min(255, int(round(value))))
                    for name, value in zip(msg.name, msg.position)
                }
            elif len(msg.position) != self.num_joints:
                self.get_logger().error(
                    f'无 name 的位置命令长度应为 {self.num_joints}，实际为 {len(msg.position)}')
                return
            else:
                self.last_pose = msg.position
        if msg.velocity and len(msg.velocity) != self.num_joints:
            self.get_logger().error(
                f'速度命令长度应为 {self.num_joints}，实际为 {len(msg.velocity)}')
            return
        self.last_vel = msg.velocity
        self.last_effort = msg.effort

    def enable_motion_after_full_target(self, full_target):
        if self.motion_ready:
            return True
        if not self.linker_hand.setup():
            self.get_logger().error(
                '完整位置目标已写入，但位置模式/关节使能失败')
            return False
        # Some O30i firmware revisions do not begin motion merely because
        # JOINT_ENABLE changes after the target register was written.  Reissue
        # the same complete target atomically after setup.
        time.sleep(0.01)
        if not self.linker_hand.set_target_position(list(full_target)):
            self.get_logger().error(
                '位置模式/关节使能成功，但使能后完整位置目标重写失败')
            return False
        self.motion_ready = True
        self.get_logger().info(
            'O30I_MOTION_READY_FULL_TARGET_REWRITTEN_AFTER_ENABLE')
        return True

    def run(self):
        period = 1.0 / self.state_rate
        next_info = 0.0
        try:
            while rclpy.ok() and not self._stop_event.is_set():
                started = time.monotonic()
                if self.last_sparse_pose is not None:
                    sparse_pose = self.last_sparse_pose
                    self.last_sparse_pose = None
                    is_full_target = (
                        set(sparse_pose) == set(self.linker_hand.joint_names))
                    if not self.motion_ready and not is_full_target:
                        self.get_logger().error(
                            '首次位置命令必须包含全部关节，已拒绝稀疏使能')
                    elif is_full_target:
                        full_pose = [
                            sparse_pose[name]
                            for name in self.linker_hand.joint_names
                        ]
                        if self.linker_hand.set_target_position(full_pose):
                            self.enable_motion_after_full_target(full_pose)
                        else:
                            self.get_logger().error('O30i 完整位置目标写入失败')
                    elif self.linker_hand.set_joints(sparse_pose):
                        pass
                    else:
                        self.get_logger().error('O30i 位置目标写入失败')
                    self._stop_event.wait(0.002)
                elif not all(x == -1 for x in self.last_pose):
                    full_pose = list(self.last_pose)
                    if self.linker_hand.set_target_position(full_pose):
                        self.enable_motion_after_full_target(full_pose)
                    else:
                        self.get_logger().error('O30i 完整位置目标写入失败')
                    self.last_pose = [-1] * self.num_joints
                    self._stop_event.wait(0.002)
                if all(x == -1 for x in self.last_vel):
                    pass
                else:
                    self.linker_hand.set_target_velocity(self.last_vel)
                    self.last_vel = [-1] * self.num_joints
                    self._stop_event.wait(0.002)
                # # 获取手部状态
                hand_state = self.linker_hand.get_current_position()
                if hand_state is not None:
                    joint_state = self.joint_state_msg(hand_state)
                    self.hand_state_pub.publish(joint_state)
                    self._tick('state')
                self._target_publish_divider = (self._target_publish_divider + 1) % 5
                if self._target_publish_divider == 0:
                    target_state = self.linker_hand.get_target_position()
                    if target_state is not None:
                        self.hand_target_state_pub.publish(
                            self.joint_state_msg(target_state))
                if started >= next_info:
                    next_info = started + 1.0
                    self.publish_info()
                self._stop_event.wait(
                    max(0.0, period - (time.monotonic() - started))
                )
        except Exception as e:
            self.get_logger().error(f"状态循环异常: {e}")

    def run_touch(self):
        period = 1.0 / self.touch_rate
        while rclpy.ok() and not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.publish_touch()
            except Exception as exc:
                now = time.monotonic()
                if now - self._last_touch_warning >= 2.0:
                    self._last_touch_warning = now
                    self.get_logger().error(f'触觉采集异常: {exc}')
            self._stop_event.wait(
                max(0.0, period - (time.monotonic() - started))
            )

    def publish_touch(self):
        matrix_payload = {}
        mass_payload = {}
        for finger in self.touch_fingers:
            data = self.linker_hand.get_tactile_data(finger)
            if data is None:
                continue
            key = str(finger)
            if self.touch_publish_matrix:
                matrix_payload[key] = {
                    'name': data['name'],
                    'rows': data['rows'],
                    'cols': data['cols'],
                    'matrix': data['matrix'],
                }
            mass_payload[key] = {
                'name': data['name'],
                'unit': data['unit'],
                'force': data['force'],
                'cell_sum': data['cell_sum'],
                'cell_max': data['cell_max'],
            }
        if not mass_payload:
            self.touch_read_failures += 1
            now = time.monotonic()
            if now - self._last_touch_warning >= 2.0:
                self._last_touch_warning = now
                self.get_logger().warning(
                    f'本周期全部触觉传感器读取失败；累计 {self.touch_read_failures} 次'
                )
            return
        stamp = self.get_clock().now().nanoseconds
        if self.touch_publish_matrix:
            self.matrix_touch_pub.publish(String(data=json.dumps({
                'stamp': stamp,
                'hand_type': self.hand_type,
                'sensors': matrix_payload,
            }, ensure_ascii=False)))
        self.matrix_touch_mass_pub.publish(String(data=json.dumps({
            'stamp': stamp,
            'hand_type': self.hand_type,
            'sensors': mass_payload,
        }, ensure_ascii=False)))
        self._tick('touch')

    def _tick(self, name):
        now = time.monotonic()
        meter = self._rate_meter.setdefault(name, [0, now, 0.0])
        meter[0] += 1
        elapsed = now - meter[1]
        if elapsed >= 1.0:
            meter[2] = meter[0] / elapsed
            meter[0] = 0
            meter[1] = now

    def _hz(self, name):
        meter = self._rate_meter.get(name)
        return round(meter[2], 2) if meter else 0.0

    def publish_info(self):
        info = {
            'stamp': self.get_clock().now().nanoseconds,
            'hand_type': self.hand_type,
            'model': self.linker_hand.hand_info.get('产品型号'),
            'uid': self.linker_hand.hand_info.get('设备唯一标识'),
            'protocol_name': self.linker_hand.hand_info.get('协议名称'),
            'protocol_version': self.linker_hand.hand_info.get('协议版本'),
            'sensor_type': self.linker_hand.hand_info.get('传感器类型'),
            'available_sensors': self.linker_hand.get_available_sensors(),
            'read_only': self.read_only,
            'state_hz': self._hz('state'),
            'state_rate_target': self.state_rate,
            'touch_hz': self._hz('touch'),
            'touch_rate_target': self.touch_rate if self.touch_fingers else 0.0,
            'touch_fingers': list(self.touch_fingers),
            'touch_read_failures': self.touch_read_failures,
        }
        self.hand_info_pub.publish(
            String(data=json.dumps(info, ensure_ascii=False))
        )

    def joint_state_msg(self, pose, vel=None):
        joint_state = JointState()
        joint_state.header = Header()
        # 当前时间戳
        joint_state.header.stamp = self.get_clock().now().to_msg()
        joint_state.name = NAMES_EN
        joint_state.position = [float(x) for x in pose]
        if vel and len(vel) > 1:
            joint_state.velocity = [float(x) for x in vel]
        else:
            joint_state.velocity = [0.0] * len(pose)
        joint_state.effort = [0.0] * len(pose)
        return joint_state
    
    def hand_setting_cb(self,msg):
        '''控制命令回调'''
        try:
            data = json.loads(msg.data)
            target_side = data.get('params', {}).get('hand_type')
            if target_side != self.hand_type:
                return
            if self.read_only:
                self.get_logger().warning('read_only=true，已拒绝灵巧手设置命令')
                return
            hand = self.linker_hand
            # Set maximum torque
            if data["setting_cmd"] == "set_max_torque_limits": # Set maximum torque
                ColorMsg(msg=f"暂不支持扭矩设置", color="yellow")
                #torque = list(data["params"]["torque"])
                #hand.set_torque(torque=torque)
                
            if data["setting_cmd"] == "set_speed": # Set speed
                if isinstance(data["params"]["speed"], list) == True:
                    speed = data["params"]["speed"]
                    if len(speed) != self.num_joints:
                        speed = [speed[0]] * self.num_joints
                    print(f"设置速度{speed}",flush=True)
                    hand.set_target_velocity(speed)
                else:
                    ColorMsg(msg=f"Speed parameter error, speed must be a list", color="red")
            # if data["setting_cmd"] == "clear_faults": # Clear faults
            #     if hand_left == True and self.hand_joint == "L10" :
            #         ColorMsg(msg=f"L10 left hand cannot clear faults")
            #     elif hand_right == True and self.hand_joint == "L10" :
            #         ColorMsg(msg=f"L10 right hand cannot clear faults")
            #     else:
            #         hand.clear_faults()
            # if data["setting_cmd"] == "get_faults": # Get faults
            #     f = hand.get_fault()
            #     ColorMsg(msg=f"Get faults: {f}")
            # if data["setting_cmd"] == "electric_current": # Get current
            #     ColorMsg(msg=f"Get current: {hand.get_current()}")
            # if data["setting_cmd"] == "set_electric_current": # Set current
            #     if isinstance(data["params"]["current"], list) == True:
            #         hand.set_current(data["params"]["current"])
            
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.get_logger().error(f'设置命令参数错误: {exc}')
        
    def close(self):
        if self._closing:
            return
        self._closing = True
        self._stop_event.set()
        for thread in (self.run_thread, self.touch_thread):
            if thread and thread.is_alive():
                thread.join(timeout=2)
        if self.linker_hand is not None:
            self.linker_hand.close()

def main(args=None):
    node = None
    try:
        rclpy.init(args=args)
        node = LinkerHand("linker_hand_o30i_ros2_sdk")
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，准备退出...")
    except Exception as e:
        print(f"❌ 发生错误: {e}")
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        ColorMsg(msg="程序已退出", color="yellow")
