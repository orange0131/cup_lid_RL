#!/usr/bin/env python3
"""一次性 GELLO rosbag → UR 回放核对；默认离线，--execute 才运动。"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_control.arm.ur_adapter import UR_JOINT_NAMES, UrArmAdapter
from robot_control.config import load_config
from tools.deploy_lemon_dp3 import bounded_arm_target

SIDES = ("left", "right")


def positions(message, names):
    actual_names = list(message.joint_names if hasattr(message, "joint_names") else message.name)
    values = message.points[0].positions if hasattr(message, "points") else message.position
    if len(set(actual_names)) != len(actual_names) or len(values) != len(actual_names):
        raise ValueError("关节名字重复或 position 长度错误")
    if not set(names) <= set(actual_names):
        raise ValueError(f"缺少配置的关节名字：{set(names) - set(actual_names)}")
    result = np.degrees([values[actual_names.index(name)] for name in names])
    if not np.isfinite(result).all() or np.any(np.abs(result) > 360):
        raise ValueError("关节角非有限数或超出 ±360°；不自动 wrap，避免改变轨迹")
    return result


def load_bag(path, configs, mode):
    # rosbag2 的过滤器只读取四个机械臂话题，不反序列化图像/点云。
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory

    info = yaml.safe_load((path / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    if info.get("compression_mode", "") not in ("", "none"):
        raise ValueError("请先解压 rosbag；本脚本只读未压缩 rosbag2")
    routes, streams = {}, {}
    for side, config in configs.items():
        names = [config.joint_prefix + name for name in UR_JOINT_NAMES]
        for kind, topic, msg_type in (
            ("state", config.joint_state_topic, JointState),
            ("command", UrArmAdapter(config).trajectory_command_topic, JointTrajectory),
        ):
            routes[topic] = (side, kind, names, msg_type)
            streams[side, kind] = []
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=info["storage_identifier"]),
                rosbag2_py.ConverterOptions("", ""))
    try:
        types = {item.name: item.type for item in reader.get_all_topics_and_types()}
        for topic, (_, _, _, msg_type) in routes.items():
            expected = "sensor_msgs/msg/JointState" if msg_type is JointState else "trajectory_msgs/msg/JointTrajectory"
            if types.get(topic) != expected:
                raise ValueError(f"{topic} 缺失或类型错误：{types.get(topic)}")
        reader.set_filter(rosbag2_py.StorageFilter(topics=list(routes)))
        while reader.has_next():
            topic, payload, received = reader.read_next()
            side, kind, names, msg_type = routes[topic]
            msg = deserialize_message(payload, msg_type)
            horizon = 0.0
            if kind == "command":
                if (len(msg.points) != 1 or set(msg.joint_names) != set(names)
                        or msg.points[0].velocities or msg.points[0].accelerations
                        or msg.points[0].effort):
                    raise ValueError(f"{topic} 不是项目使用的单点纯位置流式命令")
                stamp = msg.points[0].time_from_start
                horizon = stamp.sec + stamp.nanosec / 1e9
                if not 0.05 <= horizon <= 2:
                    raise ValueError(f"{topic} 轨迹时域无效：{horizon}")
            # 原命令模式保留收到命令的节奏；policy 模式使用转换器同款 header 时间轴。
            timestamp = received
            if mode == "policy":
                stamp = msg.header.stamp
                timestamp = stamp.sec * 1_000_000_000 + stamp.nanosec
                if timestamp <= 0 or not 0 <= stamp.nanosec < 1_000_000_000:
                    raise ValueError(f"{topic} header 时间戳无效，不能核对训练动作时间轴")
            streams[side, kind].append((timestamp, positions(msg, names), horizon))
    finally:
        reader.close()
    result = {}
    for key, rows in streams.items():
        if not rows:
            raise ValueError(f"{key} 没有消息；录制时须接合 GELLO 并移动两臂")
        # 同一源时间取最后到达值，与 LeRobot 转换器一致。
        unique = {row[0]: row for row in rows}
        rows = [unique[t] for t in sorted(unique)]
        result[key] = (np.array([r[0] for r in rows], dtype=np.int64),
                       np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))
    return result


def sample(times, values, query, hold=False):
    if hold:
        indices = np.searchsorted(times, query, side="right") - 1
        return values[np.maximum(indices, 0)]
    return np.column_stack([np.interp(np.atleast_1d(query), times, values[:, j]) for j in range(6)])


def metrics(errors):
    errors = np.asarray(errors)
    return {"samples": len(errors), "rmse_deg": float(np.sqrt(np.mean(errors ** 2))),
            "mae_deg": float(np.mean(np.abs(errors))),
            "p95_abs_deg": float(np.percentile(np.abs(errors), 95)),
            "max_abs_deg": float(np.max(np.abs(errors))),
            "joint_rmse_deg": np.sqrt(np.mean(errors ** 2, axis=0)).tolist()}


def plot_joint_curves(output, filename, curves, title):
    """Keep measured delays visible; command curves use causal sample-and-hold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for joint, axis in enumerate(axes.flat):
        for times, values, label, held in curves:
            if not len(times):
                continue
            if held:
                axis.step(times, values[:, joint], where="post", label=label, linewidth=1)
            else:
                axis.plot(times, values[:, joint], label=label, linewidth=1)
        axis.set_title(f"J{joint + 1}: {UR_JOINT_NAMES[joint]}")
        axis.set_ylabel("Angle (deg)")
        axis.set_xlim(left=0)
        axis.grid(alpha=.3)
    axes[0, 0].legend()
    for axis in axes[-1]:
        axis.set_xlabel("Elapsed time (s); no delay compensation")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output / filename, dpi=150)
    plt.close(fig)


def plot_source_curves(series, output):
    tracking = {}
    for side in SIDES:
        times, states, _ = series[side, "state"]
        commands, targets, _ = series[side, "command"]
        # Only compare feedback after the first known command; never fill backwards.
        valid = (times >= commands[0]) & (times >= 0)
        aligned = sample(commands, targets, times[valid], hold=True)
        if valid.any():
            tracking[side] = metrics(aligned - states[valid])
        with (output / f"{side}_follow.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["elapsed_s", *[f"command_{n}_deg" for n in UR_JOINT_NAMES],
                             *[f"actual_{n}_deg" for n in UR_JOINT_NAMES]])
            writer.writerows([t, *a, *b] for t, a, b in zip(times[valid], aligned, states[valid]))
        tail = max(times[-1], commands[-1])
        plot_joint_curves(output, f"{side}_follow.png", [
            (np.append(commands, tail), np.vstack([targets, targets[-1]]),
             "GELLO mapped command to UR", True),
            (times, states, "Recorded UR actual feedback", False),
        ], f"{side.upper()} teleoperation: mapped GELLO command / UR feedback")
    return tracking


def plot_replay_curves(series, output, sent, feedback):
    tracking = {}
    for side in SIDES:
        times, states, _ = series[side, "state"]
        curves = [(times, states, "Original recorded UR feedback", False)]
        if (side, "command") in series:
            ct, targets, _ = series[side, "command"]
            tail = max(times[-1], ct[-1])
            curves.append((np.append(ct, tail), np.vstack([targets, targets[-1]]),
                           "Original recorded action", True))
        commands = [row for row in sent if row[2] == side]
        rows = sorted(feedback[side], key=lambda row: row[0])
        if rows:
            ft = np.array([t for t, _ in rows])
            actual = np.array([q for _, q in rows])
            curves.append((ft, actual, "Replay UR actual feedback", False))
        if commands:
            ct = np.array([row[0] for row in commands])
            targets = np.array([row[6:] for row in commands])
            tail = max(ct[-1], rows[-1][0]) if rows else ct[-1]
            curves.append((np.append(ct, tail), np.vstack([targets, targets[-1]]),
                           "Replay sent target", True))
            if rows:
                valid = ft >= ct[0]
                if valid.any():
                    tracking[side] = metrics(sample(ct, targets, ft[valid], hold=True) - actual[valid])
        plot_joint_curves(output, f"{side}_replay.png", curves,
                          f"{side.upper()} replay: original data / sent target / actual feedback")
    return tracking


def make_plan(streams, mode, hz):
    begin = max(streams[s, "state"][0][0] for s in SIDES)
    # Feedback can include motion before any command was recorded; it cannot be replayed.
    begin = max(begin, min(streams[s, "command"][0][0] for s in SIDES))
    end = min(streams[s, "state"][0][-1] for s in SIDES)
    if end <= begin:
        raise ValueError("双臂反馈没有公共时间窗口")
    duration = (int(end) - int(begin)) / 1e9
    series, plan = {}, []
    for key, (stamps, values, horizons) in streams.items():
        series[key] = ((stamps - begin) / 1e9, values, horizons)
    for side in SIDES:
        times, targets, horizons = series[side, "command"]
        state_times, states, _ = series[side, "state"]
        if mode == "raw":
            plan.extend((float(t), side, q, float(h)) for t, q, h in zip(times, targets, horizons)
                        if 0 <= t <= duration)
        else:
            grid = np.arange(0, duration + 1e-9, 1 / hz)
            # 命令出现前保持公共起点姿态，随后 sample_hold。
            initial = sample(state_times, states, [0])[0]
            selected = sample(times, targets, grid, hold=True)
            selected[grid < times[0]] = initial
            plan.extend((float(t), side, q, 0.0) for t, q in zip(grid, selected))
        if not any(row[1] == side for row in plan):
            raise ValueError(f"{side} 在公共反馈窗口内没有可回放命令")
    return series, sorted(plan, key=lambda row: row[0]), duration


def new_output_directory(requested):
    output, suffix = requested, 0
    while True:
        try:
            output.mkdir(parents=True, exist_ok=False)
            return output
        except FileExistsError:
            suffix += 1
            output = requested.with_name(f"{requested.name}_{suffix:02d}")


def assert_no_other_controller(arm):
    endpoints = arm.node.get_publishers_info_by_topic(arm.trajectory_command_topic)
    others = [e.node_namespace.rstrip("/") + "/" + e.node_name for e in endpoints
              if e.node_name != arm.node.get_name() or e.node_namespace != arm.node.get_namespace()]
    if others:
        raise RuntimeError(f"{arm.trajectory_command_topic} 存在其他命令发布器：{others}；"
                           "请停止遥操/部署，等待 UI 动作结束；旧版 UI 请退出并重新启动后再试")
    if len(endpoints) != 1:
        raise RuntimeError(f"{arm.trajectory_command_topic} 命令发布器数量异常：{len(endpoints)}")
    if arm.node.get_parameter("use_sim_time").value:
        raise RuntimeError("真实回放禁止 use_sim_time；请关闭 rosbag play / 仿真时钟")
    if not arm.node.count_subscribers(arm.trajectory_command_topic):
        raise RuntimeError(f"控制器未订阅 {arm.trajectory_command_topic}")
    feedback = arm.node.get_publishers_info_by_topic(arm.config.joint_state_topic)
    if len(feedback) != 1:
        raise RuntimeError(f"{arm.config.joint_state_topic} 需要唯一真实反馈发布器，实际 {len(feedback)} 个")


def move_to_recorded_start(arms, series, speed, max_error, report):
    """Return one arm at a time with bounded streaming targets and live feedback."""
    initialization = report["initialization"]
    initialization["completed"] = False
    for side, arm in arms.items():
        expected = sample(*series[side, "state"][:2], [0])[0]
        target = np.array(arm.stream_state(max_age=.2)["joint_positions"], dtype=float)
        deadline = time.monotonic() + 4 * float(np.max(np.abs(expected - target))) / speed + 20
        stable_since, last_check = None, -1.0
        print(f"{side} 自动回到数据起点，目标速度上限 {speed:g}°/s…", flush=True)
        while True:
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(f"{side} 自动返回数据起点超时")
            if now - last_check >= 1:
                for checked in arms.values():
                    assert_no_other_controller(checked)
                    checked.check_motion_ready("自动回起点检查", require_steady=False,
                                               verify_identity=False, dashboard_cache_seconds=1.0)
                last_check = time.monotonic()
            snapshots = {s: a.stream_state(max_age=.2) for s, a in arms.items()}
            for s, state in snapshots.items():
                if (state["program_running"] is not True or not state["limits"]
                        or float(state["speed_scaling"] or 0) <= .001):
                    raise RuntimeError(f"{s} 自动回起点时控制状态异常")
            current = np.asarray(snapshots[side]["joint_positions"])
            if np.max(np.abs(expected - current)) <= .2:
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= .3:
                    break
            else:
                stable_since = None
            target += np.clip(expected - target, -speed * .05, speed * .05)
            if np.max(np.abs(target - current)) > max_error:
                raise RuntimeError(f"{side} 自动回起点时跟随误差过大")
            arm.publish_joint_stream_target(target.tolist(), duration=.15)
            time.sleep(.05)
        initialization.setdefault("arrived_deg", {})[side] = current.tolist()
    initialization["completed"] = True


def replay(args, configs, series, plan, duration, settings, output, report):
    from sensor_msgs.msg import JointState
    from rclpy.qos import qos_profile_sensor_data

    arms, feedback, sent = {}, {s: [] for s in SIDES}, []
    started, active, completed = None, False, False
    feedback_errors = []
    motion_enabled = False
    auto_start = getattr(args, "move_to_start", False)
    start_speed = getattr(args, "start_speed_deg_s", 3.0)
    report["initialization"] = {"requested": auto_start, "speed_deg_s": start_speed,
                                "current_deg": {}, "recorded_start_deg": {}}

    def receive(side, names, msg):
        if active:
            try:
                feedback[side].append((time.monotonic() - started, positions(msg, names)))
            except ValueError as exc:
                feedback_errors.append(f"{side} 回放反馈无效：{exc}")

    try:
        for side in SIDES:
            arm = arms[side] = UrArmAdapter(configs[side])
            arm.connect()
            arm.node.create_subscription(JointState, configs[side].joint_state_topic,
                lambda msg, s=side, n=arm.joint_names: receive(s, n, msg), qos_profile_sensor_data)
        for side, arm in arms.items():
            print(f"{side} 等待首次新鲜关节反馈（最多 10 秒）…")
            # DDS discovery can take longer than the normal feedback freshness limit.
            arm._joint_snapshot(timeout=10.0)
            state = arm.check_motion_ready(f"{side} 回放前检查")
            assert_no_other_controller(arm)
            times, values, _ = series[side, "state"]
            expected = sample(times, values, [0])[0]
            error = float(np.max(np.abs(expected - state["joint_positions"])))
            report["initialization"]["current_deg"][side] = list(state["joint_positions"])
            report["initialization"]["recorded_start_deg"][side] = expected.tolist()
            print(f"{side} 当前姿态(deg)：{np.round(state['joint_positions'], 3).tolist()}")
            print(f"{side} 原始起点(deg)：{np.round(expected, 3).tolist()}；当前最大偏差 {error:.3f}°")
            if error > args.start_tolerance_deg and not auto_start:
                raise RuntimeError(f"{side} 起点不一致；请手动回到上述姿态再运行，不自动回位")
        print(f"将执行双臂 {duration:.2f}s 的 {args.mode} 回放；双手保持人工设置的姿态。Ctrl+C 停止。")
        if auto_start:
            print(f"输入 REPLAY 后先依次移动左臂、右臂到历史起点（≤{start_speed:g}°/s），再回放；请检查回位路径。")
        if input("确认现场及起点后输入 REPLAY：").strip() != "REPLAY":
            raise RuntimeError("未确认，未发送运动命令")
        if auto_start:
            # Recheck after the potentially long interactive confirmation.
            for arm in arms.values():
                assert_no_other_controller(arm)
                arm.check_motion_ready("自动回起点开始检查")
            motion_enabled = True
            move_to_recorded_start(arms, series, start_speed, args.max_tracking_error_deg, report)
        # 确认期间可能经过很久，发送前再次检查起点和命令发布器。
        for side, arm in arms.items():
            state = arm.check_motion_ready(f"{side} 回放开始检查")
            assert_no_other_controller(arm)
            reference = sample(*series[side, "state"][:2], [0])[0]
            if np.max(np.abs(reference - state["joint_positions"])) > args.start_tolerance_deg:
                raise RuntimeError(f"{side} 确认期间起点发生变化")
        started = time.monotonic()
        active = motion_enabled = True
        index, last_dashboard = 0, 0.0
        while time.monotonic() - started <= duration or index < len(plan):
            if feedback_errors:
                raise RuntimeError(feedback_errors[0])
            elapsed = time.monotonic() - started
            if elapsed - last_dashboard >= 1.0:
                for arm in arms.values():
                    assert_no_other_controller(arm)
                    arm.check_motion_ready("回放运行检查", require_steady=False, verify_identity=False,
                                           dashboard_cache_seconds=1.0)
                last_dashboard = elapsed
            # Dashboard 网络读取之后再取反馈，避免使用检查前的旧姿态限幅。
            snapshots = {}
            for side, arm in arms.items():
                state = snapshots[side] = arm.stream_state(max_age=0.2)
                if (state["program_running"] is not True or not state["limits"]
                        or float(state["speed_scaling"] or 0) <= 0.001):
                    raise RuntimeError(f"{side} 控制程序/速度缩放/关节限位异常")
            if index < len(plan) and time.monotonic() - started >= plan[index][0]:
                scheduled = plan[index][0]
                late = time.monotonic() - started - scheduled
                if late > args.max_lateness_s:
                    raise RuntimeError(f"回放调度落后 {late:.3f}s，停止而不追赶旧目标")
                group = []
                while index < len(plan) and abs(plan[index][0] - scheduled) < 1e-9:
                    group.append(plan[index])
                    index += 1
                prepared = []
                for t, side, target, horizon in group:
                    current = snapshots[side]["joint_positions"]
                    lead = float(np.max(np.abs(target - current)))
                    if lead > args.max_tracking_error_deg:
                        raise RuntimeError(f"{side} 目标偏离反馈 {lead:.2f}°，停止；不修改原始目标")
                    clipped = False
                    if args.mode == "policy":
                        target, clipped = bounded_arm_target(np.radians(target), current,
                            settings["max_arm_step_deg"], configs[side].joint_limit_deg)
                        horizon = settings["trajectory_duration_s"]
                    prepared.append((t, side, target, horizon, clipped, snapshots[side]["speed_scaling"]))
                for t, side, target, horizon, clipped, scaling in prepared:
                    actual_time = time.monotonic() - started
                    arms[side].publish_joint_stream_target(target, duration=horizon)
                    sent.append([actual_time, t, side, horizon, int(clipped), scaling, *target])
            else:
                remaining = plan[index][0] - (time.monotonic() - started) if index < len(plan) else duration - elapsed
                time.sleep(max(0, min(.01, remaining)))
        completed = True
    except KeyboardInterrupt:
        report["stop_reason"] = "Ctrl+C 人工中断"
        print("收到 Ctrl+C，停止回放并保持当前位置。")
    except Exception as exc:
        report["stop_reason"] = str(exc)
        raise
    finally:
        if motion_enabled:
            for side, arm in arms.items():
                try:
                    arm.hold_current_position()
                except Exception as exc:
                    report.setdefault("hold_failures", {})[side] = str(exc)
                    print(f"{side} 保持失败：{exc}；请使用现场急停", file=sys.stderr)
        active = False
        for side, arm in arms.items():
            try:
                arm.close()
            except Exception as exc:
                report.setdefault("close_failures", {})[side] = str(exc)
                print(f"{side} 连接关闭失败：{exc}", file=sys.stderr)
        report["completed"] = completed
        report["feedback_errors"] = feedback_errors
        report["sent_commands"] = len(sent)
        report["tracking_tested"] = bool(sent)
        if not sent:
            print("未发送任何回放命令；本次记录仅为起点保持反馈，未测试回放跟随性能。")
        report["clipped_commands"] = sum(row[4] for row in sent)
        with (output / "commands.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sent_s", "scheduled_s", "side", "horizon_s", "clipped", "speed_scaling", *UR_JOINT_NAMES])
            writer.writerows(sent)
        report["replay_vs_original"] = {}
        for side, rows in feedback.items():
            times, states, _ = series[side, "state"]
            valid = [(t, q) for t, q in rows if times[0] <= t <= times[-1]]
            with (output / f"{side}_comparison.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["elapsed_s", *[f"original_{n}_deg" for n in UR_JOINT_NAMES],
                                 *[f"replay_{n}_deg" for n in UR_JOINT_NAMES],
                                 *[f"error_{n}_deg" for n in UR_JOINT_NAMES]])
                if valid:
                    ts, qs = np.array([v[0] for v in valid]), np.array([v[1] for v in valid])
                    original = sample(times, states, ts)
                    errors = qs - original
                    writer.writerows([float(t), *a, *b, *e] for t, a, b, e in zip(ts, original, qs, errors))
                    result = report["replay_vs_original"][side] = metrics(errors)
                    result["coverage_s"] = [float(ts[0]), float(ts[-1])]
                    result["coverage_complete"] = bool(len(ts) >= 2 and ts[0] <= .2
                        and ts[-1] >= duration - .2 and np.max(np.diff(ts)) <= .2)
                    result["within_tolerance"] = bool(completed and result["coverage_complete"]
                        and np.max(np.abs(errors)) <= args.error_tolerance_deg)
                    if sent:
                        print(f"{side} 轨迹核对：RMSE {result['rmse_deg']:.3f}°，最大 {result['max_abs_deg']:.3f}°")
        report["passed"] = bool(completed and not feedback_errors and not report.get("hold_failures")
            and not report.get("close_failures")
            and len(report["replay_vs_original"]) == 2
            and all(v["within_tolerance"] for v in report["replay_vs_original"].values()))
        # Save every measured feedback sample, including interrupted/failed runs.
        with (output / "feedback.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["elapsed_s", "side", *[f"{n}_deg" for n in UR_JOINT_NAMES]])
            for side, rows in feedback.items():
                writer.writerows([t, side, *q] for t, q in rows)
        report["replay_sent_vs_feedback"] = plot_replay_curves(series, output, sent, feedback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", nargs="?", type=Path, help="已停止录制的 rosbag2 目录")
    parser.add_argument("--mode", choices=("raw", "policy"), default="raw")
    parser.add_argument("--policy-config", type=Path, default=ROOT / "robot_control/config/lemon_pi05_deploy.yaml")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--move-to-start", action="store_true", help="确认后自动缓慢回到历史数据起点，再回放")
    parser.add_argument("--start-speed-deg-s", type=float, default=3, help="自动回起点速度上限，默认 3°/s，最大 5°/s")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-tolerance-deg", type=float, default=2)
    parser.add_argument("--error-tolerance-deg", type=float, default=2)
    parser.add_argument("--max-tracking-error-deg", type=float, default=5)
    parser.add_argument("--max-lateness-s", type=float, default=.1)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.bag is None:
        parser.error("需要提供 rosbag2 目录")
    if args.move_to_start and not args.execute:
        parser.error("--move-to-start 需要 --execute")
    if not math.isfinite(args.start_speed_deg_s) or not 0 < args.start_speed_deg_s <= 5:
        parser.error("--start-speed-deg-s 必须大于 0 且不超过 5°/s")
    for name in ("start_tolerance_deg", "error_tolerance_deg", "max_tracking_error_deg", "max_lateness_s"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} 必须为有限正数")
    settings = yaml.safe_load(args.policy_config.read_text())
    hz, horizon, step = (float(settings[k]) for k in ("control_hz", "trajectory_duration_s", "max_arm_step_deg"))
    if not (math.isfinite(hz) and 1 <= hz <= 100 and math.isfinite(horizon) and .05 <= horizon <= 2
            and math.isfinite(step) and 0 < step <= 10):
        raise ValueError("部署频率/轨迹时域/每步限幅参数无效")
    settings.update(control_hz=hz, trajectory_duration_s=horizon, max_arm_step_deg=step)
    config = load_config(settings["robot_config"])
    configs = {s: replace(config.pair(f"{s}_arm").arm,
                          node_name=f"follow_check_{s}_{os.getpid()}") for s in SIDES}
    bag = args.bag.expanduser().resolve()
    streams = load_bag(bag, configs, args.mode)
    series, plan, duration = make_plan(streams, args.mode, hz)
    original_begin = max(streams[s, "state"][0][0] for s in SIDES)
    replay_begin = max(original_begin, min(streams[s, "command"][0][0] for s in SIDES))
    skipped_prefix_s = (int(replay_begin) - int(original_begin)) / 1e9
    output = (args.output or ROOT / "records" / f"follow_check_{args.mode}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    output = new_output_directory(output)
    report = {"bag": str(bag), "mode": args.mode, "execute": args.execute,
              "timebase": "rosbag_receive" if args.mode == "raw" else "source_header",
              "duration_s": duration, "planned_commands": len(plan),
              "skipped_uncommanded_prefix_s": skipped_prefix_s,
              "replay_start_timestamp_ns": int(replay_begin),
              "policy_config": str(args.policy_config.resolve()),
              "policy_settings": {k: settings[k] for k in ("control_hz", "trajectory_duration_s", "max_arm_step_deg")},
              "error_tolerance_deg": args.error_tolerance_deg, "source": {}}
    for side in SIDES:
        times, values, _ = series[side, "state"]
        commands, targets, horizons = series[side, "command"]
        selected = (commands >= times[0]) & (commands <= times[-1])
        if not selected.any():
            raise ValueError(f"{side} 反馈与命令没有重叠")
        gaps = np.diff(times)
        if len(times) < 2 or np.max(gaps) > .2:
            raise ValueError(f"{side} 原始反馈有超过 0.2s 的缺口，不能据此核对轨迹")
        report["source"][side] = {
            "feedback_count": len(times), "command_count": len(commands),
            "median_command_interval_s": float(np.median(np.diff(commands))) if len(commands) > 1 else None,
            "horizon_range_s": [float(horizons.min()), float(horizons.max())],
            "target_vs_feedback_same_time": metrics(targets[selected] - sample(times, values, commands[selected])),
            "start_deg": sample(times, values, [0])[0].tolist()}
        print(f"{side}：反馈 {len(times)} 帧，命令 {len(commands)} 帧，时域 {horizons.min():.3f}–{horizons.max():.3f}s")
    print(f"公共时间 {duration:.2f}s；报告目录：{output}")
    if skipped_prefix_s:
        print(f"跳过开头 {skipped_prefix_s:.3f}s：这段只有反馈、没有记录到控制指令；从首条记录指令时刻回放。")
    try:
        report["follow_command_vs_feedback"] = plot_source_curves(series, output)
        if args.execute:
            # 与当前 Driver 相同的域，setup_env.sh 已设置时优先使用环境。
            os.environ.setdefault("ROS_DOMAIN_ID", str(config.ros_domain_id or 0))
            replay(args, configs, series, plan, duration, settings, output, report)
            print("轨迹核对通过。" if report["passed"] else "轨迹核对未通过；请查看 report.json。")
        else:
            print("离线检查完成；添加 --execute 才会连接并控制双臂。")
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return 0 if not args.execute or report.get("passed") else 1


def self_test():
    from types import SimpleNamespace as NS
    names = ["left_" + n for n in UR_JOINT_NAMES]
    msg = NS(name=names[::-1], position=np.radians([6, 5, 4, 3, 2, 1]))
    assert np.allclose(positions(msg, names), [1, 2, 3, 4, 5, 6])
    msg.position[0] = float("nan")
    try:
        positions(msg, names)
    except ValueError:
        pass
    else:
        raise AssertionError("非有限数应拒绝")
    epoch = 1_800_000_000_000_000_000
    stamps = np.array([epoch, epoch + 100_000_000, epoch + 200_000_000], dtype=np.int64)
    states = np.tile(np.array([0, 1, 2])[:, None], (1, 6))
    streams = {(s, "state"): (stamps, states, np.zeros(3)) for s in SIDES}
    streams.update({(s, "command"): (stamps[1:], states[1:], np.full(2, .1)) for s in SIDES})
    series, raw, duration = make_plan(streams, "raw", 10)
    assert len(raw) == 4 and duration == .1 and raw[0][0] == 0
    _, policy, _ = make_plan(streams, "policy", 10)
    assert len(policy) == 4 and np.allclose(policy[0][2], 1)
    assert np.allclose(sample(*series["left", "state"][:2], [.05]), 1.5)
    assert np.allclose(sample(*series["left", "state"][:2], [.05], hold=True), 1)
    bounded, clipped = bounded_arm_target(np.radians([4] * 6), [0] * 6, 2, 360)
    assert clipped and bounded == [2] * 6
    assert metrics(np.zeros((3, 6)))["rmse_deg"] == 0
    print("self-test PASS：关节排序/非法角度/时间轴/采样保持/插值/部署限幅/误差统计")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"核对失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
