"""Serve a remote EXPO learner using Lia's single-arm embodiment and recording."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import select
import sys
import time

import numpy as np


class Rollout:
    def __init__(
        self,
        cfg,
        options,
        *,
        mode,
        body,
        source=None,
        reward=None,
        terminal_judge=None,
        prepare=None,
        log=None,
        model_settings=None,
    ):
        from lia_policies.pi05_single_franka.protocol import JOINT_NAMES, PROMPT

        self.cfg, self.options, self.mode, self.body, self.source = (
            cfg,
            options,
            mode,
            body,
            source,
        )
        self.prompt, self.names = PROMPT, JOINT_NAMES
        self.terminal_judge = terminal_judge
        self._reward, self._prepare, self.log = (
            reward,
            prepare,
            log or (lambda value: None),
        )
        if mode == "train" and reward is None and terminal_judge is None:
            raise ValueError("online rollout requires an explicitly configured reward")
        self.active = self.created = self.done = False
        self.steps, self.outcome = 0, (False, False, 0.0, 1.0)
        self.last = None
        self._pending_after = None
        self.last_command_at = None
        self.step_source_times, self.reward_events = [], []
        self.model_settings = model_settings
        if model_settings is not None:
            from lia_policies.pi05_single_franka.jev_reward import reward_contract

            self.prompt, self.names = model_settings.prompt, model_settings.joint_names
            self.contract = model_settings.expo_contract(
                reward_contract(terminal_judge.client.settings),
                episode_steps=options["episode_steps"],
                assisted_steps=options["assisted_episode_steps"],
            )
            if (
                tuple(body.info.action_space.semantics.dim_labels) != self.names
                or body.info.control_hz != model_settings.control_hz
                or cfg.control_hz != model_settings.control_hz
            ):
                raise ValueError(
                    "EXPO body differs from the configured model joint order/frequency"
                )
            return
        norm = (
            Path(options["policy"]["checkpoint_ref"])
            / "assets"
            / options["policy"].get("asset_id", "cup_insert_v1_20hz_300ep")
            / "norm_stats.json"
        )
        self.contract = {
            "profile": "single_franka_cap_v21",
            "mode": mode,
            "physical_action_dim": 7,
            "model_action_dim": 32,
            "action_horizon": 50,
            "control_hz": 20.0,
            "joint_names": list(JOINT_NAMES),
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
            "normalization_sha256": hashlib.sha256(norm.read_bytes()).hexdigest(),
        }
        if options.get("local_rtc"):
            if terminal_judge is not None and hasattr(terminal_judge, "client"):
                from lia_policies.pi05_single_franka.jev_reward import reward_contract

                self.contract["task_reward"] = reward_contract(
                    terminal_judge.client.settings
                )
            identity_path = (
                Path(options["policy"]["checkpoint_ref"]) / "deployment_identity.json"
            )
            identity = json.loads(identity_path.read_text())
            values = identity["run_metadata"]["pi05-plan.json"]["values"]
            if (
                values["action_semantics"],
                values["rtc_max_delay"],
                values["action_horizon"],
                values["asset_id"],
            ) != ("delta", 10, 50, options["policy"]["asset_id"]):
                raise ValueError(
                    "local RTC requires a compatible delta checkpoint and normalization asset"
                )
            self.contract.update(
                profile="single_franka_cap_rtc_v1",
                training_action_semantics="delta",
                wire_action_semantics="absolute",
                checkpoint_identity_sha256=hashlib.sha256(
                    identity_path.read_bytes()
                ).hexdigest(),
                local_rtc_protocol=1,
                edited_horizon=50,
                execution_steps=options["policy"].get("execute_steps", 0),
                execution_mode=options.get("execution_mode", "step"),
                speed_scale=options["policy"].get("speed_scale", 1.0),
                autonomous_episode_steps=options.get("episode_steps", 400),
                assisted_episode_steps=options.get("assisted_episode_steps", 400),
            )
        labels = tuple(body.info.action_space.semantics.dim_labels or ())
        if labels != JOINT_NAMES or body.info.control_hz != 20.0:
            raise ValueError(
                "EXPO requires the canonical seven left-arm joints at 20 Hz"
            )

    def _before_terminal_judge(self):
        pass

    def _model_observation(self, raw):
        from lia_policies.pi05_single_franka.client import letterbox

        now = (self.source if self.mode == "shadow" else self.body).clock.now_ns() / 1e9
        stamps = [
            (raw.state_time, 0.3),
            *((raw.image_times.get(k, float("nan")), 0.5) for k in ("cam0", "cam1")),
        ]
        if any(
            not np.isfinite(stamp) or not 0 <= now - stamp <= timeout
            for stamp, timeout in stamps
        ):
            raise ValueError("stale, future or missing observation source time")
        state = np.asarray(raw.state["joint_pos"], dtype=np.float32)
        if state.shape != (len(self.names),) or not np.isfinite(state).all():
            raise ValueError("finite feedback in contracted joint order required")
        return {
            "observation/state": state.copy()
            if self.model_settings is None
            else self.model_settings.model_state(state),
            "observation/image": letterbox(raw.images["cam0"]),
            "observation/wrist_image": letterbox(raw.images["cam1"]),
            "prompt": self.prompt,
        }

    def _read(self):
        from lia_workbench.integrations.inspect import observation_data

        raw = (
            self.source.get_observation()
            if self.mode == "shadow"
            else self.body.get_observation()
        )
        result = self._model_observation(raw)
        self.last = raw
        self.log({"event": "expo_observation", "observation": observation_data(raw)})
        return result

    def handle(self, request):
        from inspect_robots.scene import Scene
        from inspect_robots.types import Action
        from lia_workbench.integrations.inspect import observation_data

        operation = request.get("operation")
        if operation == "create_env":
            if self.created or request.get("contract") != self.contract:
                raise ValueError(
                    "EXPO task contract mismatch or duplicate environment creation"
                )
            if np.asarray(request.get("example_action")).shape != (1, len(self.names)):
                raise ValueError(
                    "EXPO action dimension differs from the contracted environment"
                )
            if (
                self.terminal_judge is not None
                and request.get("deferred_reward_protocol") != 1
            ):
                raise ValueError("EXPO server must support deferred reward protocol 1")
            self.created = True
            return {
                "env_id": "single_franka_cap",
                "task_description": self.prompt,
                "contract": self.contract,
                "deferred_reward_protocol": 1,
            }
        if not self.created or request.get("env_id") != "single_franka_cap":
            raise ValueError("create the contracted environment first")
        if operation == "reset":
            if self.mode == "train":
                if self.active:
                    self.body.stop()
                if self._prepare is not None:
                    self._prepare()
                self.last = self.body.reset(Scene("single_franka_cap", self.prompt))
                self.active = True
            else:
                from lia_workbench.experiments.pi05_single_franka import (
                    _wait_observation,
                )

                _wait_observation(self.source, self.cfg.startup_timeout_s)
            self.steps, self.done, self._pending_after = 0, False, None
            self.episode_steps = self.options.get("episode_steps", 400)
            self.finish_requested = False
            self.last_command_at = None
            self.step_source_times, self.reward_events = [], []
            self.outcome = (False, False, 0.0, 1.0)
            if self.terminal_judge is not None:
                self.terminal_judge.start()
            return {"observation": self._read(), "done": False}
        if operation == "step":
            if self.mode != "train" or not self.active or self.done:
                raise RuntimeError(
                    "motion is unavailable in shadow mode or outside an active episode"
                )
            proposed = np.asarray(request["action"], dtype=float)
            if proposed.shape != (7,) or not np.isfinite(proposed).all():
                raise ValueError("finite seven-joint action required")
            current = self.body.get_observation()
            self._model_observation(current)
            space = self.body.info.action_space
            max_step = np.asarray(space.semantics.max_step, dtype=float)
            if (
                max_step.shape != (7,)
                or not np.isfinite(max_step).all()
                or np.any(max_step <= 0)
            ):
                raise ValueError("finite positive device step limits required")
            measured = np.asarray(current.state["joint_pos"])
            lower, upper = (
                np.maximum(space.low, measured - max_step),
                np.minimum(space.high, measured + max_step),
            )
            if np.any(lower > upper):
                raise ValueError(
                    "measured joints cannot reach legal bounds within one step"
                )
            sent = np.clip(proposed, lower, upper)
            started = time.monotonic()
            source_started = self.body.clock.now_ns() / 1e9
            result = self.body.step(Action(sent))
            self.step_source_times.append(source_started)
            self._pending_after = result.observation
            self.last_command_at = started
            self.steps += 1
            self.log(
                {
                    "event": "expo_step",
                    "proposed_action": proposed,
                    "executed_action": sent,
                    "before": observation_data(current),
                    "after": observation_data(result.observation),
                    "rpc_seconds": time.monotonic() - started,
                }
            )
            return {"action": sent, "action_type": "policy"}
        if operation == "get_observation":
            obs = self._read()
            if (
                self.mode == "train"
                and self._pending_after is not None
                and not self.done
            ):
                label = self._reward() if self._reward is not None else None
                limit = self.steps >= self.episode_steps or (
                    self.finish_requested and self.steps >= 32
                )
                stopped_for_judge = False
                if self.terminal_judge is not None and (
                    self.terminal_judge.ready() or limit
                ):
                    self.body.stop()
                    stopped_for_judge = True
                    obs = self._read()
                    self._before_terminal_judge()
                    label = self.terminal_judge.finish()
                    for event in getattr(self.terminal_judge, "reward_events", []):
                        observed_at = (
                            self.terminal_judge.origin + event["episode_seconds"]
                        )
                        index = bisect_right(self.step_source_times, observed_at) - 1
                        if index >= 0:
                            self.reward_events.append(
                                {**event, "transition_index": index}
                            )
                    self.log(
                        {"event": "expo_reward_events", "events": self.reward_events}
                    )
                if label == "abort":
                    raise RuntimeError(
                        "operator aborted; unfinished transition is excluded from replay"
                    )
                self.done = (
                    label
                    in (
                        "success",
                        "failure",
                        "abort",
                    )
                    or limit
                )
                success = label == "success"
                terminal_reward = float(success)
                if stopped_for_judge:
                    terminal_reward = getattr(
                        self.terminal_judge, "terminal_reward", terminal_reward
                    )
                    if not isinstance(terminal_reward, (int, float)) or not np.isfinite(
                        terminal_reward
                    ):
                        raise ValueError("invalid terminal reward")
                self.outcome = (
                    self.done,
                    success,
                    terminal_reward,
                    float(not self.done),
                )
                self._pending_after = None
                self.log(
                    {
                        "event": "expo_reward",
                        "steps": self.steps,
                        "label": label,
                        "reward": self.outcome[2],
                        "done": self.done,
                    }
                )
                if self.done and not stopped_for_judge:
                    self.body.stop()
            done, success, reward, mask = self.outcome
            self.outcome = (done, success, 0.0, mask)
            reward_events, self.reward_events = self.reward_events, []
            return {
                "observation": obs,
                "done": done,
                "success": success,
                "reward": reward,
                "mask": mask,
                "reward_events": reward_events,
            }
        if operation == "get_info_for_step":
            done, success, reward, mask = self.outcome
            self.outcome = (done, success, 0.0, mask)
            return {"done": done, "success": success, "reward": reward, "mask": mask}
        if operation == "render":
            return {"frame": np.asarray(self.last.images["cam0"])}
        if operation == "shadow_result" and self.mode == "shadow":
            actions = np.asarray(request["actions"])
            if actions.shape != (50, 7) or not np.isfinite(actions).all():
                raise ValueError("shadow inference must return finite 50x7 actions")
            self.log(
                {
                    "event": "expo_shadow_result",
                    "actions": actions,
                    "metadata": request.get("metadata", {}),
                }
            )
            return {"motion_commands_sent": 0}
        raise ValueError(f"unsupported EXPO operation: {operation}")

    def close(self):
        try:
            if self.active:
                try:
                    self.body.stop()
                except BaseException as error:
                    self.log({"event": "stop", "confirmed": False, "error": str(error)})
                    raise
                else:
                    self.log({"event": "stop", "confirmed": True})
        finally:
            try:
                if self.terminal_judge is not None:
                    self.terminal_judge.close()
            finally:
                self.body.close()


class RecordedSource:
    """A fixed offline sample for shadow transport checks, never a hardware feedback source."""

    def __init__(self, root, instruction):
        import cv2
        import pyarrow.parquet as pq
        from inspect_robots.types import Observation
        from types import SimpleNamespace

        root = Path(root)
        info = json.loads((root / "meta/info.json").read_text())
        state = np.asarray(
            pq.read_table(
                root / info["data_path"].format(episode_index=0, episode_chunk=0),
                columns=["observation.state"],
            )["observation.state"][0].as_py()
        )
        images = {}
        for key, field in (
            ("cam0", "observation.images.cam_head"),
            ("cam1", "observation.images.wrist_left"),
        ):
            video = cv2.VideoCapture(
                str(
                    root
                    / info["video_path"].format(
                        episode_index=0, episode_chunk=0, video_key=field
                    )
                )
            )
            try:
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"recorded shadow cannot decode {field}")
                images[key] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            finally:
                video.release()
        self.clock = SimpleNamespace(now_ns=lambda: 0, id="recorded")
        self.sample = Observation(
            images=images,
            state={"joint_pos": state},
            instruction=instruction,
            state_time=0.0,
            image_times={"cam0": 0.0, "cam1": 0.0},
            extra={"clock_id": "recorded", "sample": "episode_000000/frame_0"},
        )

    def get_observation(self):
        return self.sample

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@contextmanager
def _recording(args):
    from lia_workbench import init

    run = init(
        project="expo-ft",
        name="single-left-expo-" + args.mode,
        config={
            "mode": args.mode,
            "uri": args.uri,
            "recorded_shadow": args.recorded_shadow,
            "reward": args.reward,
        },
    )
    try:
        yield run
    except BaseException:
        run.finish(exit_code=1)
        raise
    else:
        run.finish()


def _review_reward(decision, *, cancelled):
    import termios

    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(
        (
            "视觉评分尚未通过现场校准，本回合需人工确认。"
            if decision.get("review_reason") == "visual_calibration_incomplete"
            else "Jev 未达自动判定门槛，本回合数据已暂存。"
        )
        + f"结果={decision.get('outcome')}，分值={decision.get('outcome_probability')}；"
        f"阶段={decision.get('phase')}，分值={decision.get('phase_probability')}。\n"
        "机器人已停止。请人工复核：1 成功 / 2 失败 / 3 杯子倾倒 / 其他输入丢弃，输入后按 Enter：",
        flush=True,
    )
    while not cancelled():
        if select.select([sys.stdin], [], [], 0.1)[0]:
            answer = sys.stdin.readline()
            if cancelled():
                break
            label = {"1": "success", "2": "failure", "3": "cup_toppled"}.get(
                answer.strip(), "discard"
            )
            print(
                {
                    "success": "人工确认成功。",
                    "failure": "人工确认失败。",
                    "cup_toppled": "人工确认杯子倾倒，本回合失败。",
                    "discard": "人工选择丢弃本回合。",
                }[label],
                flush=True,
            )
            return label
    raise RuntimeError("reward review cancelled; no replay")


def _review_assisted_episode(*, cancelled):
    import termios

    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)

    def read_choice(prompt, choices):
        print(prompt, flush=True)
        while not cancelled():
            if select.select([sys.stdin], [], [], 0.1)[0]:
                line = sys.stdin.readline()
                if not line or cancelled():
                    break
                answer = line.strip().lower()
                if answer in choices:
                    return choices[answer]
                print("输入无效，请按提示选择并按 Enter。", flush=True)
        raise RuntimeError("assisted episode review cancelled; no replay")

    keep = read_choice(
        "机器人已停止。本回合有 GELLO 人工接管：1 保留并评分 / 2 丢弃，按 Enter 确认：",
        {"1": True, "2": False},
    )
    if keep:
        return "keep"
    return read_choice(
        "本回合将丢弃，不进入 replay。h + Enter 回 Home（会移动）；直接 Enter 保持当前位置：",
        {"h": "discard_home", "home": "discard_home", "": "discard"},
    )


def _wait_recovery(error, stop_confirmed, stop_error, *, cancelled):
    import termios

    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(
        f"EXPO 已暂停：{error}\n"
        + (
            "机器人已确认停止。"
            if stop_confirmed
            else f"停止尚未确认：{stop_error}。请先处理设备状态。"
        )
        + "连接保持。按 Enter 重新检查停止并返回准备流程；q + Enter 退出。",
        flush=True,
    )
    while not cancelled():
        if select.select([sys.stdin], [], [], 0.1)[0]:
            line = sys.stdin.readline()
            if not line:
                time.sleep(0.1)
                continue
            answer = line.strip().lower()
            if answer == "q":
                raise KeyboardInterrupt
            if answer == "":
                return
            print("请按 Enter 重新检查，或 q + Enter 退出。", flush=True)
    raise RuntimeError("episode recovery cancelled")


def _return_home(body, cfg, options, log):
    from dataclasses import replace
    from lia_policies.pi05_single_franka.home import HomeConfig
    from lia_workbench.experiments.pi05_single_franka import _home_episode

    home = HomeConfig.from_file(
        options.get(
            "home_file",
            Path(__file__).parent / "expo-ft" / "recorded_left_home.json",
        ),
        **{
            name: options["home_" + name]
            for name in ("duration_s", "tolerance_rad", "timeout_s")
            if "home_" + name in options
        },
    )
    if options.get("robot_profile") == "left_fr3_sharpa_position_v2":
        home = replace(home, hold_other_joints=True)
    with _home_episode(body, cfg, home) as records:
        for record in records:
            log(record)
    print("回 Home 完成，仍保持 EXPO 连接；准备好后按 Enter 开始。", flush=True)


def _prepare_episode(body, cfg, options, reward_mode, log, *, home_requested=False):
    if home_requested:
        _return_home(body, cfg, options, log)
    reward_hint = (
        "回合内：1 成功 / 2 失败 / q 中止回合。 "
        if reward_mode == "human"
        else "本回合结束后由 Jev 评分。 "
    )
    while True:
        command = (
            input(
                "机器人已停止。h + Enter 回 Home（会移动）；"
                "复位场景后直接按 Enter 开始；q + Enter 退出。 " + reward_hint
            )
            .strip()
            .lower()
        )
        if command == "":
            return
        if command == "q":
            raise KeyboardInterrupt
        if command not in ("h", "home"):
            print("请输入 h 回 Home，或直接按 Enter 开始下一回合。", flush=True)
            continue
        _return_home(body, cfg, options, log)


def main(argv=None):
    from websockets.sync.client import connect
    from lia_policies.pi05_single_franka.transport import packb, unpackb
    from lia_robots.robots.franka_single import (
        FrankaObservationSource,
        config as body_config,
        franka_single,
    )
    from websockets.exceptions import ConnectionClosedOK

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="lia-workbench/lia_workbench/experiments/expo-ft/config.single-left.json",
    )
    parser.add_argument("--uri", default="ws://127.0.0.1:8102")
    parser.add_argument("--mode", choices=("shadow", "train"), default="shadow")
    parser.add_argument(
        "--reward",
        choices=("human", "jev"),
        help="explicit reward provider; Jev judges terminal history after stopping",
    )
    parser.add_argument(
        "--reward-settings", default="data/rewards/single_franka_cap.jev.json"
    )
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--recover-hand", action="store_true")
    parser.add_argument(
        "--gello-settings",
        help="enable local left GELLO and verified foot-switch mapping",
    )
    parser.add_argument(
        "--recorded-shadow",
        help="LeRobot v2.1 root for a fixed offline observation, shadow mode only",
    )
    parser.add_argument("--arm-backend", choices=("trajectory", "streaming_impedance"))
    parser.add_argument(
        "--teleop-backend", choices=("gello_impedance", "streaming_impedance")
    )
    args = parser.parse_args(argv)
    options = json.loads(Path(args.config).read_text())
    model_settings = None
    is_sharpa = options.get("robot_profile") == "left_fr3_sharpa_position_v2"
    if is_sharpa:
        from lia_robots.robots.franka_single_sharpa import (
            config as body_config,
            franka_single_sharpa,
        )
        from lia_policies.pi05_single_franka.sharpa import SharpaConfig

        if args.mode != "train" or not options.get("local_rtc"):
            raise ValueError("Sharpa EXPO requires the local RTC training profile")
        model_settings = SharpaConfig(**options["policy"])
    if args.gello_settings and (
        args.mode != "train"
        or not options.get("local_rtc")
        or options.get("execution_mode") != "timed_trajectory"
    ):
        raise ValueError("GELLO requires the local RTC training configuration")
    if (
        options.get("local_rtc")
        and args.mode == "train"
        and options.get("execution_mode") == "timed_trajectory"
        and options["policy"].get("speed_scale", 1.0) != 1.0
    ):
        raise ValueError(
            "EXPO 20 Hz replay requires speed_scale=1; use deploy.py for slowed validation"
        )
    if options.get("local_rtc") and args.mode == "train" and args.reward != "jev":
        raise ValueError("local RTC requires --reward jev")
    backend_options = {
        key: getattr(args, key) or options.get(key)
        for key in ("arm_backend", "teleop_backend")
    }
    backend_options = {
        key: value for key, value in backend_options.items() if value is not None
    }
    cfg = body_config(options["robot_config"], **backend_options)
    options.update(arm_backend=cfg.arm_backend, teleop_backend=cfg.teleop_backend)
    if args.mode == "train" and args.reward is None:
        raise ValueError(
            "reward is not configured; select it before enabling online rollout"
        )
    if args.mode != "shadow" and args.recorded_shadow:
        raise ValueError("recorded observations cannot drive a robot")
    if args.mode == "shadow" and args.reward is not None:
        raise ValueError(
            "use tasks/test_jev/build_request.py for recorded reward evaluation"
        )
    if args.mode == "train" and not sys.stdin.isatty():
        raise ValueError("episode preparation requires an interactive terminal")
    judge_client = None
    if args.reward == "jev":
        from lia_policies.pi05_single_franka.jev_reward import DecisionsClient, load_key

        judge_client = DecisionsClient(
            load_key(args.env_file), json.loads(Path(args.reward_settings).read_text())
        )
        judge_client.check_access()
    body = (
        franka_single_sharpa(
            options["robot_config"],
            intervention=bool(args.gello_settings),
            recover_hand=args.recover_hand,
            **backend_options,
        )
        if is_sharpa
        else franka_single(
            options["robot_config"],
            control_mode="expo_intervention"
            if args.gello_settings
            else "timed_trajectory",
            **backend_options,
        )
    )

    def reward():
        if select.select([sys.stdin], [], [], 0)[0]:
            return {"1": "success", "2": "failure", "q": "abort"}.get(
                sys.stdin.readline().strip()
            )
        return None

    with _recording(args) as run, ExitStack() as resources:
        operator_input = None
        if args.gello_settings:
            from lia_robots.teleop.gello import GelloInput

            if is_sharpa:
                from lia_robots.teleop.gello_sharpa import GelloSharpaInput

                GelloInput = GelloSharpaInput
            operator_input = GelloInput(
                json.loads(Path(args.gello_settings).read_text())
            )
            resources.callback(operator_input.close)
        terminal_judge = None
        if judge_client is not None:
            from lia_workbench.experiments.expo_jev_reward import JevEpisodeReward

            terminal_judge = JevEpisodeReward(
                body,
                judge_client,
                directory=run.dir / "reward",
                log=run.log,
                review=lambda decision: _review_reward(
                    decision,
                    cancelled=lambda: bool(options.get("local_rtc"))
                    and client.cancel.is_set(),
                ),
            )
        source = None
        if args.mode == "shadow":
            instruction = options["policy"].get(
                "prompt", "Pick up the cup lid and place it on the cocktail glass."
            )
            source = resources.enter_context(
                RecordedSource(args.recorded_shadow, instruction)
                if args.recorded_shadow
                else FrankaObservationSource(cfg, instruction)
            )
        rollout_class = Rollout
        if options.get("local_rtc") and args.mode == "train":
            from lia_workbench.experiments.expo_rtc_rollout import RtcRollout

            rollout_class = RtcRollout
        client = rollout_class(
            cfg,
            options,
            mode=args.mode,
            body=body,
            source=source,
            reward=reward if args.reward == "human" else None,
            terminal_judge=terminal_judge,
            prepare=lambda: _prepare_episode(
                body,
                cfg,
                options,
                args.reward,
                run.log,
                home_requested=(
                    client.take_discard_home_request()
                    if operator_input is not None
                    else False
                ),
            ),
            log=run.log,
            **(
                dict(
                    recover=lambda error, stopped, stop_error: _wait_recovery(
                        error, stopped, stop_error, cancelled=client.cancel.is_set
                    )
                )
                if options.get("local_rtc") and args.mode == "train"
                else {}
            ),
            **(
                dict(model_settings=model_settings)
                if model_settings is not None
                else {}
            ),
            **(
                {
                    "operator_input": operator_input,
                    "review_assisted": lambda: _review_assisted_episode(
                        cancelled=client.cancel.is_set
                    ),
                }
                if operator_input is not None
                else {}
            ),
        )
        resources.callback(client.close)
        socket = resources.enter_context(
            connect(
                args.uri,
                compression=None,
                max_size=16 * 1024 * 1024,
                open_timeout=10.0,
                close_timeout=1.0,
                ping_interval=None,
            )
        )
        print("EXPO connected; mode=" + args.mode, flush=True)
        try:
            while True:
                try:
                    message = socket.recv(timeout=0.1)
                except ConnectionClosedOK:
                    break
                except TimeoutError:
                    if (
                        args.mode == "train"
                        and not options.get("local_rtc")
                        and client.active
                        and not client.done
                        and client.last_command_at is not None
                        and time.monotonic() - client.last_command_at
                        > cfg.hold_timeout_s
                    ):
                        raise TimeoutError(
                            "remote EXPO command deadline exceeded; stopping"
                        )
                    continue
                request = unpackb(message)
                try:
                    response = client.handle(request)
                except Exception as error:
                    socket.send(packb({"status": "error", "message": str(error)}))
                    raise
                socket.send(packb({"status": "success", **response}))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
