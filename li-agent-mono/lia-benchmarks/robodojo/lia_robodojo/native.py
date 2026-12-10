"""Official Isaac environment backend. Imported only inside the native worker."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
from omegaconf import OmegaConf

from .configuration import RunConfig
from .benchmark import layouts, resolve_native
from .assets import robot_configurations
from .contracts import native_observation, native_outcome
from .benchmark import describe_native
from .protocol import RemoteError
from .results import normalize_native, read_json
from .runtime import verify_installation


class NativeBackend:
    def __init__(self, config: RunConfig, native_dir: Path, *, defer_initialize=False):
        native_dir = native_dir.resolve()
        native_dir.mkdir(parents=True, exist_ok=True)
        self.config, self.native_dir = config, native_dir
        root = Path(config.source_root).resolve()
        self.description = describe_native(root, config.task, config.runtime_profile)
        self.description["runtime"] = verify_installation(config.runtime_profile, root)
        if (
            not (root / "lia-source.json").exists()
            or (root / "PREPARATION_FAILED").exists()
        ):
            raise ValueError(
                "prepare the pinned environment-only source tree before launching the worker"
            )
        self.description["robot_configs"] = robot_configurations(root)
        (native_dir / "robot-configs.json").write_text(
            json.dumps(self.description["robot_configs"], indent=2) + "\n"
        )
        sys.path[:0] = [str(root), str(root / "XPolicyLab")]
        os.chdir(root)
        os.environ["ROBODOJO_RUN_ID"] = config.run_id
        os.environ["LIA_ROBODOJO_NATIVE_DIR"] = str(native_dir)
        self.layout_index = layouts(root, config.task, config.benchmark_seed)
        self.env = None
        self.app = None
        self.monitor = None
        self.layout = None
        self.completed = False
        if not defer_initialize:
            try:
                self.initialize()
            except BaseException:
                traceback.print_exc()
                self.close(exit_code=1)
                raise

    def initialize(self):
        config, native_dir = self.config, self.native_dir
        root = Path(config.source_root).resolve()
        # Start the same PhysX failure monitor and zero-delay render settings as main.py.
        from src.eval_client.physx_warning_monitor import get_monitor

        self.monitor = get_monitor()
        self.monitor.start(
            enabled=bool(
                resolve_native(
                    root, config.task, config.benchmark_seed
                ).eval_cfg.physx_monitor_enabled
            )
        )
        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        launch_args = ["--headless", "--enable_cameras", "--device", "cuda:0"]
        if config.runtime_profile == "isaac61":
            # The pinned Lab experience describes SDK 5 extensions. Keep its
            # launcher/settings but select the shipped SDK 6 Python experience.
            import isaacsim

            launch_args += [
                "--experience",
                str(
                    Path(isaacsim.__file__).parent / "apps/isaacsim.exp.base.python.kit"
                ),
            ]
        args = parser.parse_args(launch_args)
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

        add_zero_delay_kit_args(args)
        self.app = AppLauncher(args, limit_cpu_threads=32).app
        if config.runtime_profile == "isaac61":
            from isaacsim.core.utils.stage import create_new_stage

            create_new_stage()
        # Kit loads bundled modules ahead of site-packages. Record what native
        # code actually imports as well as the installed distribution pins.
        import torch
        import warp

        self.description["runtime"]["effective_versions"] = {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "warp": warp.__version__,
        }
        expected_warp = "1.16.0" if config.runtime_profile == "isaac61" else "1.8.2"
        installed = self.description["runtime"]["packages"]
        if (
            torch.__version__ != installed["torch"]
            or np.__version__ != installed["numpy"]
            or warp.__version__ != expected_warp
        ):
            raise ValueError(
                "Kit loaded unexpected torch/Warp modules; runtime needs revalidation"
            )
        from src.eval_client.eval_env import create_eval_env

        resolved = resolve_native(root, config.task, config.benchmark_seed)
        self.resolved = resolved
        collect = resolved.eval_cfg.observation.collect_freq
        interval = 1 / (resolved.sim.dt * collect)
        if not float(interval).is_integer() or resolved.sim.decimation != 1:
            raise ValueError(
                "unexpected official policy/physics timing; adapter needs revalidation"
            )
        self.description["control_hz"] = float(collect)
        resume = None
        result_path = native_dir / "_result.json"
        if result_path.exists():
            if read_json(native_dir / "source.json") != self.description["identity"]:
                raise ValueError(
                    "cannot resume results from a different upstream or asset revision"
                )
            result = read_json(result_path)
            details = result["details"]
            episodes = normalize_native(
                result,
                [details[str(i)]["layout_id"] for i in range(result["eval_time"])],
            )
            resume = {
                "save_dir": str(native_dir),
                "details": details,
                "success_nums": sum(e["success"] for e in episodes),
                "fail_nums": sum(not e["success"] for e in episodes),
                "total_score": sum(e["score"] for e in episodes),
                "abandoned_layout_ids": [],
            }
        self.env = create_eval_env(
            resolved, self.app, resume_state=resume, environment_only=True
        )
        (native_dir / "resolved-config.json").write_text(
            json.dumps(OmegaConf.to_container(resolved, resolve=True), indent=2) + "\n"
        )
        (native_dir / "source.json").write_text(
            json.dumps(self.description["identity"], indent=2) + "\n"
        )

    def describe(self):
        return self.description

    def _physics_count(self):
        return int(self.env.sim._sim_step_counter)

    def _observation(self, raw):
        provenance = {
            key: "measured_joint_position"
            for key in ("left_arm_joint_state", "right_arm_joint_state")
        }
        provenance.update(
            left_ee_pose="native_world_pose_wxyz",
            right_ee_pose="native_world_pose_wxyz",
        )
        for robot in self.env.robot_manager.robot_list:
            if robot.type != "target":
                continue
            key = self.env.robot_manager.process_name(robot.gripper_name)
            if key in raw["state"]:
                provenance[key] = "last_native_control_normalized"
            else:
                # Native ObsManager lacks the gripper field before its first control.
                value = self.env.robot_manager.get_end_effector_real_val(robot, [0])[0][
                    0
                ]
                lo, hi = robot.gripper_scale
                norm = (
                    (value - lo) / (hi - lo)
                    if robot.gripper_move["sign"] == 1
                    else (hi - value) / (hi - lo)
                )
                raw["state"][key] = np.array([norm], dtype=np.float64)
                provenance[key] = "measured_gripper_normalized_initial"
        timestamp = self._physics_count() * float(self.env.sim.physics_dt)
        result = native_observation(raw, timestamp, provenance)
        for name, image in result["images"].items():
            if list(image.shape) != self.description["cameras"][name]:
                raise ValueError(
                    f"camera {name} disagrees with the declared observation space"
                )
        return result

    def _check_asset_bounds(self):
        actual = []
        for robot in self.env.robot_manager.robot_list:
            if robot.type != "target":
                continue
            art = self.env.robot_manager.robot_key[
                self.env.robot_manager.robot_list.index(robot)
            ]
            bounds = art.data.joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
            actual.extend(bounds.tolist() + [[0.0, 1.0]])
        bounds = np.asarray(actual, dtype=np.float64)
        if (
            bounds.shape != (14, 2)
            or not np.allclose(bounds[:, 0], self.description["low"], atol=1e-5, rtol=0)
            or not np.allclose(
                bounds[:, 1], self.description["high"], atol=1e-5, rtol=0
            )
        ):
            raise ValueError(
                "USD articulation limits differ from the official URDF; refusing to guess action bounds"
            )

    def reset(self, layout_id: int, inspect_seed: int | None):
        if type(layout_id) is not int or not 0 <= layout_id < len(self.layout_index):
            raise RemoteError(
                "missing_layout",
                f"native saved-layout index {layout_id} does not exist",
            )
        self.layout = self.layout_index[layout_id]
        self.completed = False
        destination = self.native_dir / "layouts" / f"{layout_id}.json"
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(self.layout["path"], destination)
        self.env.reset(seed=[layout_id])
        if (
            not self.env.scene_manager.layout_manager.layout_valid[0]
            or 0 in self.env.unstable_envs
        ):
            raise RuntimeError(
                "unstable_layout: official layout validation excluded the scene"
            )
        self._check_asset_bounds()
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()  # Registers task scoring once, as run_eval does.
        if getattr(self.env, "interact", False) and hasattr(
            self.env, "query_support_arm_traj"
        ):
            self.env.query_support_arm_traj(env_idx=0)
        raw = self.env.get_obs()
        observation = self._observation(raw)
        meta = {
            **self.layout,
            "benchmark_seed": self.config.benchmark_seed,
            "inspect_seed": inspect_seed,
            "task": self.config.task,
            "upstream_commit": self.description["identity"]["upstream_commit"],
            "asset_revision": self.description["identity"]["asset_revision"],
            "physics_step": self._physics_count(),
        }
        return {"observation": observation, "metadata": meta}

    def step(self, action: dict):
        before = self._physics_count()
        self.env.take_action(action)
        done = bool(self.env.end_flag[0])
        raw = self.env.last_native_observation[0] if done else self.env.get_obs()
        observation = self._observation(raw)
        percent = (
            self.env.reward_manager.get_score()[0]
            if hasattr(self.env, "get_score")
            else None
        )
        reward = float(self.env.last_native_reward[0])
        outcome = native_outcome(
            done=done,
            success=bool(self.env.success[0]),
            action_count=int(self.env.take_action_cnt[0]),
            step_limit=int(self.env.step_lim),
            reward=reward,
            score_percent=percent,
            unstable=0 in self.env.unstable_envs,
        )
        outcome.update(
            layout_id=self.layout["layout_id"],
            benchmark_seed=self.config.benchmark_seed,
            physics_step=self._physics_count(),
            physics_steps=self._physics_count() - before,
            sim_dt=float(self.env.sim.physics_dt),
            synthetic=False,
        )
        if done:
            self.env.finalize_eval([0])
            self.completed = True
        return {"observation": observation, "outcome": outcome}

    def abort(self, reason):
        self.env._abort_video_writers()
        return {
            "complete": False,
            "reason": reason,
            "layout_id": self.layout["layout_id"] if self.layout else None,
        }

    def close(self, *, exit_code=0):
        # Kit's default close terminates Python. Clean external resources first,
        # and preserve failures instead of letting Isaac 5.1 replace them with 0.
        env, self.env = self.env, None
        try:
            if env is not None:
                env.close()
        except BaseException:
            traceback.print_exc()
            exit_code = 1
        monitor, self.monitor = self.monitor, None
        try:
            if monitor is not None:
                monitor.shutdown()
        except BaseException:
            traceback.print_exc()
            exit_code = 1
        app, self.app = self.app, None
        if exit_code:
            # AppLauncher may create Kit and fail before assigning self.app.
            # Even then Kit's atexit hook must not replace this failure with 0.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        if app is not None:
            app.close()
        return exit_code
