"""In-process RGBDWAM experiment using embodiment observations and binary Wuji presets."""

from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import asdict
import json
from pathlib import Path
import threading

from lia_workbench import log
from lia_workbench.execution import cancelled
from lia_workbench.integrations.model import stage_model
from .embodiment import BinaryWuji, ExperimentCancelled, model_observation


PLACEHOLDER_PRESETS = {
    side: {
        "open": [0.0] * 20,
        "grasp": [
            0.6,
            -0.3,
            0.8,
            0.8,
            0.8,
            0.0,
            1.0,
            0.8,
            0.8,
            0.0,
            1.0,
            0.8,
            0.8,
            0.0,
            1.0,
            0.8,
            0.8,
            0.0,
            1.0,
            0.8,
        ],
    }
    for side in ("left", "right")
}


class _CancellableWuji(BinaryWuji):
    def __init__(self, *args, command_scope, **kwargs):
        super().__init__(*args, **kwargs)
        self._command_scope = command_scope
        self._commands = command_scope()
        self._stop_lock = threading.Lock()
        self._done = threading.Event()
        self._watcher = None
        self._error = None

    def reset(self, scene, *, seed=None):
        self._close_watcher()
        self._commands.cancel()
        observation = super().reset(scene, seed=seed)
        self._commands = self._command_scope()
        self._error = None
        self._done.clear()
        context = copy_context()
        self._watcher = threading.Thread(
            target=lambda: context.run(self._watch),
            name="rgbdwam-cancellation",
            daemon=True,
        )
        self._watcher.start()
        return observation

    def _watch(self):
        while not self._done.wait(0.02):
            if cancelled():
                try:
                    self.stop()
                except Exception as error:
                    self._error = error
                return

    def check(self):
        if self._error is not None:
            raise self._error
        if cancelled():
            raise ExperimentCancelled("RGBDWAM experiment cancelled")

    def stop(self):
        self._commands.cancel()
        with self._stop_lock:
            super().stop()

    def step(self, action):
        with self._commands.activate():
            self.check()
            return super().step(action)

    def _close_watcher(self):
        self._done.set()
        if self._watcher is not None:
            self._watcher.join(timeout=3.0)
            if self._watcher.is_alive():
                raise TimeoutError("RGBDWAM cancellation stop did not finish")
            self._watcher = None

    def close(self):
        self._close_watcher()
        super().close()


@contextmanager
def experiment(config):
    from inspect_robots.errors import SafetyAbort
    from inspect_robots.scene import Scene
    from lia_policies.rgbdwam import RgbdWamPolicy
    from lia_policies.rgbdwam.runtime import BundleRuntime
    from lia_robots.core.control import CommandScope
    from lia_robots.robots.devices import wuji
    from lia_robots.robots.franka_wuji import config as body_config, franka_wuji
    from lia_robots.robots.sensors import SensorConfig
    from lia_workbench.integrations.inspect import episode

    path = config.get("robot_config", "data/robots/franka_wuji.isaac.yaml")
    bundle = Path(config.get("bundle", "data/models/wuji_head_duet16d_20261013"))
    instruction = config.get(
        "instruction",
        "Hold the tomato bunch, pick off one tomato, and place it in the tray.",
    )
    options = dict(config.get("body", {}))
    options["control_hz"] = 30.0
    cfg = body_config(path, **options)
    head = config.get("head", "cam0")
    camera = cfg.cameras[head]
    depth_key = config.get("depth_key", "head_depth")
    depth_config = cfg.sensors.get(depth_key)
    if depth_config is None:
        depth = config.get(
            "depth",
            {
                "kind": "depth",
                "topic": "/cam0/depth/image_raw",
                "height": camera.height,
                "width": camera.width,
                "encoding": "32FC1",
            },
        )
        depth_config = SensorConfig(**depth)
    if depth_config.kind != "depth":
        raise ValueError("RGBDWAM requires a depth sensor")
    options["sensors"] = {**options.get("sensors", {}), depth_key: asdict(depth_config)}
    cfg = body_config(path, **options)
    calibration = json.loads(
        (bundle / "metadata/binary_policy/meta/calibration.json").read_text()
    )
    thresholds = [
        (
            calibration["thresholds"][side]["open_below"],
            calibration["thresholds"][side]["grasp_above"],
        )
        for side in ("left", "right")
    ]
    presets = {
        side: {**PLACEHOLDER_PRESETS[side], **config.get("presets", {}).get(side, {})}
        for side in ("left", "right")
    }
    with ExitStack() as resources:
        runtime = BundleRuntime(bundle, **config.get("model", {}))
        resources.callback(runtime.close)
        if instruction not in runtime.runtime.texts:
            raise ValueError("instruction has no bundled text embedding")
        setup = None
        if config.get("reset_scene", cfg.use_sim_time):
            if not cfg.use_sim_time:
                raise ValueError("scene reset requires a simulated embodiment")
            from lia_sim.control import SceneControl
            from lia_sim.episode import SceneEpisodes

            setup = SceneEpisodes(resources.enter_context(SceneControl()))
        body = franka_wuji(path, setup=setup, **options)
        resources.callback(body.close)
        view = _CancellableWuji(
            body,
            hand_names=tuple(wuji(side).joints for side in ("left", "right")),
            thresholds=thresholds,
            presets=presets,
            command_scope=CommandScope,
        )

        def prepare_observation(_):
            return model_observation(
                view.get_observation(),
                head=head,
                depth_key=depth_key,
                simulated=cfg.use_sim_time,
            )

        def inference(event):
            now = body.clock.now_ns() / 1e9
            log(
                {
                    "event": "rgbdwam_inference",
                    **event,
                    "input_age_s": now - event["state_time_s"],
                    "image_age_s": now - event["image_time_s"],
                }
            )

        def policy(_):
            log(
                {
                    "event": "experiment_setup",
                    "body_config": asdict(cfg),
                    "bundle": str(bundle.resolve()),
                    "joint_names": body.info.action_space.semantics.dim_labels,
                    "model": stage_model(asdict(body.model)),
                    "model_digest": body.model.digest,
                    "presets": presets,
                    "placeholder_presets": [
                        f"{side}.{state}"
                        for side in ("left", "right")
                        for state in ("open", "grasp")
                        if state not in config.get("presets", {}).get(side, {})
                    ],
                    "depth_processing": "metric_depth_without_refinement",
                    "depth_sensor": asdict(depth_config),
                    "thresholds": thresholds,
                    "action_semantics": asdict(view.info.action_space.semantics),
                    "state_spec": asdict(view.info.observation_space.state),
                }
            )
            return RgbdWamPolicy(
                view.info,
                client=runtime,
                prepare_observation=prepare_observation,
                check=view.check,
                on_inference=inference,
                replan_steps=config.get("replan_steps", 24),
            )

        try:
            with episode(
                lambda: view,
                policy,
                Scene("rgbdwam", instruction),
                max_steps=config.get("max_steps", 300),
                seed=config.get("seed"),
            ) as records:

                def run_records():
                    try:
                        yield from records
                    except (ExperimentCancelled, SafetyAbort):
                        if not cancelled():
                            raise

                yield run_records()
        finally:
            log({"event": "rgbdwam_end", "cancelled": cancelled()})
