"""Learned pi05 LIBERO rollout through Inspect, recorded in the Lia journal."""

from lia_workbench.record.store import JournalStore
import argparse
from pathlib import Path
import json
import hashlib
from importlib.metadata import version
import time
import uuid
import numpy as np
from inspect_robots import (
    ActionSemantics,
    Box,
    CameraSpec,
    EmbodimentInfo,
    Observation,
    ObservationSpace,
    StateField,
    StateSpec,
    StepResult,
    Scene,
)
from lia_workbench.transport.process import LocalProcess
from lia_workbench.record.journal import Journal, verify
from lia_workbench.record.codec import encode
from .task import ReleasedOn
from lia_workbench.run import RunCancelled


class FiniteApprover:
    def review(self, action, store):
        from inspect_robots.errors import SafetyAbort

        value = np.asarray(action.data)
        if value.shape != (7,) or not np.isfinite(value).all():
            raise SafetyAbort("invalid learned action")
        # robosuite clips normalized OSC input. Record raw and applied values
        # separately; no motion planner or scripted task action is substituted.
        return action


class LiberoEmbodiment:
    """Inspect embodiment for the Isaac LIBERO Panda scene, using an injected journal.

    Executes native control intervals through the worker and delegates task
    evidence evaluation to ReleasedOn. Policy inference is supplied separately.
    """

    def __init__(self, client, journal, *, max_steps=300, settle_steps=0):
        self.client, self.journal, self.max_steps = client, journal, max_steps
        self.observation_id, self.steps, self.ingress = None, 0, 0
        self.last_state, self.success = None, False
        self.task, self.settle_steps = ReleasedOn(), settle_steps
        self.info = EmbodimentInfo(
            "libero_panda_isaac",
            Box(
                (7,),
                -np.ones(7),
                np.ones(7),
                ActionSemantics(
                    "eef_delta_pose",
                    rotation_repr="axis_angle",
                    gripper="continuous",
                    frame="world",
                ),
            ),
            ObservationSpace(
                cameras=(
                    CameraSpec("agentview", 256, 256, 3),
                    CameraSpec("wrist", 256, 256, 3),
                ),
                state=StateSpec((StateField("libero_state", (8,), "m,rad,m"),)),
            ),
            control_hz=20.0,
            is_simulated=True,
            capabilities=frozenset({"self_paced", "renderable", "privileged_success"}),
            environment_id="Isaac/LIBERO/put_the_bowl_on_the_plate",
            docs="Normalized world EEF deltas scaled 0.05m/0.5rad; -1 opens, +1 closes. One step physically executes 50ms; no target-arrival assertion.",
        )

    def _sample(self, stream, source_time, payload, operation_id=None):
        self.ingress += 1
        sample_id = uuid.uuid4().hex
        self.journal.append(
            "sample",
            {
                "sample_id": sample_id,
                "sample": {
                    "stream": stream,
                    "clock_id": "isaac:simulation",
                    "source_time_ns": round(source_time * 1e9),
                    "received_time_ns": time.monotonic_ns(),
                    "ingress_sequence": self.ingress,
                    "payload": encode(payload, self.journal),
                },
            },
            operation_id=operation_id,
        )
        return sample_id

    def _observe(self, packet, operation_id=None):
        state = packet["state"]
        self.last_state = state
        t = state["time_s"]
        refs = {}
        refs["native_state"] = self._sample("native_state", t, state, operation_id)
        for key, image in packet["images"].items():
            image = np.ascontiguousarray(image)
            refs[key] = self._sample(
                key,
                t,
                {
                    "type": "ImageFrame",
                    "width": image.shape[1],
                    "height": image.shape[0],
                    "step": image.shape[1] * 3,
                    "encoding": "rgb8",
                    "data": image.tobytes(),
                    "capture": "synchronous frozen physics render",
                    "physics_steps": state["physics_steps"],
                    "renderer_metadata": packet["camera_metadata"][key],
                },
                operation_id,
            )
        obs = Observation(
            images={k: v[:, ::-1].copy() for k, v in packet["images"].items()},
            state={"libero_state": state["libero_state"]},
            instruction="put the bowl on the plate",
            state_time=t,
            image_times={k: t for k in packet["images"]},
            extra={
                "clock_id": "isaac:simulation",
                "camera_transform": "horizontal_flip_native_topdown_to_training",
                "physics_steps": state["physics_steps"],
            },
        )
        self.observation_id = uuid.uuid4().hex
        self.journal.append(
            "observation",
            {
                "samples": refs,
                "state": encode(state, self.journal),
                "model_observation": encode(obs, self.journal),
            },
            observation_id=self.observation_id,
            operation_id=operation_id,
        )
        return obs

    def reset(self, scene, *, seed=None):
        if self.observation_id is not None:
            raise RuntimeError(
                "a fresh owned worker is required for each initial state"
            )
        observation = self._observe(self.client.call("observe"))
        from inspect_robots import Action

        for index in range(self.settle_steps):
            observation, operation = self._execute(
                Action(np.array([0, 0, 0, 0, 0, 0, -1], np.float32)),
                kind="benchmark_initialization",
            )
            self.journal.append(
                "initialization_step",
                {
                    "index": index,
                    "source": "OpenPI examples/libero/main.py num_steps_wait",
                },
                operation_id=operation,
                observation_id=self.observation_id,
            )
        return observation

    def _execute(self, action, *, kind="physical_control_interval"):
        op = self.journal.start_operation(
            {
                "kind": kind,
                "duration_s": 0.05,
                "action": encode(action, self.journal),
                "before_time_s": self.last_state["time_s"],
            },
            observation_id=self.observation_id,
        )
        try:
            reply = self.client.call("step", action=np.asarray(action.data, np.float32))
            self.journal.append_many(
                [
                    {
                        "kind": "native_feedback",
                        "operation_id": op,
                        "payload": encode(sample, self.journal),
                    }
                    for sample in reply["samples"]
                ]
            )
            observation = self._observe(reply["observation"], op)
            self.journal.complete_operation(
                op,
                "succeeded",
                {
                    "meaning": "physical 50ms control interval executed",
                    "target_arrival": None,
                    "final_observation_id": self.observation_id,
                    "after_time_s": self.last_state["time_s"],
                    "applied_action": encode(reply["applied_action"], self.journal),
                },
            )
        except BaseException as error:
            self.journal.complete_operation(
                op,
                "cancelled"
                if isinstance(error, (KeyboardInterrupt, RunCancelled))
                else "failed",
                {
                    "error": {"type": type(error).__name__, "message": str(error)},
                    "physical_stop_confirmed": False,
                    "interval_execution_confirmed": False,
                    "cancellation_scope": "caller"
                    if isinstance(error, (KeyboardInterrupt, RunCancelled))
                    else None,
                },
            )
            raise
        self.last_interval = reply["samples"]
        return observation, op

    def step(self, action):
        observation, op = self._execute(action)
        self.steps += 1
        for sample in self.last_interval:
            evidence = self.task.evaluate(sample)
        evidence = {"step": self.steps, **evidence}
        self.success = self.task.success
        goal = evidence["original_on"]
        self.journal.append(
            "task_evidence",
            evidence,
            operation_id=op,
            observation_id=self.observation_id,
        )
        if self.steps % 5 == 0:
            print(
                "ROLLOUT",
                self.steps,
                "time",
                round(self.last_state["time_s"], 3),
                "eef",
                self.last_state["libero_state"][:3].tolist(),
                "bowl",
                self.last_state["object_positions"][0].tolist(),
                "goal",
                goal,
                flush=True,
            )
        return StepResult(
            observation,
            reward=float(goal),
            terminated=self.success,
            truncated=self.steps >= self.max_steps,
            termination_reason="stable_released_on" if self.success else None,
            info={"libero": evidence},
        )

    def close(self):
        self.client.close()


def source_receipt():
    """Hash the actual installed client sources, independent of checkout layout."""
    from importlib.util import find_spec

    sources = {}
    for name in ("lia_libero", "lia_workbench", "lia_policies.openpi", "lia_sim"):
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"missing source package: {name}")
        root = Path(spec.origin).resolve().parent
        folder = root / "libero_isaac" if name == "lia_sim" else root
        files = sorted(folder.rglob("*.py"))
        if not files:
            raise RuntimeError(f"missing source files: {folder}")
        for file in files:
            sources[name + "/" + str(file.relative_to(root))] = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()
    return sources


class ControlledClient:
    """Native interval admission, preserving the benchmark's worker protocol."""

    def __init__(self, run, client):
        self.run, self.client, self.closed = run, client, False

    def call(self, method, **parameters):
        if self.closed:
            raise RuntimeError("native embodiment view is closed")
        return self.run.call(self.client.call, method, **parameters)

    def close(self):
        self.closed = True


class OwnedWorker:
    def __init__(self, client):
        self.client = client

    def close(self):
        self.client.close()
        return {
            "worker_exit_code": self.client.process.returncode,
            "shutdown": self.client.close_result,
        }


def execute(
    run,
    *,
    isaac_python,
    usd,
    source_xml,
    initial_state,
    port=8017,
    max_steps=300,
    settle_steps=10,
):
    """One learned evaluation, usable from workbenchd's configured entry points."""
    from inspect_robots.task import Task
    from inspect_robots.scorer import Score
    from inspect_robots.controller import DefaultController
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    from lia_policies.openpi import LiberoPolicy
    from lia_workbench.evaluation import evaluate

    if max_steps < 1 or settle_steps < 0:
        raise ValueError("invalid rollout step limits")
    usd, source_xml, initial_state = map(Path, (usd, source_xml, initial_state))
    provenance = {
        "executed_source_sha256": source_receipt(),
        "source_receipt_scope": "client installation; native runtime is reported by worker",
        "source_xml": {"sha256": hashlib.sha256(source_xml.read_bytes()).hexdigest()},
        "initial_state": {
            "sha256": hashlib.sha256(initial_state.read_bytes()).hexdigest()
        },
        "conversion": json.loads(
            (usd.resolve().parents[2] / "conversion.json").read_text()
        ),
        "software": {
            p: version(p)
            for p in (
                "lia-workbench",
                "lia-benchmark-libero",
                "lia-policies",
                "openpi-client",
                "inspect-robots",
                "numpy",
            )
        },
    }
    run.journal.append("provenance", provenance)
    client = LocalProcess(
        [
            str(Path(isaac_python).resolve()),
            "-m",
            "lia_libero.worker",
            "--usd",
            str(usd.resolve()),
            "--source-xml",
            str(source_xml.resolve()),
            "--initial-state",
            str(initial_state.resolve()),
        ],
        log=run.journal.path / "native-worker.log",
    )
    run.own(OwnedWorker(client))
    model = WebsocketClientPolicy(host="127.0.0.1", port=port)
    if hasattr(model, "_ws"):
        run.own(model._ws)  # The pinned upstream client exposes no close() method.
    run.journal.append("model_server", model.get_server_metadata())
    body = LiberoEmbodiment(
        ControlledClient(run, client),
        run.journal,
        max_steps=max_steps,
        settle_steps=settle_steps,
    )
    policy = LiberoPolicy(
        body.info,
        client=model,
        on_inference=lambda receipt: run.journal.append(
            "model_inference",
            encode(receipt, run.journal),
            observation_id=body.observation_id,
        ),
    )

    class MeasuredTask:
        name = "stable_released_on"

        def __call__(self, trial, scene):
            return Score(value=float(body.success))

    run.journal.append("native_runtime", encode(client.call("describe"), run.journal))
    result = evaluate(
        run,
        Task(
            "libero_bowl_on_plate",
            [Scene("pinned_initial_state", "put the bowl on the plate")],
            MeasuredTask(),
            max_steps=max_steps,
        ),
        policy,
        body,
        controller=DefaultController(replan_interval=5),
        approver=FiniteApprover(),
        fail_on_error=True,
    )
    return {**result, "task_success": body.success, "steps": body.steps}


def export_actions(path):
    """Portable JSONL of every initialization and model action, from durable evidence."""
    from lia_workbench.record.codec import read_array

    with (
        Journal.open(path) as reader,
        (Path(path) / "actions.jsonl").open("w") as output,
    ):
        for event in reader.events():
            if event["kind"] != "operation_requested":
                continue
            request = event["payload"]
            data = read_array(
                request["action"]["data"],
                lambda ref: (Path(path) / "blobs" / ref["blob_sha256"]).read_bytes(),
            )
            operation = reader.operation(event["operation_id"])
            output.write(
                json.dumps(
                    {
                        "operation_id": event["operation_id"],
                        "kind": request["kind"],
                        "before_time_s": request["before_time_s"],
                        "action": data.tolist(),
                        "status": operation["status"],
                        "result": operation["result"],
                    }
                )
                + "\n"
            )


from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import MISSING, OmegaConf


@dataclass
class RolloutConfig:
    isaac_python: str = MISSING
    usd: str = MISSING
    source_xml: str = MISSING
    initial_state: str = MISSING
    port: int = 8017
    max_steps: int = 300
    settle_steps: int = 10
    cleanup_timeout_s: float = 180.0


ConfigStore.instance().store(name="libero_rollout", node=RolloutConfig)


@hydra.main(version_base=None, config_name="libero_rollout")
def main(cfg):
    from lia_workbench.runtime import Workbench
    from lia_workbench.configuration import save_run_config

    output = Path(HydraConfig.get().runtime.output_dir)
    parameters = OmegaConf.to_container(cfg, resolve=True)
    for name in ("isaac_python", "usd", "source_xml", "initial_state"):
        parameters[name] = to_absolute_path(parameters[name])
    timeout = parameters.pop("cleanup_timeout_s")
    with Workbench(
        None, JournalStore(output / "runs"), cleanup_timeout_s=timeout
    ) as wb:

        def evaluation(run):
            save_run_config(
                run.journal.path,
                {**parameters, "cleanup_timeout_s": timeout},
                OmegaConf.to_container(HydraConfig.get(), resolve=False),
                list(HydraConfig.get().overrides.task),
            )
            return execute(run, **parameters)

        identity = wb.start_evaluation(evaluation, metadata={"parameters": parameters})
        (output / "run-id.txt").write_text(identity + "\n")
        try:
            result = wb.wait_run(identity)
        except KeyboardInterrupt:
            wb.cancel_run(identity)
            result = wb.wait_run(identity)
        path = output / "runs" / identity
        export_actions(path)
        report = {**verify(path), "lifecycle": result}
        (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        print("RECORDED", json.dumps(report), flush=True)
        if result["status"] not in {"completed", "cancelled"}:
            raise RuntimeError(f"rollout failed: {result}")


if __name__ == "__main__":
    main()
