"""Inspect/OpenPI recording contracts; native GPU acceptance is separate."""

from lia_workbench.record.store import JournalStore
import numpy as np
import pytest
from inspect_robots import Scene
from inspect_robots.eval import eval
from inspect_robots.task import Task
from inspect_robots.scorer import Score
from inspect_robots.controller import DefaultController

openpi = pytest.importorskip("lia_policies.openpi")
LiberoPolicy, LiberoConfig = openpi.LiberoPolicy, openpi.LiberoConfig
from lia_workbench.record.journal import Journal, verify
from lia_workbench.record.codec import encode, read_array
from lia_libero.rollout import LiberoEmbodiment, FiniteApprover


class NativeContractPeer:
    def __init__(self, failure=None):
        self.time = 0.0
        self.failure = failure
        self.commands = []

    def observation(self):
        return {
            "state": {
                "time_s": self.time,
                "physics_steps": round(self.time / 0.002),
                "libero_state": np.array([0, 0, 1, 0, 0, 0, 0.03, -0.03], np.float32),
                "q": np.array([0] * 7 + [0.03, -0.03], np.float32),
                "object_positions": np.array(
                    [[0, 0, 0.9], [0, 0, 0.9], [0, 0, 0.9], [0.2, 0, 0.9]], np.float32
                ),
                "bowl_plate_contact_force": np.zeros((1, 1, 3), np.float32),
            },
            "images": {
                k: np.full((256, 256, 3), 10, np.uint8) for k in ("agentview", "wrist")
            },
            "camera_metadata": {"agentview": {}, "wrist": {}},
        }

    def call(self, method, **parameters):
        if method == "observe":
            return self.observation()
        if self.failure:
            raise self.failure
        self.commands.append(parameters["action"].copy())
        samples = []
        for _ in range(25):
            self.time += 0.002
            samples.append(self.observation()["state"])
        return {
            "observation": self.observation(),
            "samples": samples,
            "applied_action": np.clip(parameters["action"], -1, 1),
        }

    def close(self):
        pass


class ModelContractPeer:
    def __init__(self):
        self.calls = []

    def reset(self):
        pass

    def infer(self, request):
        self.calls.append(request)
        return {
            "actions": np.array(
                [[0.1, 0, 0, 0, 0, 0, -1], [0.2, 0, 0, 0, 0, 0, -1]], np.float32
            )
        }


def test_openpi_inspect_records_model_chunk_and_physical_interval(tmp_path):
    native, model = NativeContractPeer(), ModelContractPeer()
    with Journal(
        tmp_path / "run",
        run_id="openpi-contract",
        metadata={"purpose": "unit contract"},
    ) as journal:
        body = LiberoEmbodiment(native, journal, max_steps=4)
        policy = LiberoPolicy(
            body.info,
            client=model,
            config=LiberoConfig(replan_steps=2),
            on_inference=lambda receipt: journal.append(
                "model_inference",
                encode(receipt, journal),
                observation_id=body.observation_id,
            ),
        )

        class Measured:
            name = "task_measurement"

            def __call__(self, trial, scene):
                return Score(value=float(body.success))

        logs = eval(
            Task(
                "recorded_openpi",
                [Scene("one", "put the bowl on the plate")],
                Measured(),
                max_steps=4,
            ),
            policy,
            body,
            controller=DefaultController(replan_interval=2),
            approver=FiniteApprover(),
            log_dir=str(tmp_path / "inspect"),
            fail_on_error=True,
        )
        assert logs[0].status == "success"
        assert len(model.calls) == 2 and len(native.commands) == 4
        assert model.calls[0]["observation/image"].shape == (224, 224, 3)
        assert model.calls[0]["observation/state"].shape == (8,)
        events = journal.events()
        assert len([e for e in events if e["kind"] == "native_feedback"]) == 100
        for event in (e for e in events if e["kind"] == "operation_terminal"):
            operation = journal.operation(event["operation_id"])
            assert operation["status"] == "succeeded"
            assert operation["result"]["target_arrival"] is None
            action = operation["request"]["action"]
            assert action["meta"]["inference_id"]
            assert action["meta"]["chunk_index"] in (0, 1)
        assert body.success is False
        journal.finish("completed")
    assert verify(tmp_path / "run")["operations"] == 4
    with Journal.open(tmp_path / "run") as reader:
        event = next(
            e
            for e in reader.events()
            if e["kind"] == "model_inference" and e["payload"]["status"] == "succeeded"
        )
        actions = read_array(
            event["payload"]["output"]["actions"],
            lambda ref: (tmp_path / "run/blobs" / ref["blob_sha256"]).read_bytes(),
        )
        np.testing.assert_array_equal(actions[:, 0], np.array([0.1, 0.2], np.float32))


@pytest.mark.parametrize(
    "failure,status",
    [(RuntimeError("native fault"), "failed"), (KeyboardInterrupt(), "cancelled")],
)
def test_native_failure_and_cancel_have_durable_terminal(tmp_path, failure, status):
    from inspect_robots import Action

    with Journal(tmp_path / "run", run_id="openpi-fault", metadata={}) as journal:
        body = LiberoEmbodiment(NativeContractPeer(failure), journal)
        body.reset(Scene("one", "put the bowl on the plate"))
        with pytest.raises(type(failure)):
            body.step(Action(np.array([0, 0, 0, 0, 0, 0, -1], np.float32)))
        terminal = next(
            e for e in journal.events() if e["kind"] == "operation_terminal"
        )
        operation = journal.wait(terminal["operation_id"], timeout_s=0)
        assert operation["status"] == status
        assert operation["result"]["physical_stop_confirmed"] is False
        journal.finish("failed")
    assert verify(tmp_path / "run")["operations"] == 1


@pytest.mark.parametrize("stage", ["model", "journal", "policy"])
def test_rollout_startup_failure_closes_owned_worker(tmp_path, monkeypatch, stage):
    import sys
    from types import SimpleNamespace
    from openpi_client import websocket_client_policy
    from lia_libero import rollout as libero_rollout

    scene = tmp_path / "scene"
    usd = scene / "model" / "localized" / "model.usda"
    usd.parent.mkdir(parents=True)
    usd.write_text("")
    (scene / "conversion.json").write_text("{}")
    source = tmp_path / "source.xml"
    source.write_text("<mujoco/>")
    initial = tmp_path / "initial.npz"
    initial.write_bytes(b"initial state")
    output = tmp_path / "rollout"

    class OwnedWorker:
        closed = False
        process = SimpleNamespace(returncode=0)
        close_result = {"physical_stop_confirmed": False}

        def close(self):
            self.closed = True

    worker = OwnedWorker()
    monkeypatch.setattr(libero_rollout, "LocalProcess", lambda *args, **kwargs: worker)

    def model(*args, **kwargs):
        if stage == "model":
            raise RuntimeError("model startup failed")
        return SimpleNamespace(get_server_metadata=lambda: {})

    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", model)
    if stage == "journal":

        def journal(*args, **kwargs):
            raise RuntimeError("journal startup failed")

        journal_factory = journal
    if stage == "policy":

        def policy(*args, **kwargs):
            raise RuntimeError("policy startup failed")

        monkeypatch.setattr(openpi, "LiberoPolicy", policy)

    from lia_workbench.runtime import Workbench

    with Workbench(
        None,
        JournalStore(
            output, journal_factory=journal_factory if stage == "journal" else Journal
        ),
    ) as wb:

        def execute(run):
            return libero_rollout.execute(
                run,
                isaac_python=sys.executable,
                usd=usd,
                source_xml=source,
                initial_state=initial,
            )

        if stage == "journal":
            with pytest.raises(RuntimeError, match="journal startup failed"):
                wb.start_evaluation(execute)
            assert not worker.closed  # No worker is acquired before its Run exists.
        else:
            identity = wb.start_evaluation(execute)
            result = wb.wait_run(identity, 5)
            assert result["status"] == "failed", result
            assert result["error"]["message"] == f"{stage} startup failed"
            assert worker.closed
            assert verify(output / identity)["status"] == "failed"


def test_source_receipt_uses_installed_packages_outside_checkout(tmp_path, monkeypatch):
    import importlib
    from types import SimpleNamespace
    from lia_libero.rollout import source_receipt
    import lia_libero

    packages = {}
    for name in ("lia_libero", "lia_workbench", "lia_policies.openpi", "lia_sim"):
        package = tmp_path / "site-packages" / name
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "module.py").write_text(f"# {name}\n")
        packages[name] = SimpleNamespace(origin=str(package / "__init__.py"))
    scene = tmp_path / "site-packages/lia_sim/libero_isaac"
    scene.mkdir()
    (scene / "environment.py").write_text("# scene\n")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: packages[name])
    monkeypatch.chdir(tmp_path)
    receipt = source_receipt()
    assert receipt["lia_libero/module.py"]
    assert receipt["lia_workbench/module.py"]
    assert receipt["lia_policies.openpi/module.py"]
    assert receipt["lia_sim/libero_isaac/environment.py"]
    assert all(len(digest) == 64 for digest in receipt.values())
