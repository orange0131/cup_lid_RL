"""Station protocol adapter for the upstream EXPO-FT distributed actor."""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from .setup import IDENTITY, ROOT, LOCAL, sha
from .model import CAMERAS, FIELDS, PROMPTS, WINDOW


def verify(meta):
    if meta.get("dual_policy") != os.environ.get("DUAL_POLICY", "base"):
        raise ValueError("Local EXPO policy version mismatch")
    if meta["train_rtc"]["record_sha256"] != IDENTITY:
        raise ValueError("Unexpected deployment identity")


def attach(base, meta):
    meta["dual_policy"] = "base"
    verify(meta)
    return base


def expo_path():
    root = ROOT / "expo-ft"
    sys.path[:0] = [str(LOCAL / "expo-deps"), str(root), str(root / "expo_ft/agents/vla/openpi/src")]


def parameters(file, version):
    from safetensors import safe_open
    from single_franka.policy_transfer import unflatten

    if sha(file) != version:
        raise ValueError("Invalid EXPO policy digest")
    with safe_open(str(file), framework="flax") as archive:
        manifest = json.loads(archive.metadata()["manifest"])
        s = manifest["settings"]
        if not (
            manifest["identity"] == IDENTITY
            and manifest["version"] > 0
            and s["action_dim"] == 58
            and s["replan_steps"] == WINDOW
            and tuple(s["critic_camera_keys"]) == CAMERAS
            and s["edit_scale"] == 0.02
            and not s["edit_action_xyzg"]
            and s["N"] == s["n_edit_samples"] == 8
        ):
            raise ValueError("Wrong EXPO policy contract")
        values = unflatten({k: archive.get_tensor(k) for k in archive.keys()})
    if set(values) != {"vla", "encoder", "editor", "critic"}:
        raise ValueError("Incomplete EXPO snapshot")
    return values, manifest


class Actor:
    def __init__(self, policy):
        self.policy = policy
        self.received_ns = None

    def infer(self, obs, rtc_context=None):
        from openpi_client import rtc

        start = time.monotonic_ns()
        context = dict(protocol=1, has_previous=False)
        if rtc_context is not None:
            c = rtc.validate_context(rtc_context)
            delay = c.inference_delay_steps
            if delay:
                a = np.asarray(c.previous_actions)
                if not delay <= len(a) <= 50:
                    raise ValueError("Invalid committed prefix length")
                context.update(
                    has_previous=True,
                    reference_actions=np.pad(a, ((0, 50 - len(a)), (0, 0)), mode="edge"),
                    delay_steps=delay,
                    overlap_steps=len(a),
                    source_inference_id=c.token,
                )
        actions = self.policy(obs, rtc_context=context)
        end = time.monotonic_ns()
        result = dict(
            actions=actions,
            policy_timing=dict(infer_ms=(end - start) / 1e6),
            diagnostic_timing=dict(
                server_receive_monotonic_ns=self.received_ns,
                policy_inference_start_monotonic_ns=start,
                policy_inference_end_monotonic_ns=end,
                policy_total_ms=(end - start) / 1e6,
            ),
        )
        if rtc_context is not None:
            np.testing.assert_allclose(actions[:delay], c.previous_actions[:delay], atol=1e-5, rtol=1e-5)
            result["rtc"] = rtc.make_receipt(c)
        return result


def serve(args, meta, server):
    if not args.enable_train_rtc:
        raise RuntimeError("EXPO requires Train RTC")
    expo_path()
    import jax
    from single_franka.distributed_policy import DistributedPolicy

    if jax.default_backend() != "gpu":
        raise RuntimeError("Local CUDA required")
    version = os.environ["DUAL_POLICY"]
    meta["dual_policy"] = version
    verify(meta)
    obs = {
        "observation/state": np.zeros(58, np.float32),
        "prompt": PROMPTS[0],
        **{k: np.zeros((224, 224, 3), np.uint8) for k in FIELDS},
    }
    values, manifest = parameters(Path(os.environ["DUAL_WEIGHTS"]), version)
    policy = DistributedPolicy(Path(meta["checkpoint"]), obs, dual=True)
    stats = policy.install(values, manifest)
    actor = Actor(policy)
    actions = actor.infer(obs)["actions"]
    if actions.shape != (50, 58) or not np.isfinite(actions).all():
        raise ValueError("Invalid EXPO output")
    meta.update(
        rtc_warmed_up=True,
        rtc_warmed_prefix_lengths=list(range(11)),
        hardware_output=False,
        warmed_up=True,
        smoke_action_shape=[50, 58],
        smoke_finite=True,
        rtc_smoke_action_shape=[50, 58],
        rtc_warm_infer_ms=stats["warmed_p95_s"] * 1000,
        expo_version=manifest["version"],
        vla_step=manifest["vla_step"],
    )
    print("EXPO-FT ready", stats, flush=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(meta, indent=2))
    if not args.smoke_only:
        server(actor, host="127.0.0.1", port=args.port, metadata=meta).serve_forever()


def serve_candidate(args, meta, station):
    # Keep the workstation's exact wire protocol, but use EXPO's pinned OpenPI model.
    import importlib.util

    source = station / "src/openpi/serving/websocket_policy_server.py"
    spec = importlib.util.spec_from_file_location("station_server", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from deploy.fr3_sharpa_runtime.timing import timed_server_class

    return serve(args, meta, timed_server_class(module.WebsocketPolicyServer))


def launch(args, meta, station):
    # The station imports its own openpi.shared.delta_paper during preflight.
    # Start EXPO with a fresh module registry after validating the station metadata.
    payload = json.dumps(
        dict(
            station=str(station),
            meta=meta,
            port=args.port,
            enable_train_rtc=args.enable_train_rtc,
            smoke_only=args.smoke_only,
            report=str(args.report) if args.report else None,
        )
    )
    os.execv(sys.executable, [sys.executable, "-m", "dual.editor", payload])


if __name__ == "__main__":
    from types import SimpleNamespace

    args = SimpleNamespace(**json.loads(sys.argv[1]))
    if args.report:
        args.report = Path(args.report)
    serve_candidate(args, args.meta, Path(args.station))
