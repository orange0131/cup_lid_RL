"""Real eight-device updates and policy transfer to a local GPU, without hardware."""

import json
import os
from pathlib import Path
import time

import cloudpickle
import jax
import numpy as np

from expo_ft.env.env_client import EnvClient
from scripts.lemon.validate_update import counters, parameter_probes, runtime_info
from single_franka.policy_transfer import send_policy
from expo_ft.utils.learner_timing import LearnerTiming


def run(
    agent,
    processor,
    observation,
    *,
    steps,
    utd_ratio,
    replicated_sharding,
    output,
    expected_action_shape,
    **kwargs,
):
    from configs.model.expo_single_franka_rtc import get_config
    from configs.task.single_franka_rtc import get_config as task_config

    if steps < 2:
        raise ValueError("two real updates required")
    output = Path(output)
    config, task = get_config(), task_config()
    settings = json.loads(json.dumps(config.to_dict()))
    settings.update(
        critic_camera_keys=list(agent.critic_camera_keys),
        edit_action_xyzg=agent.edit_action_xyzg,
    )
    source = Path(os.environ["EXPO_VALIDATION_BUFFER"])
    report = dict(
        status="running",
        robot_connected=False,
        runtime=runtime_info(),
        batch_size=processor.batch_size,
        utd_ratio=utd_ratio,
        before=counters(agent),
        updates=[],
    )

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    timing = LearnerTiming(output.parent / 'phase_timing.jsonl', mode='staged')
    client = EnvClient(
        "127.0.0.1",
        int(os.environ.get("EXPO_VALIDATION_PORT", "8122")),
        strict_rpc=True,
    )
    try:
        fingerprints = {}
        before = parameter_probes(agent)
        run_id = "offline_distributed_" + output.parent.name
        report["initial_transfer"] = send_policy(
            client._call_operation,
            agent,
            version=0,
            contract=task.control_contract.to_dict(),
            settings=settings,
            run_id=run_id,
            fingerprints=fingerprints,
        )
        save()
        initial = client._call_operation("actor_validate", dict(seed=123))
        np.testing.assert_equal(
            np.asarray(initial["actions"]).shape, expected_action_shape
        )
        assert np.isfinite(initial["actions"]).all()
        replay = processor.replay_buffer
        replay.clear()
        files = sorted(source.glob("*.pkl"))
        for path in files:
            with path.open("rb") as stream:
                replay.insert(cloudpickle.load(stream))
        replay.restore_success_marks()
        if os.environ.get("EXPO_VALIDATE_LEGACY_ELIGIBILITY") == "1":
            # Controlled labels validate gradients only; source files stay untouched.
            report["synthetic_eligibility_on_recorded_replay"] = True
            replay.dataset_dict["episode_human_assisted"][: replay._size] = 0
            replay.dataset_dict["vla_eligible"][: replay._size] = True
            replay.dataset_dict["is_hil"][: replay._size] = False
            replay.restore_success_marks()
        if processor.update_blocked_reason() is not None:
            raise ValueError("recorded replay not ready for validation")
        report["replay_transitions"] = len(files)
        rng = jax.device_put(jax.random.PRNGKey(100), replicated_sharding)
        for i in range(steps):
            batch, actor_batch, rng = processor.next_batch(rng)
            if actor_batch is None:
                raise ValueError(
                    "recorded successful windows required to validate VLA gradients"
                )
            started = time.monotonic()
            agent = agent.replace(
                rng=jax.device_put(agent.rng, replicated_sharding), _infer_cache=None
            )
            agent, metrics = agent.update(
                agent, batch, utd_ratio, actor_batch, cache_infer=False,
                timing=timing, update_index=i + 1,
            )
            metrics = jax.device_get(metrics)
            scalars = {
                k: float(np.asarray(v))
                for k, v in metrics.items()
                if np.asarray(v).size == 1
            }
            assert all(np.isfinite(v) for v in scalars.values()), scalars
            report["updates"].append(
                dict(
                    seconds=time.monotonic() - started,
                    counters=counters(agent),
                    metrics=scalars,
                )
            )
            save()
        after = parameter_probes(agent)
        changed = {key: bool(np.any(before[key] != after[key])) for key in before}
        assert all(changed.values()), changed
        report["changed"] = changed
        report["updated_transfer"] = send_policy(
            client._call_operation,
            agent,
            version=1,
            contract=task.control_contract.to_dict(),
            settings=settings,
            run_id=run_id,
            fingerprints=fingerprints,
        )
        result = client._call_operation("actor_validate", dict(seed=123))
        assert result["version"] == 1 and np.isfinite(result["actions"]).all()
        np.testing.assert_equal(
            np.asarray(result["actions"]).shape, expected_action_shape
        )
        report["unchanged_transfer"] = send_policy(
            client._call_operation,
            agent,
            version=2,
            contract=task.control_contract.to_dict(),
            settings=settings,
            run_id=run_id,
            fingerprints=fingerprints,
        )
        assert report["unchanged_transfer"]["bytes"] == 0
        report.update(
            status="passed",
            local_device=result["device"],
            after=counters(agent),
            action_max_change_rad=float(
                np.max(np.abs(result["actions"] - initial["actions"]))
            ),
            local_inference_version=result["version"],
        )
        save()
        return agent
    except BaseException as error:
        report.update(
            status="failed", error=str(error), error_type=type(error).__name__
        )
        save()
        raise
    finally:
        client.close()
