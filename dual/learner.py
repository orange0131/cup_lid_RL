"""Filesystem transport around the upstream EXPO-FT learner and batch processor."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile
import threading
import time

import jax
import numpy as np
from openpi.training import sharding
from expo_ft.agents.alg.expo_ft import load_agent, restore_checkpoint, save_checkpoint
from expo_ft.agents.alg.agent import initialize_checkpoint_dir
from expo_ft.agents.vla.pi05 import build_pi05
from expo_ft.data.batch_processor import BatchProcessor
from expo_ft.data.replay_buffer import create_replay_buffer
from expo_ft.utils.update_schedule import EpisodeUpdateSchedule
from single_franka.expert_data import bind_expert_contract
from single_franka.policy_transfer import flatten, inference_parameters
from .experts import Experts, select, episode
from .model import CAMERAS, FIELDS, WINDOW, PROMPTS, contract, recipe
from .setup import sha, IDENTITY
from .replay import REWARD_VERSION

MIX = dict(latest_episodes=20, expert_batch_size=16, online_success_batch_size=48)
ROOT = Path("checkpoint").resolve()
WORK = Path("work").resolve()


def layout():
    devices = jax.devices()
    if [d.id for d in devices] != list(range(4)) or any(d.platform != "gpu" for d in devices):
        raise RuntimeError("Need four CUDA devices")
    np.testing.assert_array_equal(
        jax.pmap(lambda x: jax.lax.psum(x, "d"), axis_name="d")(np.arange(4)), [6] * 4
    )
    mesh = jax.sharding.Mesh(
        np.array(devices).reshape(1, 4), (sharding.BATCH_AXIS, sharding.FSDP_AXIS)
    )
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    print("FSDP", mesh, devices)
    return mesh, data, rep


def build(cfg, resume):
    mesh, data, rep = layout()
    actor, state, target, opts, meta = build_pi05(cfg, 42, mesh, data, rep, resume, PROMPTS[0])
    actor.action_dim = actor.state_dim = 58
    opts.update(critic_camera_keys=CAMERAS, cache_inference=False)
    agent = load_agent(
        42,
        np.zeros((224, 224, 9), np.float32),
        np.zeros(58, np.float32),
        np.zeros(58, np.float32),
        actor,
        state,
        target,
        opts,
        meta,
        mesh,
        data,
        rep,
        resume,
        WINDOW,
        PROMPTS[0],
        False,
    )
    print("Created", type(agent).__name__, "resume", resume)
    return agent


def publish(agent, cfg, n, *, directory=WORK):
    from safetensors.flax import save_file

    file = directory / f"expo-{n}.safetensors"
    settings = cfg.to_dict()
    for key in list(settings):
        if key.startswith("pi05_"):
            del settings[key]
    settings.update(critic_camera_keys=list(CAMERAS), edit_action_xyzg=False)
    meta = dict(
        identity=IDENTITY,
        settings=settings,
        version=n,
        run_id="dual-14999-lid",
        reward_version=REWARD_VERSION,
        vla_step=int(agent.actor_train_state.step),
    )
    params = dict(flatten(inference_parameters(agent)))
    if not any("lora" in key for key in params):
        raise ValueError("Missing LoRA")
    tmp = directory / "pending.safetensors"
    save_file(params, str(tmp), metadata={"manifest": json.dumps(meta)})
    tmp.replace(file)
    if directory == WORK:
        print("Published", file.name, sha(file), "VLA step", meta["vla_step"])
    return file


def train(agent, processor, utd, index):
    batch, supervision, _ = processor.next_batch(jax.random.PRNGKey(index))
    agent = agent.replace(rng=jax.device_put(agent.rng, agent.actor.replicated_sharding))
    agent, metrics = agent.update(agent, batch, utd, supervision, cache_infer=False)
    jax.block_until_ready(metrics)
    if not all(np.isfinite(np.asarray(m)).all() for m in jax.tree.leaves(metrics)):
        raise ValueError("Non-finite training metrics")
    print(
        "EXPO update",
        index,
        "VLA step",
        int(agent.actor_train_state.step),
        processor.actor_batch_info,
        {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0},
    )
    return agent


def processor(replay, pool, agent, utd):
    return BatchProcessor(
        replay,
        None,
        agent.data_sharding,
        64,
        utd,
        0,
        True,
        False,
        prefetch_batches=1,
        vla_expert_pool=pool,
        vla_expert_batch_size=16,
        vla_autonomous_only=True,
        vla_allow_missing=True,
    )


def buffer(cfg, capacity):
    return create_replay_buffer(
        cfg, np.zeros(58, np.float32), capacity, PROMPTS[0], WINDOW, 42, critic_camera_keys=CAMERAS
    )


def smoke(cfg, plan, manifest):
    # Isolated fixture. No demonstration is inserted into the production replay.
    agent = build(cfg, False)
    pool = Experts(plan, {**manifest, "episodes": manifest["episodes"][:1]}, agent.actor)
    x, u, stage, views = pool.episodes[0]
    replay = buffer(cfg, 128)
    for i in range(128):
        obs = {
            "observation/state": x[i],
            "prompt": PROMPTS[stage[i]],
            **{k: image[i] for k, image in zip(FIELDS, views, strict=True)},
        }
        replay.insert(
            dict(
                observations=obs,
                actions=u[i],
                rewards=float(i == 127),
                masks=float(i != 127),
                dones=i == 127,
                is_hil=False,
                is_success=True,
                episode_success=True,
                episode_human_assisted=False,
                vla_eligible=True,
            )
        )
    print("Isolated validation only. Temporary snapshot and replay will be discarded.")
    p = processor(replay, pool, agent, 20)

    def sample(a):
        params = dict(flatten(inference_parameters(a)["vla"]))
        return {
            k: np.asarray(v).copy()
            for k, v in params.items()
            if "lora_b" in k or "action_out_proj" in k
        }

    before = sample(agent)
    for step in (1, 2):
        agent = train(agent, p, 20, step)
    after = sample(agent)
    changed = [k for k in before if not np.array_equal(before[k], after[k])]
    if not all(any(s in k for k in changed) for s in ("lora_b", "action_out_proj")):
        raise RuntimeError(f"No VLA/LoRA change: {changed}")
    print("PASS changed LoRA/VLA leaves", len(changed), changed[:4])
    from safetensors import safe_open

    with tempfile.TemporaryDirectory() as test_dir:
        file = publish(agent, cfg, 2, directory=Path(test_dir))
        with safe_open(str(file), framework="flax") as saved:
            assert json.loads(saved.metadata()["manifest"])["vla_step"] == 2
            assert set(k.split("/")[0] for k in saved.keys()) == {
                "vla",
                "encoder",
                "editor",
                "critic",
            }
            for k in changed:
                np.testing.assert_array_equal(saved.get_tensor("vla/" + k), after[k])
        print("PASS temporary EXPO snapshot", file.stat().st_size, "bytes")


def run(cfg, plan, manifest):
    from .replay import transitions

    manager, resume = initialize_checkpoint_dir(
        WORK / "checkpoints", keep_period=20, overwrite=False, resume=True
    )
    bind_expert_contract(WORK, manifest, MIX, resuming=resume)
    budget = EpisodeUpdateSchedule(
        threading.Condition(), 0, episodes_per_batch=10, updates_per_batch=20
    )
    seen = {}
    inbox = WORK / "accepted"
    pool = Experts(plan, manifest, None)
    if resume:
        meta = manager.metadata(manager.latest_step()).custom_metadata
        seen = dict(meta["seen"])
    print("Ready for reviewed episodes", len(seen), "expert windows", pool.size, flush=True)
    # Keep the four GPUs free before the first full collection batch.
    while sum(f.name not in seen for f in inbox.glob("*.npz")) < 10:
        time.sleep(3)
    gpu_lock = (WORK / "learner.lock").open("a")
    fcntl.flock(gpu_lock, fcntl.LOCK_EX)
    agent = build(cfg, resume)
    pool.actor = agent.actor
    if resume:
        agent = restore_checkpoint(manager, agent)
        meta = manager.metadata(manager.latest_step()).custom_metadata
        budget.restore(None, metadata=meta["schedule"])
        seen = dict(meta["seen"])
        if len(seen) != budget.accepted_episodes or meta["identity"] != IDENTITY:
            raise ValueError("Checkpoint metadata mismatch")
    replay = buffer(cfg, 100000)
    for name, digest in seen.items():
        if sha(inbox / name) != digest:
            raise ValueError("Replay changed on resume")
        for frame in transitions(inbox / name):
            replay.insert(frame)
    if resume and not (WORK / f"expo-{len(seen)}.safetensors").exists():
        publish(agent, cfg, len(seen))
    while True:
        new = sorted(
            (f for f in inbox.glob("*.npz") if f.name not in seen),
            key=lambda f: (f.stat().st_mtime_ns, f.name),
        )[:10]
        if len(new) < 10:
            time.sleep(3)
            continue
        for file in new:
            count = 0
            for frame in transitions(file):
                replay.insert(frame)
                count += 1
            budget.add_episode(count, ready=True)
            seen[file.name] = sha(file)
        p = processor(replay, pool, agent, 20)
        while budget.runnable():
            budget.begin()
            agent = train(agent, p, 20, budget.completed + 1)
            budget.finish()
        del p
        save_checkpoint(
            manager,
            agent,
            len(seen),
            custom_metadata=dict(
                identity=IDENTITY,
                schedule=budget.snapshot(),
                seen=[[name, digest] for name, digest in seen.items()],
            ),
        )
        manager.wait_until_finished()
        publish(agent, cfg, len(seen))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["inspect", "smoke", "learner"])
    op = parser.parse_args().op
    plan = contract(ROOT)
    cfg = recipe(ROOT)
    ids = WORK / "confirmed-experts.json"
    confirmed = json.loads(ids.read_text()) if op == "learner" else None
    if op == "learner" and not isinstance(confirmed, list):
        raise ValueError("Expected reviewed source recording IDs")
    manifest = select(
        ROOT, [Path(os.environ["EXPO_EXPERT_ROOT"]) / k / "lerobot1210" for k in "AB"], confirmed
    )
    if op == "inspect":
        layout()
        lengths = [len(episode(plan, ep)[0]) for ep in manifest["episodes"]]
        print(
            "Lid-only expert frames", sum(lengths), "50-step windows", sum(n - 49 for n in lengths)
        )
        (WORK / "candidate-experts.json").write_text(
            json.dumps([e["id"] for e in manifest["episodes"]], indent=2)
        )
        print("Verified 20 candidate demonstrations")
    elif op == "smoke":
        smoke(cfg, plan, manifest)
    else:
        run(cfg, plan, manifest)


if __name__ == "__main__":
    main()
