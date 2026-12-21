"""Batch-online IQL on measured dual-arm state, stage and issued joint targets."""

import argparse
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import threading
import time
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .replay import validate
from .setup import IDENTITY, ROOT, sha


def schedule():
    path = ROOT / "expo-ft/expo_ft/utils/update_schedule.py"
    spec = importlib.util.spec_from_file_location("schedule", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EpisodeUpdateSchedule(
        threading.Condition(), 0, episodes_per_batch=10, updates_per_batch=20
    )


def transitions(file):
    with np.load(file, allow_pickle=False) as obj:
        d = dict(obj)
    validate(d)
    if (
        d["identity"].item() != IDENTITY
        or d["episode"].item() != file.stem
        or d["reward"].item() not in (-1, 0, 1)
    ):
        raise ValueError("Replay provenance mismatch")
    idx = np.flatnonzero(d["source"] <= 1)
    x = d["x"][idx]
    action = np.clip((d["u"][idx] - x[:, :58]) / 0.1, -1, 1)
    reward = np.zeros((len(idx), 1), np.float32)
    reward[-1] = d["reward"].item()
    discount = np.zeros_like(reward)
    discount[:-1, 0] = 0.999 ** np.diff(idx)
    return np.hstack([x, action, np.roll(x, -1, axis=0), reward, discount])


def net(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, outputs)
    )


class Learner:
    def __init__(self, device):
        self.device = device
        models = [net(119, 2), net(61, 1), net(61, 58)]
        for m in models:
            m.to(device)
        self.models = models
        self.q, self.v, self.pi = (
            [DDP(m, device_ids=[device.index] if device.type == "cuda" else None) for m in models]
            if dist.is_initialized()
            else models
        )
        self.target = deepcopy(models[0]).requires_grad_(False)
        self.opts = [torch.optim.Adam(m.parameters(), lr=3e-4) for m in models]

    def step(self, data, critic_steps=20):
        for _ in range(critic_steps):
            batch = data[torch.randint(len(data), (64,), device=self.device)]
            s, a, nxt, reward, gamma = torch.split(batch, [61, 58, 61, 1, 1], dim=1)
            sa = torch.cat([s, a], dim=1)
            q = self.q(sa)
            with torch.no_grad():
                y = reward + gamma * self.models[1](nxt)
                target = self.target(sa).amin(dim=1, keepdim=True)
            adv = target - self.v(s)
            loss = (q - y).square().mean() + (torch.where(adv > 0, 0.7, 0.3) * adv.square()).mean()
            self.opts[0].zero_grad()
            self.opts[1].zero_grad()
            loss.backward()
            self.opts[0].step()
            self.opts[1].step()
            with torch.no_grad():
                for slow, fast in zip(self.target.parameters(), self.models[0].parameters()):
                    slow.lerp_(fast, 0.005)
        policy = ((self.pi(s).tanh() - a).square() * (3 * adv.detach()).clamp(-5, 4).exp()).mean()
        if not torch.isfinite(policy + loss):
            raise ValueError("Nonfinite loss")
        self.opts[2].zero_grad()
        policy.backward()
        self.opts[2].step()
        return loss.item(), policy.item()

    def save(self, out, budget, seen):
        n = len(seen)
        with (out / "pending.npz").open("wb") as f:
            np.savez(
                f,
                identity=IDENTITY,
                **{k: v.cpu().numpy() for k, v in self.models[2].state_dict().items()},
            )
        file = out / f"editor-{n}.npz"
        (out / "pending.npz").replace(file)
        state = dict(
            models=[m.state_dict() for m in self.models],
            slow=self.target.state_dict(),
            opts=[o.state_dict() for o in self.opts],
            seen=seen,
            schedule=budget.snapshot(),
            identity=IDENTITY,
        )
        torch.save(state, out / "pending.pt")
        (out / "pending.pt").replace(out / "latest.pt")
        if n % 20 == 0:
            (out / f"checkpoint-{n}.pt").hardlink_to(out / "latest.pt")
        print(file, sha(file), flush=True)

    def restore(self, path, budget):
        if not path.exists():
            return {}
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["identity"] != IDENTITY:
            raise ValueError("Unexpected base")
        for model, weights in zip(self.models, state["models"], strict=True):
            model.load_state_dict(weights)
        self.target.load_state_dict(state["slow"])
        for opt, value in zip(self.opts, state["opts"], strict=True):
            opt.load_state_dict(value)
        budget.restore(None, metadata=state["schedule"])
        return state["seen"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.device_count() != 4 or int(os.environ["WORLD_SIZE"]) != 4:
        raise RuntimeError("Require four learner GPUs")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        model = Learner(torch.device("cuda", rank))
        path = args.work
        path.mkdir(parents=True, exist_ok=True)
        budget = schedule()
        seen = model.restore(path / "latest.pt", budget)
        inbox = path / "accepted"
        for name, digest in seen.items():
            if sha(inbox / name) != digest:
                raise ValueError("Replay changed on resume")
        while True:
            new = (
                sorted(p.name for p in inbox.glob("*.npz") if p.name not in seen)[:10]
                if rank == 0
                else []
            )
            packet = [new]
            dist.broadcast_object_list(packet, src=0)
            if len(packet[0]) < 10:
                time.sleep(3)
                continue
            for name in packet[0]:
                file = inbox / name
                budget.add_episode(len(transitions(file)), ready=True)
                seen[name] = sha(file)
            data = np.concatenate([transitions(inbox / name) for name in list(seen)[-100:]])[-100000:]
            data = torch.from_numpy(data).to(model.device)
            while budget.runnable():
                budget.begin()
                metrics = model.step(data)
                budget.finish()
            if rank == 0:
                print("Q/V loss and actor loss", metrics, flush=True)
                model.save(path, budget, seen)
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
