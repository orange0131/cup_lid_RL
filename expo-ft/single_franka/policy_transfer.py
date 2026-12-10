"""Bounded, checked policy transfer. Frozen checkpoint weights are never sent."""

import hashlib
import logging
from collections.abc import Mapping
import math
import time

import numpy as np

CHUNK_BYTES = 8 * 1024 * 1024
MAX_POLICY_BYTES = 8 * 1024**3


def flatten(tree, prefix=()):
    for key, value in sorted(tree.items()):
        if isinstance(value, Mapping):
            yield from flatten(value, (*prefix, str(key)))
        else:
            yield "/".join((*prefix, str(key))), value


def unflatten(flat):
    result = {}
    for path, value in flat.items():
        current = result
        for key in path.split("/")[:-1]:
            current = current.setdefault(key, {})
        current[path.split("/")[-1]] = value
    return result


def inference_parameters(agent):
    return dict(
        vla=agent.actor_train_state.params.filter(
            agent.actor.train_config.trainable_filter
        ).to_pure_dict(),
        encoder=dict(agent.batch_encoder.params),
        editor=dict(agent.edit_actor.params),
        critic=dict(agent.target_critic.params),
    )


def send_policy(rpc, agent, *, version, contract, settings, run_id, fingerprints=None):
    started = time.monotonic()
    leaves = dict(flatten(inference_parameters(agent)))
    entries = [
        dict(
            path=path,
            shape=list(value.shape),
            dtype=str(value.dtype),
            bytes=math.prod(value.shape) * np.dtype(value.dtype).itemsize,
        )
        for path, value in leaves.items()
    ]
    manifest = dict(
        protocol=1,
        run_id=run_id,
        version=int(version),
        contract=contract,
        settings=settings,
        leaves=entries,
    )
    logging.info(
        "POLICY_TRANSFER_BEGIN: version=%d leaves=%d bytes=%d",
        version,
        len(entries),
        sum(e["bytes"] for e in entries),
    )
    rpc("policy_begin", dict(manifest=manifest))
    import jax

    total = reused = 0
    progress_bucket = 0
    previous = fingerprints or {}
    current = {}
    for entry in entries:
        value = np.asarray(jax.device_get(leaves[entry["path"]]))
        raw = value.tobytes(order="C")
        digest = hashlib.sha256(raw).hexdigest()
        current[entry["path"]] = digest
        if previous.get(entry["path"]) == digest:
            rpc("policy_reuse", dict(path=entry["path"], sha256=digest))
            reused += len(raw)
            del raw, value
            continue
        for offset in range(0, len(raw), CHUNK_BYTES):
            rpc(
                "policy_chunk",
                dict(
                    path=entry["path"],
                    offset=offset,
                    data=raw[offset : offset + CHUNK_BYTES],
                    sha256=digest,
                ),
            )
            transferred = total + min(offset + CHUNK_BYTES, len(raw))
            if transferred // (128 * 1024**2) > progress_bucket:
                progress_bucket = transferred // (128 * 1024**2)
                logging.info(
                    "POLICY_TRANSFER_PROGRESS: version=%d sent=%.1fMiB reused=%.1fMiB",
                    version,
                    transferred / 1024**2,
                    reused / 1024**2,
                )
        total += len(raw)
        del raw, value
    result = rpc("policy_commit", dict(run_id=run_id, version=int(version)))
    if (
        result.get("version") != version
        or result.get("run_id") != run_id
        or not result.get("ready")
    ):
        raise RuntimeError("local actor did not acknowledge the complete policy")
    if fingerprints is not None:
        fingerprints.clear()
        fingerprints.update(current)
    return dict(
        bytes=total,
        reused_bytes=reused,
        seconds=time.monotonic() - started,
        version=version,
        **result.get("timing", {}),
    )


class PolicyReceiver:
    def __init__(self, contract, install):
        self.contract, self.install = contract, install
        self.version, self.run_id = -1, None
        self.manifest = None
        self.values = {}
        self.committed_values, self.committed_hashes, self.hashes = {}, {}, {}
        self.raw, self.path, self.digest = bytearray(), None, None

    def begin(self, manifest):
        if self.manifest is not None:
            raise ValueError("policy transfer already in flight")
        if (
            manifest.get("protocol") != 1
            or manifest.get("contract") != self.contract
            or not isinstance(manifest.get("run_id"), str)
            or type(manifest.get("version")) is not int
            or manifest["version"] <= self.version
            or (self.run_id is not None and manifest["run_id"] != self.run_id)
        ):
            raise ValueError("policy identity, contract, or version mismatch")
        entries = manifest["leaves"]
        if not 1 <= len(entries) <= 4096:
            raise ValueError("invalid policy leaf count")
        total, seen = 0, set()
        for entry in entries:
            path, shape, dtype = entry["path"], entry["shape"], np.dtype(entry["dtype"])
            if (
                not isinstance(path, str)
                or path in seen
                or any(not k or k in (".", "..") for k in path.split("/"))
                or not all(type(n) is int and 0 < n <= 10**7 for n in shape)
                or dtype.hasobject
                or dtype.kind not in ("f", "V")
                or (dtype.kind == "V" and entry["dtype"] != "bfloat16")
                or entry["bytes"] != math.prod(shape) * dtype.itemsize
            ):
                raise ValueError("invalid policy leaf schema")
            seen.add(path)
            total += entry["bytes"]
        if total > MAX_POLICY_BYTES:
            raise ValueError("policy exceeds transfer budget")
        self.manifest = manifest
        self.entries = {entry["path"]: entry for entry in entries}
        self.values, self.raw, self.path, self.digest = {}, bytearray(), None, None
        self.hashes = {}
        return dict(accepted=True)

    def reuse(self, path, sha256):
        if (
            self.manifest is None
            or path not in self.entries
            or path in self.values
            or self.path is not None
            or self.committed_hashes.get(path) != sha256
        ):
            raise ValueError("unverified policy reuse")
        value = self.committed_values[path]
        entry = self.entries[path]
        if list(value.shape) != entry["shape"] or str(value.dtype) != entry["dtype"]:
            raise ValueError("reused parameter schema changed")
        self.values[path], self.hashes[path] = value, sha256
        return dict(accepted=True)

    def chunk(self, *, path, offset, data, sha256):
        if self.manifest is None or path not in self.entries or path in self.values:
            raise ValueError("unexpected policy leaf")
        if self.path is None:
            self.path, self.digest = path, sha256
        entry = self.entries[path]
        if (
            path != self.path
            or sha256 != self.digest
            or type(offset) is not int
            or offset != len(self.raw)
            or not isinstance(data, bytes)
            or not 0 < len(data) <= CHUNK_BYTES
            or offset + len(data) > entry["bytes"]
        ):
            raise ValueError("out-of-order or oversized policy chunk")
        self.raw.extend(data)
        if len(self.raw) == entry["bytes"]:
            if hashlib.sha256(self.raw).hexdigest() != self.digest:
                raise ValueError("policy checksum mismatch")
            value = (
                np.frombuffer(self.raw, np.dtype(entry["dtype"]))
                .reshape(entry["shape"])
                .copy()
            )
            if not np.isfinite(value).all():
                raise ValueError("non-finite policy parameters")
            self.values[path] = value
            self.hashes[path] = self.digest
            self.raw, self.path, self.digest = bytearray(), None, None
        return dict(accepted=True)

    def commit(self, run_id, version):
        if (
            self.manifest is None
            or run_id != self.manifest["run_id"]
            or version != self.manifest["version"]
            or self.path is not None
            or self.values.keys() != self.entries.keys()
        ):
            raise ValueError("incomplete policy cannot be installed")
        timing = self.install(unflatten(self.values), self.manifest)
        self.version, self.run_id = version, run_id
        self.committed_values, self.committed_hashes = self.values, self.hashes
        self.manifest, self.values = None, {}
        return dict(ready=True, version=version, run_id=run_id, timing=timing)
