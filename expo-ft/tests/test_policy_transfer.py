import hashlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

from single_franka.policy_transfer import CHUNK_BYTES, PolicyReceiver, send_policy


def fixture_receiver():
    installed = []
    contract = {"checkpoint": "same"}
    receiver = PolicyReceiver(
        contract,
        lambda params, manifest: installed.append((params, manifest))
        or {"warmup": 0.1},
    )
    value = np.arange(12, dtype=np.float32).reshape(3, 4)
    manifest = dict(
        protocol=1,
        run_id="run",
        version=0,
        contract=contract,
        settings={},
        leaves=[
            dict(path="vla/test", shape=[3, 4], dtype="float32", bytes=value.nbytes)
        ],
    )
    return receiver, installed, value, manifest


def test_incomplete_or_corrupt_policy_never_installs():
    receiver, installed, value, manifest = fixture_receiver()
    receiver.begin(manifest)
    with pytest.raises(ValueError, match="incomplete"):
        receiver.commit("run", 0)
    raw = value.tobytes()
    with pytest.raises(ValueError, match="out-of-order"):
        receiver.chunk(path="vla/test", offset=1, data=raw, sha256="bad")
    with pytest.raises(ValueError, match="checksum"):
        receiver.chunk(path="vla/test", offset=0, data=raw, sha256="bad")
    assert not installed and receiver.version == -1


def test_complete_policy_commits_once_then_rejects_rollback_and_other_run():
    receiver, installed, value, manifest = fixture_receiver()
    receiver.begin(manifest)
    raw = value.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    receiver.chunk(path="vla/test", offset=0, data=raw[:20], sha256=digest)
    receiver.chunk(path="vla/test", offset=20, data=raw[20:], sha256=digest)
    assert receiver.commit("run", 0)["ready"]
    np.testing.assert_array_equal(installed[0][0]["vla"]["test"], value)
    with pytest.raises(ValueError, match="version"):
        receiver.begin(manifest)
    with pytest.raises(ValueError, match="version"):
        receiver.begin({**manifest, "run_id": "other", "version": 1})


@pytest.mark.parametrize(
    "change",
    [
        dict(contract={}),
        dict(version=-1),
        dict(leaves=[dict(path="../escape", shape=[1], dtype="float32", bytes=4)]),
        dict(leaves=[dict(path="vla/a", shape=[1], dtype="object", bytes=8)]),
    ],
)
def test_bad_manifest_rejected(change):
    receiver, _, _, manifest = fixture_receiver()
    with pytest.raises(ValueError):
        receiver.begin({**manifest, **change})


def test_omits_frozen_vla_optimizers_and_non_inference_targets():
    class Params:
        def filter(self, filter):
            return NS(to_pure_dict=lambda: {"trainable": np.ones(2, np.float32)})

    agent = NS(
        actor_train_state=NS(params=Params(), opt_state="do not transfer"),
        actor=NS(train_config=NS(trainable_filter="filter")),
        batch_encoder=NS(params={"a": np.ones(2, np.float32)}),
        edit_actor=NS(params={"a": np.ones(2, np.float32)}),
        target_critic=NS(params={"a": np.ones(2, np.float32)}),
    )
    messages = []

    def rpc(operation, fields):
        messages.append((operation, fields))
        return dict(ready=True, version=2, run_id="run")

    send_policy(rpc, agent, version=2, contract={}, settings={}, run_id="run")
    paths = [entry["path"] for entry in messages[0][1]["manifest"]["leaves"]]
    assert set(paths) == {"vla/trainable", "encoder/a", "editor/a", "critic/a"}
    assert all(
        len(fields["data"]) <= CHUNK_BYTES
        for op, fields in messages
        if op == "policy_chunk"
    )


def test_reuse_requires_a_previously_verified_equal_leaf():
    receiver, installed, value, manifest = fixture_receiver()
    digest = hashlib.sha256(value.tobytes()).hexdigest()
    receiver.begin(manifest)
    with pytest.raises(ValueError, match="unverified"):
        receiver.reuse("vla/test", digest)
    receiver.chunk(path="vla/test", offset=0, data=value.tobytes(), sha256=digest)
    receiver.commit("run", 0)
    receiver.begin({**manifest, "version": 1})
    with pytest.raises(ValueError, match="unverified"):
        receiver.reuse("vla/test", "different")
    receiver.reuse("vla/test", digest)
    receiver.commit("run", 1)
    assert installed[1][0]["vla"]["test"] is installed[0][0]["vla"]["test"]
