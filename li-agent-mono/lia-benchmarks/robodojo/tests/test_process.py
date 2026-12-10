import json
import os
import socket
import struct
import sys
from pathlib import Path
import threading
import time
import venv

import numpy as np
import pytest

from lia_robodojo.client import WorkerClient
from lia_robodojo.configuration import RunConfig
from lia_robodojo.protocol import ProtocolError, RemoteError, decode, encode, receive


def client(tmp_path, **kwargs):
    config = RunConfig(
        synthetic=True,
        worker_python=sys.executable,
        run_id="cpu",
        timeout_s=5,
        **kwargs,
    )
    return WorkerClient(config, tmp_path / "native", tmp_path / "worker.log")


def test_worker_uses_virtualenv_python_instead_of_following_its_symlink(tmp_path):
    environment = tmp_path / "runtime"
    venv.EnvBuilder(system_site_packages=True, with_pip=False).create(environment)
    config = RunConfig(
        synthetic=True, worker_python=str(environment / "bin/python"), timeout_s=5
    )
    peer = WorkerClient(config, tmp_path / "native", tmp_path / "worker.log")
    assert peer.config.worker_python == str(environment / "bin/python")
    try:
        assert peer.call("describe")["synthetic"] is True
    finally:
        peer.close()
    assert peer.process.returncode == 0


def test_crashed_worker_does_not_leave_its_monitor_child_running(tmp_path):
    peer = client(tmp_path)
    child_file = tmp_path / "child-pid"
    code = (
        "import subprocess,os,time,pathlib; p=subprocess.Popen(['sleep','120']); "
        + f"pathlib.Path({str(child_file)!r}).write_text(str(p.pid)); time.sleep(.05); os._exit(7)"
    )
    peer.command = [sys.executable, "-c", code]
    with pytest.raises(RuntimeError, match="worker describe failed"):
        peer.call("describe")
    pid = int(child_file.read_text())
    for _ in range(50):
        status = Path(f"/proc/{pid}/stat")
        if not status.exists() or status.read_text().split()[2] == "Z":
            break
        time.sleep(0.01)
    else:
        pytest.fail("native monitor descendant survived worker crash cleanup")


def test_real_child_process_large_images_episode_order_and_cleanup(tmp_path):
    peer = client(tmp_path)
    try:
        desc = peer.call("describe")
        assert desc["synthetic"] is True
        with pytest.raises(RemoteError, match="ordering"):
            peer.call("step", episode="first", step=0, action=np.zeros(14))
        obs = peer.call("reset", episode="first", layout_id=12, inspect_seed=9876)[
            "observation"
        ]
        assert set(obs["images"]) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
        assert sum(x.nbytes for x in obs["images"].values()) == 3 * 480 * 640 * 3
        with pytest.raises(RemoteError, match="ordering"):
            peer.call("reset", episode="second", layout_id=1)
        target = np.array(
            [
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.25,
                -0.1,
                -0.2,
                -0.3,
                -0.4,
                -0.5,
                -0.6,
                0.75,
            ]
        )
        result = peer.call("step", episode="first", step=0, action=target)
        assert (
            result["observation"]["state"]["left_arm_joint_state"].tolist()
            == target[:6].tolist()
        )
        assert (
            result["observation"]["state"]["right_arm_joint_state"].tolist()
            == target[7:13].tolist()
        )
        assert result["observation"]["state"]["left_ee_joint_state"].item() == 0.25
        assert result["observation"]["state"]["right_ee_joint_state"].item() == 0.75
        assert result["observation"]["state_time"] == 0.04
        assert all(t == 0.04 for t in result["observation"]["image_times"].values())
        assert all(
            np.all(image == 1) for image in result["observation"]["images"].values()
        )
        assert "success" not in result["observation"]["extra"]
        assert "score" not in result["observation"]["extra"]
        with pytest.raises(RemoteError, match="ordering"):
            peer.call("step", episode="first", step=0, action=target)
        for index in (1, 2):
            result = peer.call("step", episode="first", step=index, action=target)
        assert result["outcome"]["truncated"] is True
        assert result["outcome"]["score"] == 0.375
        with pytest.raises(RemoteError, match="ordering"):
            peer.call("step", episode="first", step=3, action=target)
        peer.call("reset", episode="second", layout_id=13, inspect_seed=5432)
        peer.call("abort", episode="second", reason="external_cutoff")
    finally:
        peer.close()
        peer.close()
    assert peer.process.returncode == 0
    assert peer.socket is None and peer._log is None
    with pytest.raises(ProcessLookupError):
        os.kill(peer.process.pid, 0)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(13),
        np.zeros((2, 7)),
        np.full(14, np.nan),
        np.full(14, np.inf),
        np.full(14, 3.0),
        np.array([0.0] * 6 + [-0.01] + [0.0] * 6 + [1.01]),
    ],
)
def test_worker_rejects_bad_action_without_committing_a_step(tmp_path, bad):
    peer = client(tmp_path)
    try:
        peer.call("reset", episode="one", layout_id=0)
        with pytest.raises(RemoteError, match="invalid_action") as error:
            peer.call("step", episode="one", step=0, action=bad)
        assert error.value.fatal is False
        valid = peer.call("step", episode="one", step=0, action=np.zeros(14))
        assert valid["outcome"]["policy_actions"] == 1
    finally:
        peer.close()


@pytest.mark.parametrize(
    "behavior,match",
    [
        ("import time; time.sleep(30)", "deadline|timed out"),
        ("import os; os._exit(7)", "disconnected|reset by peer"),
        (
            "import os,socket; s=socket.socket(fileno=int(os.environ['LIA_ROBODOJO_FD'])); s.sendall(b'badframe')",
            "frame",
        ),
    ],
)
def test_timeout_disconnect_corrupt_response_poison_client_and_reap_child(
    tmp_path, behavior, match
):
    config = RunConfig(synthetic=True, worker_python=sys.executable, timeout_s=0.2)
    peer = WorkerClient(
        config,
        tmp_path / "native",
        tmp_path / "log",
        command=[sys.executable, "-c", behavior],
    )
    with pytest.raises(RuntimeError, match=match):
        peer.call("describe")
    assert peer.process.poll() is not None and peer.socket is None
    with pytest.raises(RuntimeError, match="closed"):
        peer.call("describe")
    peer.close()


def test_unsupported_ee_and_wrong_episode_do_not_reach_native_backend(tmp_path):
    peer = client(tmp_path)
    try:
        peer.call("reset", episode="one", layout_id=0)
        with pytest.raises(RemoteError, match="ordering"):
            peer.call("step", episode="other", step=0, action=np.zeros(14))
        with pytest.raises(RemoteError, match="quaternion-aware"):
            peer.call("step", episode="one", step=0, action=np.zeros(16), mode="ee")
        peer.call("abort", episode="one")
    finally:
        peer.close()


def test_wire_round_trip_preserves_noncontiguous_big_arrays_and_empty_buffers():
    image = np.arange(3 * 900 * 1400, dtype=np.uint8).reshape(900, 1400, 3)[:, ::-1]
    frame = encode(
        {
            "images": {"a": image, "b": image.copy()},
            "empty": np.empty((0, 3), dtype=np.float64),
        }
    )
    result = decode(frame[8:])
    np.testing.assert_array_equal(result["images"]["a"], image)
    np.testing.assert_array_equal(result["images"]["b"], image)
    assert result["empty"].shape == (0, 3)


def test_wire_rejects_forged_array_descriptors_and_object_arrays():
    descriptor = {
        "$array": {"dtype": "float64", "shape": [99999], "offset": 0, "nbytes": 8}
    }
    header = json.dumps({"bad": descriptor}).encode()
    with pytest.raises(ProtocolError, match="incorrect size"):
        decode(struct.pack("!I", len(header)) + header + bytes(8))
    with pytest.raises(ProtocolError, match="dtype"):
        encode({"bad": np.array([object()], dtype=object)})


def test_deadline_is_not_extended_by_a_peer_sending_one_byte_at_a_time():
    a, b = socket.socketpair()

    def drip():
        try:
            for char in encode({"ok": True}):
                b.send(bytes([char]))
                time.sleep(0.02)
        except OSError:
            pass

    thread = threading.Thread(target=drip)
    thread.start()
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            receive(a, 0.08)
        assert time.monotonic() - start < 0.3
    finally:
        a.close()
        b.close()
        thread.join(timeout=1)
