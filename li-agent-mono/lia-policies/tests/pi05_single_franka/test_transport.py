import threading

import numpy as np
import pytest

from lia_policies.pi05_single_franka.transport import SingleFrankaClient, packb, unpackb


def test_openpi_wire_uses_binary_keys_and_roundtrips_arrays():
    import msgpack

    value = np.arange(14, dtype=np.float32).reshape(2, 7)
    wire = packb({"state": value})
    assert b"__ndarray__" in msgpack.unpackb(wire)["state"]
    np.testing.assert_array_equal(unpackb(wire)["state"], value)


def test_local_server_metadata_inference_and_socket_cleanup():
    from websockets.sync.server import serve

    seen = []

    def handler(socket):
        from websockets.exceptions import ConnectionClosed

        socket.send(packb({"contract": {"physical_action_dim": 7}}))
        request = unpackb(socket.recv())
        seen.append(request)
        socket.send(packb({"actions": np.tile(request["observation/state"], (50, 1))}))
        try:
            socket.recv()
        except ConnectionClosed:
            pass

    with serve(handler, "127.0.0.1", 0, compression=None) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = SingleFrankaClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
        try:
            assert client.get_server_metadata()["contract"]["physical_action_dim"] == 7
            result = client.infer({"observation/state": np.arange(7, dtype=np.float32)})
            assert result["actions"].shape == (50, 7)
        finally:
            client.close()
            server.shutdown()
            thread.join(2.0)
        assert len(seen) == 1
