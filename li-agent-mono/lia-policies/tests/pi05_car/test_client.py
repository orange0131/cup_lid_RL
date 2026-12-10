import threading

import numpy as np
import pytest
from openpi_client import msgpack_numpy
from websockets.sync.server import serve

from lia_policies.pi05_car.client import Pi05WebsocketClient


@pytest.mark.parametrize("reply", ["actions", "error", "timeout"])
def test_real_wire_roundtrip_and_bounded_failure(reply):
    release = threading.Event()

    def handler(socket):
        socket.send(msgpack_numpy.packb({"action_dim": 54}))
        request = msgpack_numpy.unpackb(socket.recv())
        np.testing.assert_array_equal(
            request["observation/state"], np.arange(54, dtype=np.float32)
        )
        if reply == "actions":
            socket.send(
                msgpack_numpy.packb(
                    {"actions": np.arange(2700, dtype=np.float32).reshape(50, 54)}
                )
            )
        elif reply == "error":
            socket.send("model failed")
        else:
            release.wait(5)

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        client = Pi05WebsocketClient(
            f"ws://127.0.0.1:{server.socket.getsockname()[1]}", timeout_s=0.2
        )
        try:
            assert client.get_server_metadata() == {"action_dim": 54}
            request = {"observation/state": np.arange(54, dtype=np.float32)}
            if reply == "actions":
                np.testing.assert_array_equal(
                    client.infer(request)["actions"], np.arange(2700).reshape(50, 54)
                )
            else:
                with pytest.raises(RuntimeError if reply == "error" else TimeoutError):
                    client.infer(request)
        finally:
            release.set()
            client.close()
            server.shutdown()
            thread.join(5)
