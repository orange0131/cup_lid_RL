"""Short-lived management requests, independent of embodiment control sessions."""

import time

from ..rpc.codec import VERSION, pack, unpack
from ..rpc.errors import raise_error
from ..rpc.transport import dial


class DaemonClient:
    def __init__(self, endpoint, **options):
        self.endpoint, self.options = endpoint, options

    def request(self, operation, **args):
        with dial(self.endpoint, **self.options) as connection:
            connection.send(pack({"version": VERSION, "op": operation, "args": args}))
            response = unpack(
                connection.recv(timeout=self.options.get("timeout_s", 60.0))
            )
        if "error" in response:
            raise_error(response["error"])
        return response["result"]

    def logs(self, robot_id=None, *, tail=100, follow=False):
        cursor = None
        while True:
            result = self.request("logs", robot_id=robot_id, tail=tail, cursor=cursor)
            yield from result["lines"]
            if not follow:
                return
            cursor = result["cursor"]
            time.sleep(0.2)


def status(endpoint, **options):
    return {
        item["robot_id"]: item
        for item in DaemonClient(endpoint, **options).request("robot.list")
    }
