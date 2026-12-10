"""Separate bounded worker capacity for monitoring, tools and safety requests."""

from functools import partial

import anyio


class CapacityError(RuntimeError):
    pass


class Calls:
    def __init__(self, workers, capacity):
        self._workers = anyio.CapacityLimiter(workers)
        self._admission = anyio.CapacityLimiter(capacity)

    async def run(self, function, *args, **kwargs):
        try:
            self._admission.acquire_nowait()
        except anyio.WouldBlock:
            raise CapacityError(
                "request capacity exhausted; retry after active requests finish"
            ) from None
        try:
            return await anyio.to_thread.run_sync(
                partial(function, *args, **kwargs), limiter=self._workers
            )
        finally:
            self._admission.release()
