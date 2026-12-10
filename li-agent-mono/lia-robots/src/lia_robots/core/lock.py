"""Host-local device locks, like serial-port lock files: one holder at a time drives each physical device."""

from __future__ import annotations

import fcntl
import hashlib
from .paths import lia_home


class DeviceLockedError(RuntimeError):
    pass


class DeviceLock:
    """Exclusive flocks on per-device lock files; the kernel releases them when the holding process exits."""

    def __init__(self):
        self._files = []

    def acquire(self, identities) -> None:
        home = lia_home()
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = home / "locks"
        root.mkdir(mode=0o700, exist_ok=True)
        try:
            for identity in sorted(set(identities)):
                handle = (
                    root / (hashlib.sha256(identity.encode()).hexdigest() + ".lock")
                ).open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    raise DeviceLockedError(
                        f"device {identity!r} is already locked"
                    ) from None
                self._files.append(handle)
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        for handle in self._files:
            handle.close()
        self._files.clear()
