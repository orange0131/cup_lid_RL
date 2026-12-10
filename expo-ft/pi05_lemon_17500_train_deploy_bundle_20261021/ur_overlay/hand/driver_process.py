"""现有 O30 ROS2 驱动节点的可选进程管理。"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from typing import Any, Callable, Optional


class HandDriverProcess:
    def __init__(self, config: Any, log: Callable[[str], None] | None = None):
        self.config = config
        self.log = log
        self.process: Optional[subprocess.Popen] = None

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> None:
        if self.is_running():
            return
        params = [
            "--ros-args",
            "-p", f"hand_type:={self.config.side}",
            "-p", f"hand_joint:={self.config.model}",
            "-p", f"is_touch:={'true' if self.config.is_touch else 'false'}",
            "-p", f"canfd_device:={self.config.canfd_device}",
            "-p", f"comm_type:={self.config.comm_type}",
            "-p", f"channel:={self.config.channel}",
            "-p", f"bitrate:={self.config.bitrate}",
            "-p", f"dbitrate:={self.config.dbitrate}",
            "-p", f"auto_setup:={'true' if self.config.auto_setup else 'false'}",
            "-p", "initialize_pose:=false",
        ]
        if self.config.frame_id is not None:
            params.extend(["-p", f"frame_id:={self.config.frame_id}"])
        self.process = subprocess.Popen(
            ["ros2", "run", "linker_hand_o30_ros2_sdk", "linker_hand_o30_ros2_sdk", *params],
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdout=subprocess.PIPE if self.log else None,
            stderr=subprocess.STDOUT if self.log else None,
            text=True,
        )
        if self.log:
            threading.Thread(target=self._read_output, args=(self.process,), daemon=True).start()

    def _read_output(self, process: subprocess.Popen) -> None:
        with process.stdout:
            for line in process.stdout:
                self.log(f"O30 Driver | {line.rstrip()}")

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        # ros2 run owns a child driver; stop the whole owned group, never an external driver.
        try:
            os.killpg(self.process.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=5)
        self.process = None
