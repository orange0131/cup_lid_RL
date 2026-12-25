"""One read-only Dynamixel worker per leader, with a single latest sample per side."""

import ctypes
import fcntl
import multiprocessing as mp
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

SIDES = ("left", "right")
READY_FRAMES = 3


class State(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_double * 7),
        ("stamp", ctypes.c_double),
        ("max_gap", ctypes.c_double),
        ("frames", ctypes.c_ulonglong),
        ("misses", ctypes.c_ulonglong),
        ("consecutive", ctypes.c_ulonglong),
        ("armed", ctypes.c_bool),
        ("error", ctypes.c_char * 384),
    ]


def record(state, q, stamp, cfg):
    """Called under the side lock. Only complete bus transactions advance stamp."""
    if state.stamp:
        gap = stamp - state.stamp
        state.max_gap = max(state.max_gap, gap)
        if gap > cfg.stale_timeout:
            if state.armed:
                raise RuntimeError(f"Dynamixel bus read stale for {gap:.3f}s")
            # Before RTC the relative mapper has no anchor yet.
            state.consecutive = 0
        else:
            previous = np.asarray(state.q)
            delta = (q - previous + np.pi) % (2 * np.pi) - np.pi
            if np.max(np.abs(delta)) > cfg.max_joint_jump:
                raise RuntimeError(
                    f"GELLO joint {np.argmax(np.abs(delta)) + 1} jump exceeds {cfg.max_joint_jump} rad"
                )
            q = previous + delta
    state.q[:] = q
    state.stamp = stamp
    state.frames += 1
    state.consecutive += 1


def acquire(side, cfg, shared, stop, parent):
    # The ROS worker populates sys.path in dual.inputs.dependencies before spawn.
    from gello.dynamixel.driver import (
        ADDR_PRESENT_POSITION,
        ADDR_TORQUE_ENABLE,
        LEN_PRESENT_POSITION,
        GroupSyncRead,
        PacketHandler,
        PortHandler,
    )

    params = getattr(cfg, side)
    signs = np.multiply(cfg.standard_signs, params.direction_correction)
    state = shared.get_obj()
    port = PortHandler(params.port)
    try:
        # Never take a device away from a different owner or change its torque.
        check = subprocess.run(["fuser", params.port], capture_output=True, timeout=5)
        if check.returncode != 1 or check.stdout.strip():
            raise RuntimeError(f"Cannot confirm free GELLO port {params.port}")
        if not port.setBaudRate(cfg.baudrate):
            raise RuntimeError(f"Cannot open {params.port}")
        fcntl.flock(port.ser.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        packet = PacketHandler(2.0)
        sync = GroupSyncRead(port, packet, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
        for joint in cfg.joint_ids:
            torque, status, error = packet.read1ByteTxRx(
                port, joint, ADDR_TORQUE_ENABLE
            )
            if torque or status or error:
                raise RuntimeError(
                    f"Cannot confirm torque off on GELLO joint {joint}: {torque, status, error}"
                )
            if not sync.addParam(joint):
                raise RuntimeError(f"Cannot register GELLO joint {joint}")
        address = (ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION)
        while not stop.value and os.getppid() == parent:
            time.sleep(0.001)
            status = sync.txRxPacket()
            stamp = time.monotonic()
            if status or not all(sync.isAvailable(i, *address) for i in cfg.joint_ids):
                with shared.get_lock():
                    state.misses += 1
                    state.consecutive = 0
                    if state.armed and stamp - state.stamp > cfg.stale_timeout:
                        raise RuntimeError(f"Dynamixel bus stale, last status {status}")
                continue
            ticks = np.array(
                [sync.getData(i, *address) for i in cfg.joint_ids], dtype=np.uint32
            )
            q = ticks.view(np.int32) * (np.pi / 2048) * signs
            with shared.get_lock():
                record(state, q, stamp, cfg)
    except Exception as exc:
        with shared.get_lock():
            state.error = f"{type(exc).__name__}: {exc}".encode()[:383]
    finally:
        if port.is_open:
            port.closePort()


class Leaders:
    def __init__(self, cfg, *, sides=SIDES):
        self.cfg = cfg
        ctx = mp.get_context("spawn")
        self.stop = ctx.RawValue("b", False)
        self.workers = {}
        self.states = {}
        try:
            for side in sides:
                shared = self.states[side] = ctx.Value(State)
                worker = ctx.Process(
                    target=acquire,
                    name=f"GELLO-{side}",
                    daemon=True,
                    args=(side, cfg, shared, self.stop, os.getpid()),
                )
                worker.start()
                self.workers[side] = worker
            self.wait_ready()
        except BaseException:
            self.close()
            raise

    def snapshot(self, side, arm=False):
        shared = self.states[side]
        lock = shared.get_lock()
        if not lock.acquire(timeout=0.005):
            raise RuntimeError(f"{side}: GELLO snapshot lock timeout")
        try:
            state = shared.get_obj()
            if state.error:
                raise RuntimeError(f"{side}: {state.error.decode(errors='replace')}")
            if not self.workers[side].is_alive():
                raise RuntimeError(f"{side}: GELLO reader exited")
            if (
                arm
                and state.consecutive >= READY_FRAMES
                and time.monotonic() - state.stamp <= self.cfg.stale_timeout
            ):
                state.armed = True
            return State.from_buffer_copy(state)
        finally:
            lock.release()

    def wait_ready(self):
        deadline = time.monotonic() + self.cfg.ready_timeout
        while True:
            states = {side: self.snapshot(side) for side in self.states}
            now = time.monotonic()
            waiting = [
                s
                for s, v in states.items()
                if v.consecutive < READY_FRAMES
                or now - v.stamp > self.cfg.stale_timeout
            ]
            if not waiting:
                return
            if now >= deadline:
                raise RuntimeError(
                    f"GELLO startup missing {READY_FRAMES} consecutive fresh frames: {waiting}"
                )
            time.sleep(0.01)

    def sample(self, *, arm=False):
        states = {s: self.snapshot(s, arm) for s in self.states}
        now = time.monotonic()
        for side, state in states.items():
            age = now - state.stamp
            if not 0 <= age <= self.cfg.stale_timeout:
                raise RuntimeError(f"{side}: GELLO bus sample stale for {age:.3f}s")
            if arm and not state.armed:
                raise RuntimeError(f"{side}: GELLO has not stabilized before RTC")
        return SimpleNamespace(
            positions={s: np.array(v.q) for s, v in states.items()},
            activations=dict.fromkeys(states, True),
        )

    def report(self):
        for side in self.states:
            state = self.snapshot(side)
            print(
                f"[GELLO] {side} frames={state.frames} misses={state.misses} "
                f"max_gap_ms={state.max_gap * 1000:.2f} age_ms={(time.monotonic() - state.stamp) * 1000:.2f} "
                f"q_rad={np.round(state.q, 4).tolist()}",
                file=sys.stderr,
                flush=True,
            )

    def close(self):
        self.stop.value = True
        for worker in self.workers.values():
            worker.join(timeout=0.5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=0.5)
