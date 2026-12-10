"""Bounded stdio bridge to the phase classifier's separate Torch environment."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import subprocess
import time

import cv2
import numpy as np


CAMERAS = ('cam0', 'cam1', 'cam2')
LABELS = ('establish_left_support', 'align_scoop', 'scoop_lemon', 'move_to_cup', 'pour', 'task_complete')
SEMANTICS = 'five_readiness_boundaries_plus_task_complete_v3'
DEFAULT_PYTHON = Path(__file__).resolve().parents[1] / '.venv-phase/bin/python'


class PhaseAgentClient:
    def __init__(self, model_path, python_path=DEFAULT_PYTHON, device='cpu', timeout_s=2.0):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('Phase-agent timeout must be finite and positive')
        self.model_path = Path(model_path).expanduser().resolve()
        self.python_path = Path(python_path).expanduser().absolute()
        self.device = device
        self.timeout_s = timeout_s
        self.process = None
        self.metadata = None
        self._buffer = bytearray()
        self._request_id = 0

    def start(self):
        """Load, validate and warm up before the caller starts robot motion."""
        if self.process is not None:
            raise RuntimeError('Phase agent already started')
        if not self.model_path.is_file() or not self.python_path.is_file():
            raise FileNotFoundError(f'Phase agent requires {self.model_path} and {self.python_path}')
        worker = Path(__file__).resolve().parents[1] / 'tools/serve_lemon_phase_agent.py'
        self._buffer.clear()
        self.metadata = None
        self.process = subprocess.Popen(
            [str(self.python_path), '-u', str(worker), '--model', str(self.model_path), '--device', self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=0,
        )
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)
        try:
            reply = self._read_message(time.monotonic() + 30.0)
            digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
            if (reply.get('type') != 'ready' or reply.get('protocol') != 1
                    or reply.get('labels') != list(LABELS) or reply.get('label_semantics') != SEMANTICS
                    or reply.get('cameras') != list(CAMERAS) or reply.get('model_sha256') != digest):
                raise RuntimeError('Phase-agent model/protocol does not match six readiness stages')
            self.metadata = reply
            return self.metadata
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _wait(fd, event, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Phase-agent response timed out; stop deployment')
        with selectors.DefaultSelector() as selector:
            selector.register(fd, event)
            if not selector.select(remaining):
                raise TimeoutError('Phase-agent response timed out; stop deployment')

    def _read_message(self, deadline):
        fd = self.process.stdout.fileno()
        while b'\n' not in self._buffer:
            self._wait(fd, selectors.EVENT_READ, deadline)
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError('Phase-agent process exited; see its stderr above')
            self._buffer.extend(chunk)
            if len(self._buffer) > 65536:
                raise RuntimeError('Oversized phase-agent response')
        line, _, remainder = self._buffer.partition(b'\n')
        self._buffer = bytearray(remainder)
        try:
            reply = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            raise RuntimeError('Invalid JSON from phase agent') from exc
        if not isinstance(reply, dict):
            raise RuntimeError('Invalid phase-agent response type')
        if reply.get('type') == 'error':
            raise RuntimeError(f"Phase agent failed: {reply.get('error', 'unknown error')}")
        return reply

    def predict(self, images, state52):
        """Return (six probabilities, end-to-end milliseconds), using measured joint radians."""
        if self.process is None or self.metadata is None:
            raise RuntimeError('Phase agent must be started before prediction')
        started = time.monotonic()
        deadline = started + self.timeout_s
        try:
            state = np.asarray(state52, dtype=np.float32)
            if state.shape != (52,) or not np.isfinite(state).all():
                raise ValueError('Phase agent requires 52 finite state values')
            encoded = {}
            for cam in CAMERAS:
                rgb = np.asarray(images[cam])
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
                    raise ValueError(f'{cam}: expected nonempty uint8 RGB HxWx3 image')
                # Same full-field-of-view resize as lemon_phase_model.prepare_image.
                rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                encoded[cam] = base64.b64encode(rgb.tobytes()).decode('ascii')
            self._request_id += 1
            message = {'id': self._request_id, 'images': encoded,
                       'state': np.concatenate([state[:6], state[26:32]]).tolist()}
            payload = memoryview((json.dumps(message, allow_nan=False) + '\n').encode())
            fd = self.process.stdin.fileno()
            while payload:
                self._wait(fd, selectors.EVENT_WRITE, deadline)
                try:
                    payload = payload[os.write(fd, payload):]
                except BlockingIOError:
                    continue
            reply = self._read_message(deadline)
            if reply.get('type') != 'prediction' or reply.get('id') != self._request_id:
                raise RuntimeError('Phase-agent response does not match current observation')
            probs = np.asarray(reply.get('probabilities'), dtype=np.float64)
            if (probs.shape != (6,) or not np.isfinite(probs).all()
                    or np.any(probs < 0) or np.any(probs > 1) or not np.isclose(probs.sum(), 1, atol=1e-5)):
                raise RuntimeError('Invalid six-class probability vector from phase agent')
            if time.monotonic() > deadline:
                raise TimeoutError('Phase-agent prediction exceeded its deadline')
            return probs, (time.monotonic() - started) * 1000
        except BaseException:
            self.close()
            raise

    def close(self):
        """Never block shutdown on a stuck worker or unread pipe."""
        process, self.process = self.process, None
        self.metadata = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=0.5)
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()
