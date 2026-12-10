"""Offline RGB replay over a real WebSocket to an independent embodiment process."""

import argparse
from dataclasses import replace
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from inspect_robots.scene import Scene
from inspect_robots.spaces import Box, CameraSpec, ObservationSpace
from inspect_robots.types import Action, Observation, StepResult

from lia_robots.daemon import EmbodimentServer
from lia_robots.robots.mock import MockEmbodiment
from lia_robots.robots.remote import connect
from lia_robots.rpc.image_codec import CODEC, H264


def digest(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def memory():
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, value = line.split(":", 1)
            values[key] = int(value.split()[0])
    return values["VmRSS"], values["VmHWM"]


def percentiles(values):
    return (
        dict(
            zip(
                ("p50", "p95", "p99", "max"),
                np.percentile(values, [50, 95, 99, 100]).tolist(),
            )
        )
        if values
        else None
    )


class ReplayBody(MockEmbodiment):
    def __init__(self, paths, hz):
        super().__init__()
        self.frames = [np.load(path) for path in paths]
        self.hz = hz
        self.index = 0
        self.action = np.zeros(54)
        self.info = replace(
            self.info,
            action_space=Box((54,), -np.ones(54), np.ones(54)),
            observation_space=ObservationSpace(
                cameras=tuple(
                    CameraSpec(f"cam{i}", *frames.shape[1:3])
                    for i, frames in enumerate(self.frames)
                )
            ),
        )

    def reset(self, scene, *, seed=None):
        self.index = 0
        self.action = np.zeros(54)
        return self.get_observation()

    def step(self, action):
        self.index += 1
        self.action = action.data.copy()
        return StepResult(self.get_observation(), info={"action_index": self.index})

    def get_observation(self):
        return Observation(
            images={
                f"cam{i}": frames[self.index] for i, frames in enumerate(self.frames)
            },
            state={"joint_pos": self.action.copy()},
            state_time=100 + self.index / self.hz,
            image_times={
                f"cam{i}": 100 + self.index / self.hz + i / 10000
                for i in range(len(self.frames))
            },
            extra={"clock_id": self.clock.id, "source_index": self.index},
        )

    def stop(self):
        pass


def _server(pipe, paths, mode, hz, encoder):
    import lia_robots.daemon.server as server_module

    metrics = {"encode_ms": [], "rpc_bytes": 0, "websocket_bytes": 0, "frame_kinds": {}}
    original_encoder = server_module.ImageEncoder

    class Encoder(original_encoder):
        def encode(self, value):
            start = time.perf_counter_ns()
            result = super().encode(value)
            if isinstance(value, (Observation, StepResult)):
                metrics["encode_ms"].append((time.perf_counter_ns() - start) / 1e6)
                obs = result.observation if isinstance(result, StepResult) else result
                for frame in obs.images.values():
                    metrics["frame_kinds"][frame.kind] = (
                        metrics["frame_kinds"].get(frame.kind, 0) + 1
                    )
            return result

    class Connection:
        def __init__(self, connection):
            self._connection = connection
            send_frame = connection.protocol.send_frame

            def counted(frame):
                send_frame(frame)
                size = len(frame.data)
                metrics["websocket_bytes"] += (
                    size + 2 + (0 if size < 126 else 2 if size < 65536 else 8)
                )

            connection.protocol.send_frame = counted

        def send(self, data):
            self._connection.send(data)
            metrics["rpc_bytes"] += len(data)

        def __iter__(self):
            return iter(self._connection)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    class Server(EmbodimentServer):
        def _handle(self, connection):
            return super()._handle(Connection(connection))

    server_module.ImageEncoder = Encoder
    body = ReplayBody(paths, hz)
    baseline_rss = memory()[0]
    cpu = time.process_time()
    with Server(
        body,
        robot_id="replay",
        endpoint="ws://127.0.0.1:0",
        image_transport=mode,
        image_encoder=encoder,
    ) as server:
        pipe.send(server.endpoint)
        pipe.recv()
    metrics.update(
        cpu_s=time.process_time() - cpu,
        max_rss_kib=memory()[1],
        loaded_source_rss_kib=baseline_rss,
    )
    pipe.send(metrics)
    pipe.close()


def run_case(
    paths, mode, interval, level, hz, quality=23, encoder="x264", samples=None
):
    import lia_robots.robots.remote.client as client_module

    decoded = []
    original_decoder = client_module.ImageDecoder

    class Decoder(original_decoder):
        def decode(self, value):
            start = time.perf_counter_ns()
            result = super().decode(value)
            if isinstance(value, (Observation, StepResult)):
                decoded.append((time.perf_counter_ns() - start) / 1e6)
            return result

    client_module.ImageDecoder = Decoder
    expected = [np.load(path, mmap_mode="r") for path in paths]
    parent, child = multiprocessing.get_context("spawn").Pipe()
    process = multiprocessing.get_context("spawn").Process(
        target=_server, args=(child, paths, mode, hz, encoder)
    )
    process.start()
    latencies, cpu = [], 0.0
    received = 0
    quality_stats = dict(
        squared=0.0, absolute=0.0, pixels=0, max_error=0, frame_psnr=[]
    )

    def check_images(observation, index):
        for camera, frames in enumerate(expected):
            actual, source = observation.images[f"cam{camera}"], frames[index]
            assert actual.shape == source.shape and actual.dtype == np.uint8
            if mode != H264:
                np.testing.assert_array_equal(actual, source)
            error = actual.astype(np.float32) - source
            squared = float(np.sum(error * error, dtype=np.float64))
            quality_stats["squared"] += squared
            quality_stats["absolute"] += float(np.sum(np.abs(error), dtype=np.float64))
            quality_stats["pixels"] += source.size
            quality_stats["max_error"] = max(
                quality_stats["max_error"], int(np.max(np.abs(error)))
            )
            if squared:
                quality_stats["frame_psnr"].append(
                    float(10 * np.log10(255**2 * source.size / squared))
                )
            if samples and index in {0, len(frames) // 2, len(frames) - 1}:
                from PIL import Image

                directory = Path(samples)
                directory.mkdir(parents=True, exist_ok=True)
                Image.fromarray(actual).save(
                    directory / f"cam{camera}-{index}-decoded.png"
                )
                Image.fromarray(source).save(
                    directory / f"cam{camera}-{index}-source.png"
                )

    try:
        if not parent.poll(30):
            raise TimeoutError("benchmark server did not start")
        endpoint = parent.recv()
        start = time.perf_counter()
        with connect(
            endpoint,
            robot_id="replay",
            image_transport=mode,
            image_keyframe_interval=interval,
            image_compression_level=level,
            image_quality=quality,
        ) as client:
            reset_start = time.perf_counter_ns()
            initial = client.reset(Scene("benchmark", "replay prerecorded pixels"))
            reset_ms = (time.perf_counter_ns() - reset_start) / 1e6
            check_images(initial, 0)
            for index in range(1, len(expected[0])):
                action = np.full(54, index / len(expected[0]))
                cpu_start, wall_start = time.process_time(), time.perf_counter_ns()
                result = client.step(Action(action))
                latencies.append((time.perf_counter_ns() - wall_start) / 1e6)
                cpu += time.process_time() - cpu_start
                obs = result.observation
                assert result.info["action_index"] == index
                assert obs.state_time == 100 + index / hz
                np.testing.assert_array_equal(obs.state["joint_pos"], action)
                check_images(obs, index)
                received += 1
            client.stop()
        wall = time.perf_counter() - start
        parent.send(None)
        if not parent.poll(30):
            raise TimeoutError("benchmark metrics did not arrive")
        metrics = parent.recv()
    finally:
        process.join(3)
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()
        child.close()
        client_module.ImageDecoder = original_decoder
    if process.exitcode:
        raise RuntimeError(f"benchmark server exited {process.exitcode}")
    metrics["encode_ms"] = percentiles(metrics["encode_ms"])
    mse = quality_stats["squared"] / quality_stats["pixels"]
    metrics.update(
        mode=mode,
        encoder=encoder if mode == H264 else None,
        quality=quality if mode == H264 else None,
        reset_ms=reset_ms,
        keyframe_interval=interval,
        level=level,
        decode_ms=percentiles(decoded),
        step_ms=percentiles(latencies),
        steps=received,
        wall_s=wall,
        client_step_cpu_s=cpu,
        client_max_rss_kib=memory()[1],
        rgb_exact=quality_stats["max_error"] == 0,
        quality_metrics=dict(
            mse=mse,
            psnr_db=float(10 * np.log10(255**2 / mse)) if mse else None,
            mean_absolute_error=quality_stats["absolute"] / quality_stats["pixels"],
            max_absolute_error=quality_stats["max_error"],
            frame_psnr_db=dict(
                zip(
                    ("min", "p5", "p50"),
                    np.percentile(quality_stats["frame_psnr"], [0, 5, 50]).tolist(),
                )
            )
            if quality_stats["frame_psnr"]
            else None,
        ),
        websocket_mbps_at_source_hz=metrics["websocket_bytes"]
        * 8
        * hz
        / len(expected[0])
        / 1e6,
    )
    return metrics


def _case(pipe, arguments):
    try:
        pipe.send({"result": run_case(*arguments)})
    except BaseException as error:
        pipe.send({"error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        pipe.close()


def isolated_case(*arguments):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_case, args=(child, arguments))
    process.start()
    try:
        if not parent.poll(300):
            raise TimeoutError("benchmark case did not complete")
        response = parent.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]
    finally:
        process.join(3)
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()
        child.close()


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    paths, sources = [], []
    if args.video:
        import cv2

        for index, source in enumerate(args.video):
            capture = cv2.VideoCapture(str(source))
            frames = []
            while len(frames) < args.frames:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            fps = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            if len(frames) < 2:
                raise ValueError(f"not enough frames: {source}")
            path = args.output / f"cam{index}.npy"
            np.save(path, np.stack(frames))
            paths.append(str(path.resolve()))
            sources.append(
                dict(
                    path=str(source.resolve()),
                    sha256=digest(source),
                    frames=len(frames),
                    shape=list(frames[0].shape),
                    fps=fps,
                )
            )
        count = min(source["frames"] for source in sources)
        for path in paths:
            frames = np.load(path)
            if len(frames) != count:
                np.save(path, frames[:count])
        if len(paths) == 1:
            paths *= args.cameras
    elif args.arrays:
        paths = [str(path.resolve()) for path in args.arrays]
        sources = [
            dict(
                path=path,
                shape=list(np.load(path, mmap_mode="r").shape),
                sha256=digest(path),
            )
            for path in paths
        ]
    else:
        for camera in range(args.cameras):
            rng = np.random.default_rng(camera)
            base = rng.integers(0, 256, (args.height, args.width, 3), dtype=np.uint8)
            path = args.output / f"cam{camera}.npy"
            frames = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.uint8, shape=(args.frames, *base.shape)
            )
            for index in range(args.frames):
                frames[index] = base
                x = index * 3 % (args.width - 32)
                frames[index, 10:42, x : x + 32] = (camera * 50, index % 256, 160)
            frames.flush()
            paths.append(str(path.resolve()))
        sources = [
            dict(
                kind="synthetic moving square over fixed random texture",
                seed="camera index",
                frames=args.frames,
                shape=[args.height, args.width, 3],
            )
        ]
    arrays = [np.load(path, mmap_mode="r") for path in paths]
    if len({len(a) for a in arrays}) != 1 or any(
        a.dtype != np.uint8 or a.ndim != 4 or a.shape[-1] != 3 for a in arrays
    ):
        raise ValueError(
            "sources must have equal frame counts and RGB uint8 NHWC format"
        )
    return paths, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, action="append")
    source.add_argument("--arrays", type=Path, nargs="+")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--cameras", type=int, default=3)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--hz", type=float, default=20)
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--quality", type=int, default=23)
    parser.add_argument(
        "--h264-encoders", nargs="+", choices=("x264", "nvenc"), default=["x264"]
    )
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--keyframe-interval", type=int, default=60)
    args = parser.parse_args()
    paths, sources = prepare(args)
    gpu = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if "nvenc" in args.h264_encoders
        else None
    )
    report = dict(
        gpu=gpu,
        sources=sources,
        camera_count=len(paths),
        source_hz=args.hz,
        environment=dict(
            platform=platform.platform(),
            python=platform.python_version(),
            numpy=np.__version__,
            cpu=next(
                (
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")
                ),
                platform.processor(),
            ),
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
        scope="Independent local processes, loopback WebSocket, unpaced replay; no robot. NVENC uses the local NVIDIA GPU if explicitly requested. RGB-to-YUV encoding and CPU decode/RGB restoration are included. Server-to-client RPC bytes include description, reset, step, clock, stop and close. WebSocket bytes include control frames and close, excluding HTTP handshake/TCP/IP/TLS. CPU server includes session; client CPU includes timed steps; Linux /proc VmHWM RSS includes loaded source arrays; each case uses fresh client and server processes. One input video is replicated as independent camera streams. Quality is relative to decoded source videos, not original sensor pixels; null PSNR means exact equality. Sample image writing and quality calculation are outside step/codec timings, but included in wall_s.",
        results=[],
    )
    cases = [
        ("raw", args.keyframe_interval, "x264"),
        (CODEC, args.keyframe_interval, "x264"),
    ]
    cases += [(H264, args.keyframe_interval, encoder) for encoder in args.h264_encoders]
    for mode, interval, encoder in cases:
        samples = (
            str((args.output / f"samples-{mode}-{encoder}").resolve())
            if args.save_samples
            else None
        )
        result = isolated_case(
            paths, mode, interval, args.level, args.hz, args.quality, encoder, samples
        )
        result["reduction_vs_raw"] = 1 - result["websocket_bytes"] / (
            report["results"][0]["websocket_bytes"]
            if report["results"]
            else result["websocket_bytes"]
        )
        report["results"].append(result)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
