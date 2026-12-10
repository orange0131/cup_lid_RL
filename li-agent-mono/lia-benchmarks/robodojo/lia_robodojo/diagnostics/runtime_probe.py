"""Minimal renderer and pinned X5 USD probe; run in the official Python 3.11."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("usd", nargs="?")
parser.add_argument("--skip-driver-verification", action="store_true")
parser.add_argument("--defer-stage", action="store_true")
parser.add_argument("--disable-ngx", action="store_true")
parser.add_argument("--no-crash-reporter", action="store_true")
parser.add_argument(
    "--slow-shutdown",
    action="store_true",
    help="diagnose full Kit extension teardown instead of its upstream default process shutdown",
)
parser.add_argument("--cpu-threads", type=int, default=32)
parser.add_argument("--kit-arg", action="append", default=[])
parser.add_argument(
    "--camera-output",
    type=Path,
    help="require real rendered RGB and save a diagnostic clip; this is not a benchmark rollout",
)
args = parser.parse_args()
# SimulationApp forwards sys.argv to Kit. Keep probe options out of Kit's CLI.
sys.argv = [sys.argv[0], *args.kit_arg]
config = {
    "headless": True,
    "hide_ui": True,
    "create_new_stage": not args.defer_stage,
    "limit_cpu_threads": args.cpu_threads,
    "enable_crashreporter": not args.no_crash_reporter,
    "fast_shutdown": not args.slow_shutdown,
    "extra_args": [],
}
if args.skip_driver_verification:
    config["extra_args"].append("--/rtx/verifyDriverVersion/enabled=false")
if args.disable_ngx:
    config["extra_args"].append("--/ngx/enabled=false")
print("ISAAC_APP_PROBE_CONFIG", json.dumps(config, sort_keys=True), flush=True)
print("ISAAC_APP_PROBE_KIT_ARGS", json.dumps(args.kit_arg), flush=True)
from isaacsim import SimulationApp

app = SimulationApp(config)
try:
    print("ISAAC_APP_PROBE_OK", flush=True)
    if args.defer_stage:
        from isaacsim.core.utils.stage import create_new_stage

        create_new_stage()
        for _ in range(5):
            app.update()
        print("ISAAC_APP_STAGE_OK", flush=True)
    if args.usd:
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(args.usd)
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joint = UsdPhysics.RevoluteJoint(prim)
                print(
                    "X5_USD_LIMIT",
                    prim.GetName(),
                    joint.GetLowerLimitAttr().Get(),
                    joint.GetUpperLimitAttr().Get(),
                    flush=True,
                )
    if args.camera_output:
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux
        import subprocess

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            raise RuntimeError("renderer probe has no stage")
        cube = UsdGeom.Cube.Define(stage, "/ProbeCube")
        cube.GetSizeAttr().Set(1.0)
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.05, 0.05)])
        translation = cube.AddTranslateOp()
        UsdLux.DomeLight.Define(stage, "/ProbeLight").GetIntensityAttr().Set(1000.0)
        camera = rep.create.camera(position=(3.0, 3.0, 2.0), look_at=(0.0, 0.0, 0.0))
        render_product = rep.create.render_product(camera, (256, 256))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(render_product)
        frames = []
        try:
            for index in range(24):
                translation.Set(Gf.Vec3d(0.5 * np.sin(index * np.pi / 12), 0.0, 0.0))
                rep.orchestrator.step(rt_subframes=4)
                frame = rgb.get_data()
                if frame.dtype != np.uint8 or frame.shape != (256, 256, 4):
                    raise RuntimeError(
                        f"no valid camera frame: {frame.shape} {frame.dtype}"
                    )
                frames.append(frame[:, :, :3].copy())
            pixels = np.stack(frames)
            if np.std(pixels[0].astype(float), axis=(0, 1)).max() < 5:
                raise RuntimeError("camera output is blank or has no visible geometry")
            difference = float(np.abs(pixels[6].astype(float) - pixels[18]).mean())
            if difference < 1:
                raise RuntimeError("camera frames do not respond to scene motion")
            args.camera_output.mkdir(parents=True, exist_ok=True)
            np.save(args.camera_output / "rgb.npy", pixels, allow_pickle=False)
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    "256x256",
                    "-framerate",
                    "12",
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(args.camera_output / "camera.mp4"),
                ],
                input=pixels.tobytes(),
                check=True,
                timeout=60,
            )
            evidence = {
                "scope": "renderer diagnostic, not RoboDojo simulation",
                "frames": len(frames),
                "shape": list(pixels.shape),
                "scene_motion_mean_absolute_difference": difference,
                "synthetic_placeholder": False,
                "isaacsim": importlib.metadata.version("isaacsim"),
                "python": platform.python_version(),
                "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "video_sha256": hashlib.sha256(
                    (args.camera_output / "camera.mp4").read_bytes()
                ).hexdigest(),
            }
            (args.camera_output / "camera.json").write_text(
                json.dumps(evidence, indent=2) + "\n"
            )
            print("ISAAC_APP_CAMERA_OK", json.dumps(evidence), flush=True)
        finally:
            rgb.detach(render_product)
            render_product.destroy()
except BaseException:
    # Isaac 5.1's default close exits Python with 0, even after a failed probe.
    # Preserve the failure; process exit releases this probe's GPU resources.
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    app.close(wait_for_replicator=False)
print("ISAAC_APP_CLOSE_OK", flush=True)
