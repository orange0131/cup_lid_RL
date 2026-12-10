"""Review and export a learned rollout using only its standalone journal."""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from lia_workbench.record.journal import Journal, verify
from lia_workbench.record.codec import read_array
from .task import on_goal, ReleasedOn


def review(path, output):
    path, output = Path(path), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = verify(path)

    def blob(ref):
        return (path / "blobs" / ref["blob_sha256"]).read_bytes()

    def restore(value):
        if isinstance(value, dict):
            if value.get("type") == "ndarray":
                return read_array(value, blob)
            return {k: restore(v) for k, v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    with Journal.open(path) as journal:
        events = journal.events()
        samples = {
            e["payload"]["sample_id"]: e["payload"]["sample"]
            for e in events
            if e["kind"] == "sample"
        }
        observations = [e for e in events if e["kind"] == "observation"]
        task = [e for e in events if e["kind"] == "task_evidence"]
        model = [
            e
            for e in events
            if e["kind"] == "model_inference" and e["payload"]["status"] == "succeeded"
        ]
        native = [e for e in events if e["kind"] == "native_feedback"]
        successes = []
        acceptance = ReleasedOn()
        native_success = []
        for event in native:
            native_success.append(acceptance.evaluate(restore(event["payload"])))
        for observation in observations:
            state = restore(observation["payload"]["state"])
            on = on_goal(state)
            released = bool(np.min(np.abs(state["q"][7:])) > 0.025)
            clear = bool(
                np.linalg.norm(state["libero_state"][:3] - state["object_positions"][0])
                > 0.08
            )
            successes.append(
                {
                    "observation_id": observation["observation_id"],
                    "time_s": state["time_s"],
                    "original_on": on,
                    "released": released,
                    "eef_clear": clear,
                }
            )
        for inference in model:
            receipt = restore(inference["payload"])
            if not np.isfinite(receipt["output"]["actions"]).all() or receipt["input"][
                "observation/state"
            ].shape != (8,):
                raise ValueError("invalid persisted model input/output")
        report.update(
            {
                "task_success_recomputed": any(
                    s["task_success"] for s in native_success
                ),
                "run": journal.run(),
                "model_calls": len(model),
                "native_feedback_samples": len(native),
                "task_evidence": successes,
                "video_clock": "Isaac simulation 20Hz, both cameras horizontally flipped to training convention",
            }
        )
        if observations:
            encoder = subprocess.Popen(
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
                    "512x256",
                    "-framerate",
                    "20",
                    "-i",
                    "-",
                    "-vf",
                    "scale=1536:768:flags=neighbor",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output / "full-rollout.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
            try:
                for observation in observations:
                    frames = []
                    for key in ("agentview", "wrist"):
                        frame = samples[observation["payload"]["samples"][key]][
                            "payload"
                        ]
                        frames.append(
                            np.frombuffer(blob(frame["data"]), np.uint8).reshape(
                                frame["height"], frame["width"], 3
                            )[:, ::-1]
                        )
                    encoder.stdin.write(
                        np.ascontiguousarray(np.concatenate(frames, axis=1)).tobytes()
                    )
            finally:
                encoder.stdin.close()
            if encoder.wait(timeout=30):
                raise RuntimeError("rollout video encoding failed")
    (output / "review.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return {k: v for k, v in report.items() if k not in ("run", "task_evidence")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.run, args.output), indent=2))


if __name__ == "__main__":
    main()
