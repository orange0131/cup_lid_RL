"""Export source-timed success demo views for offline reward calibration."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from single_franka.expert_data import episode_paths


def export(manifest, output, offset=0):
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for location in manifest["sources"]:
        episode = [
            e
            for e in reversed(manifest["episodes"])
            if e["dataset_root"] == location and e["length"] <= 2701
        ][offset]
        root = Path(location)
        info = json.loads((root / "meta/info.json").read_text())
        paths = episode_paths(info, episode["episode_index"], manifest["cameras"])
        table = pq.read_table(root / paths[0])
        times = table["timestamp"].to_numpy()
        end = float(times[-1])
        targets = np.r_[
            np.arange(0, end - 2 + 1e-8, 2), np.linspace(end - 1.5, end, 16)
        ]
        indices = np.unique([int(np.argmin(abs(times - t))) for t in targets])
        state = np.asarray(table["observation.state"].to_pylist(), np.float32)
        images = {}
        for camera, path in zip(("cam0", "cam1"), paths[1:], strict=True):
            cap = cv2.VideoCapture(str(root / path))
            frames = []
            try:
                for index in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("failed to decode expert calibration frame")
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            finally:
                cap.release()
            images[camera] = np.asarray(frames)
        name = root.parent.name + "_" + str(episode["episode_index"])
        np.savez_compressed(
            output / (name + ".npz"),
            times=times[indices],
            joint_pos=state[indices][:, list(range(7)) + list(range(14, 36))],
            image_times=np.repeat(times[indices, None], 2, axis=1),
            **images,
        )
        cards = [
            np.hstack([cv2.resize(images[k][i], (400, 280)) for k in ("cam0", "cam1")])
            for i in (0, len(indices) - 16, len(indices) - 1)
        ]
        cv2.imwrite(
            str(output / (name + ".jpg")),
            cv2.cvtColor(np.vstack(cards), cv2.COLOR_RGB2BGR),
        )
        entries.append(
            dict(
                sample=name + ".npz",
                outcome="success",
                split="calibration",
                provenance="user_confirmed_success_demonstration",
                source=episode,
            )
        )
    (output / "labels.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    export(json.loads(args.manifest.read_text()), args.output, args.offset)
