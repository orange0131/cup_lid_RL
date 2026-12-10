"""Evaluate explicit visual ground truth with the production Sharpa reward parser."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from lia_policies.pi05_single_franka.jev_reward import (
    DecisionsClient,
    History,
    load_key,
)


def history(settings):
    return History(
        **{
            k: settings[k]
            for k in ("joint_names", "task", "image_size", "detail_roi")
            if k in settings
        }
    )


def build(entry, settings):
    source = Path(entry["source"])
    if entry["kind"] == "npz":
        recorded = history(settings)
        with np.load(source, allow_pickle=False) as data:
            for i, t in enumerate(data["times"]):
                recorded.add(
                    float(t),
                    data["joint_pos"][i],
                    {k: data[k][i] for k in ("cam0", "cam1")},
                    image_times=dict(
                        zip(
                            ("cam0", "cam1"),
                            data["image_times"][i].tolist(),
                            strict=True,
                        )
                    ),
                )
    elif entry["kind"] == "rrd":
        from lia_workbench.record.rrd import read_records
        from lia_workbench.experiments.expo_jev_reward import JevEpisodeReward

        capture = JevEpisodeReward.__new__(JevEpisodeReward)
        capture.history, capture.origin, capture.samples = (
            history(settings),
            None,
            deque(maxlen=32),
        )
        for rec in read_records(source):
            data = rec.data
            obs = data.get("observation") if isinstance(data, dict) else None
            if not isinstance(obs, dict) or "images" not in obs:
                continue
            raw = NS(**obs)
            now = max(raw.state_time, *raw.image_times.values())
            capture.body = NS(
                get_observation=lambda: raw, clock=NS(now_ns=lambda: round(now * 1e9))
            )
            capture._capture()
        recorded = capture.history
    else:
        raise ValueError("unsupported reward calibration source")
    request = recorded.request(settings)
    request["state"]["provenance"] = dict(
        source=str(source), kind=entry["kind"], image_state_synchronization_s=0.1
    )
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--settings",
        type=Path,
        default=Path("data/rewards/single_franka_two_lid_sharpa.jev.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--send", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    entries = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    identity = dict(
        settings_sha256=hashlib.sha256(args.settings.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    )
    report_file = args.output / "report.json"
    if report_file.exists():
        previous = json.loads(report_file.read_text())
        if any(previous.get(key) != value for key, value in identity.items()):
            raise ValueError("calibration inputs changed; use a new output directory")
    elif any(args.output.glob("*.request.json")):
        raise ValueError("unidentified cached requests; use a new output directory")
    report = dict(
        status="requests_only",
        **identity,
        independent_accuracy_estimate=False,
        cases=[],
    )
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    client = DecisionsClient(load_key(args.env_file), settings) if args.send else None
    for entry in entries:
        if entry["outcome"] not in ("success", "failure") or not entry["provenance"]:
            raise ValueError(
                "calibration requires explicit ground truth and provenance"
            )
        stem = args.output / entry["id"]
        request_file = stem.with_suffix(".request.json")
        if request_file.exists():
            request = json.loads(request_file.read_text())
        else:
            request = build(entry, settings)
            request_file.write_text(json.dumps(request, ensure_ascii=False) + "\n")
        row = dict(
            **entry,
            frames=len(request["state"]["frames"]),
            images=len(request["assets"]),
        )
        if client is not None:
            decision_file = stem.with_suffix(".decision.json")
            if decision_file.exists():
                decision = json.loads(decision_file.read_text())
            else:
                decision, response = client.evaluate(request)
                decision_file.write_text(json.dumps(decision, indent=2) + "\n")
                stem.with_suffix(".response.json").write_text(
                    json.dumps(response, indent=2) + "\n"
                )
            row.update(
                prediction=decision["label"],
                correct=decision["label"] == entry["outcome"],
                decision=decision,
            )
        report["cases"].append(row)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in row.items() if k != "decision"}), flush=True)
    if client is not None:
        report.update(
            status="evaluated",
            correct=sum(r["correct"] for r in report["cases"]),
            unknown=sum(r["prediction"] == "unknown" for r in report["cases"]),
            false_success=sum(
                r["prediction"] == "success" and r["outcome"] == "failure"
                for r in report["cases"]
            ),
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
