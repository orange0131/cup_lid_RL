"""Run real CUDA model and native Isaac process cancellation/fault evidence."""

from pathlib import Path
import os, json, signal, subprocess, time, sqlite3
from lia_workbench.record.journal import Journal, verify


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Exercise actual model/Isaac cancellation and native process failure"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    for mode in ("cancel", "fault"):
        output = args.output / ("native-" + mode)
        log = output.with_suffix(".log").open("wb")
        command = [
            str(root / ".pixi/envs/workbench/bin/python"),
            "-m",
            "lia_libero.rollout",
            "isaac_python=" + str(root / ".pixi/envs/isaac-vla/bin/python"),
            "usd="
            + str(
                root
                / "outputs/workbench/pi05/scene/pinned-import/model/localized/localized.usda"
            ),
            "source_xml="
            + str(
                root
                / ".runtime/RoboVerse/roboverse_pack/tasks/libero/native_bundles/goal__put_the_bowl_on_the_plate/model.xml"
            ),
            "initial_state="
            + str(
                root
                / ".runtime/RoboVerse/roboverse_pack/tasks/libero/native_bundles/goal__put_the_bowl_on_the_plate/init.npz"
            ),
            "hydra.run.dir=" + str(output),
            "max_steps=30",
        ]
        process = subprocess.Popen(
            command, cwd=root, stdout=log, stderr=subprocess.STDOUT
        )
        deadline = time.monotonic() + 180
        injected = False
        while process.poll() is None and time.monotonic() < deadline:
            try:
                with Journal.open(
                    output / "runs" / (output / "run-id.txt").read_text().strip()
                ) as reader:
                    requests = [
                        e
                        for e in reader.events()
                        if e["kind"] == "operation_requested"
                        and e["payload"].get("kind") == "physical_control_interval"
                    ]
                    active = next(
                        (
                            {"operation_id": e["operation_id"]}
                            for e in reversed(requests)
                            if reader.operation(e["operation_id"])["status"]
                            == "accepted"
                        ),
                        None,
                    )
                if active:
                    if mode == "cancel":
                        os.kill(process.pid, signal.SIGINT)
                    else:
                        children = (
                            (
                                Path("/proc")
                                / str(process.pid)
                                / "task"
                                / str(process.pid)
                                / "children"
                            )
                            .read_text()
                            .split()
                        )
                        worker = next(
                            int(pid)
                            for pid in children
                            if b"lia_libero.worker"
                            in (Path("/proc") / pid / "cmdline").read_bytes()
                        )
                        os.kill(worker, signal.SIGKILL)
                    injected = True
                    operation_id = active["operation_id"]
                    break
            except (sqlite3.Error, FileNotFoundError, StopIteration, TypeError):
                pass
            time.sleep(0.005)
        if not injected:
            process.terminate()
            process.wait(timeout=45)
            raise RuntimeError("no active native interval found for " + mode)
        process.wait(timeout=90)
        log.close()
        with Journal.open(
            output / "runs" / (output / "run-id.txt").read_text().strip()
        ) as reader:
            op = reader.wait(operation_id, timeout_s=0)
            assert op["status"] in (
                {"succeeded", "cancelled"} if mode == "cancel" else {"failed"}
            ), op
            assert reader.run()["status"] == (
                "cancelled" if mode == "cancel" else "failed"
            )
            events = reader.subscribe(after=0, timeout_s=0.01)
            assert reader.subscribe(after=events[-1]["sequence"], timeout_s=0.01) == []
            details = reader.run()["details"]
            shutdown = next(
                r["shutdown"] for r in details["resource_cleanup"] if "shutdown" in r
            )
            assert shutdown["physical_stop_confirmed"] == (mode == "cancel"), details
        report = {
            "fixture": "actual CUDA model + native GPU worker, injected " + mode,
            "process_exit_code": process.returncode,
            "operation": op,
            "run_details": details,
            "verification": verify(
                output / "runs" / (output / "run-id.txt").read_text().strip()
            ),
        }
        (output / "failure-validation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            "VALIDATED",
            mode,
            report["verification"],
            shutdown["physical_stop_confirmed"],
            flush=True,
        )


if __name__ == "__main__":
    main()
