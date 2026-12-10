"""Check the selected training GPUs before allocating the model."""

import csv
import os
import subprocess


def check_gpus(visible, output):
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    failures = []
    for selected in visible.split(","):
        matches = [row for row in rows if row[0] == selected or row[1] == selected]
        if len(matches) != 1:
            raise ValueError(f"Cannot identify selected GPU {selected!r}")
        index, _, volatile, aggregate, remap_failed, recovery = matches[0]
        if (
            (volatile.isdigit() and int(volatile) > 0)
            or remap_failed.lower() == "yes"
            or recovery.lower() not in ("none", "n/a", "[n/a]")
        ):
            failures.append(
                f"GPU {index}: volatile uncorrectable ECC={volatile}, "
                f"aggregate={aggregate}, row remapping failed={remap_failed}, "
                f"recovery action={recovery}"
            )
    if failures:
        raise RuntimeError("Training GPU health check failed:\n" + "\n".join(failures))


def main():
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + visible,
                "--query-gpu=index,uuid,ecc.errors.uncorrected.volatile.total,"
                "ecc.errors.uncorrected.aggregate.total,remapped_rows.failure,gpu_recovery_action",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=20,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            "Selected GPU health query timed out; device/driver state is unconfirmed"
        ) from error
    check_gpus(visible, output)
    print("Selected training GPUs passed the ECC/recovery check", flush=True)


if __name__ == "__main__":
    main()
