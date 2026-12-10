"""Generate a dual-arm CSV with a Cartesian right-arm sawing motion."""

import argparse
import csv
from dataclasses import fields
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from lia_policies.lemon_cut.cut_trajectory import (
    CutParameters,
    KinematicChain,
    generate_cut_path,
    solve_path,
)

RIGHT_COLUMNS = tuple(f"right_obs_joint_{i}" for i in range(7))
RIGHT_JOINTS = tuple(f"right_fr3v2_joint{i}" for i in range(1, 8))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Template CSV; use its first row as the start.",
    )
    parser.add_argument("--urdf", required=True, type=Path, help="Expanded robot URDF.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-link", default="lychee_root")
    parser.add_argument("--tip-link", default="right_fr3v2_link8")
    scalar_fields = [
        f
        for f in fields(CutParameters)
        if f.name not in ("cut_offsets_y", "approach_offset")
    ]
    for field in scalar_fields:
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=type(field.default),
            default=field.default,
        )
    parser.add_argument("--cut-count", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--cut-separation-y", type=float, default=-0.014)
    parser.add_argument("--cut-separations-y", type=float, nargs="+")
    parser.add_argument(
        "--approach-offset", type=float, nargs=3, default=CutParameters.approach_offset
    )
    parser.add_argument(
        "--bottom-z",
        type=float,
        help="Absolute tip bottom Z in the base frame; overrides descent.",
    )
    parser.add_argument("--cut-orientation-xyzw", type=float, nargs=4)
    parser.add_argument(
        "--speed-multiplier",
        type=float,
        default=1.0,
        help="Scale playback speed without changing samples.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed_multiplier) or args.speed_multiplier <= 0:
        raise ValueError("--speed-multiplier must be finite and positive")
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns, template = reader.fieldnames, next(reader, None)
    if template is None or not set(("timestamp", *RIGHT_COLUMNS)) <= set(columns):
        raise ValueError(
            "template CSV requires timestamp, right-arm columns and a first sample"
        )
    seed = np.array([float(template[name]) for name in RIGHT_COLUMNS])
    chain = KinematicChain.from_urdf(
        args.urdf,
        base_link=args.base_link,
        tip_link=args.tip_link,
        movable_joint_names=RIGHT_JOINTS,
    )
    start = chain.fk(seed)
    separations = args.cut_separations_y
    if separations is None:
        separations = [args.cut_separation_y] * (args.cut_count - 1)
    if len(separations) != args.cut_count - 1:
        raise ValueError("--cut-separations-y must contain cut-count minus one values")
    values = {field.name: getattr(args, field.name) for field in scalar_fields}
    if args.bottom_z is not None:
        values["descent"] = (
            start[2, 3] + args.approach_offset[2] - args.precut_descent - args.bottom_z
        )
    parameters = CutParameters(
        **values,
        cut_offsets_y=tuple(np.r_[0.0, np.cumsum(separations)]),
        approach_offset=tuple(args.approach_offset),
    )
    orientation = (
        start[:3, :3]
        if args.cut_orientation_xyzw is None
        else Rotation.from_quat(args.cut_orientation_xyzw).as_matrix()
    )
    times, poses = generate_cut_path(start, orientation, parameters)
    times /= args.speed_multiplier
    positions = solve_path(chain, times, poses, seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for time, q in zip(times, positions, strict=True):
            row = {**template, "timestamp": f"{time:.9f}"}
            row.update(
                (name, f"{value:.9f}")
                for name, value in zip(RIGHT_COLUMNS, q, strict=True)
            )
            writer.writerow(row)
    print(f"Wrote {len(times)} samples ({times[-1]:.3f} s) to {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"generate_cartesian_cut_trajectory failed: {error}", file=sys.stderr)
        raise SystemExit(1)
