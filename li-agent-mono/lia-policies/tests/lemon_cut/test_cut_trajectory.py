from dataclasses import replace
import csv

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lia_policies.lemon_cut.cut_trajectory import (
    CutParameters,
    KinematicChain,
    generate_cut_path,
    solve_path,
)
from lia_policies.lemon_cut.tool import generate_cartesian_cut_trajectory as cli


def small_cut(**values):
    return replace(
        CutParameters(),
        hold_duration=0.1,
        approach_duration=0.2,
        precut_duration=0.2,
        cut_duration=1.0,
        retract_duration=0.2,
        translate_duration=0.2,
        return_duration=0.2,
        stroke_ramp_duration=0.1,
        strokes_per_cut=2,
        bottom_strokes=0,
        approach_offset=(0.01, 0.0, 0.01),
        precut_descent=0.001,
        descent=0.002,
        stroke_amplitude=0.001,
        **values,
    )


def test_path_has_explicit_time_nonuniform_cut_offsets_and_returns_to_start():
    start = np.eye(4)
    orientation = Rotation.from_euler("z", 0.1).as_matrix()
    parameters = small_cut(cut_offsets_y=(0.0, -0.004, -0.009, -0.014))
    times, poses = generate_cut_path(start, orientation, parameters)
    assert times[0] == 0
    np.testing.assert_allclose(np.diff(times), 1 / parameters.rate)
    np.testing.assert_allclose(poses[0], start)
    np.testing.assert_allclose(poses[-1], start, atol=1e-12)
    for offset in parameters.cut_offsets_y:
        bottom = np.array((0.01, offset, 0.007))
        matches = np.flatnonzero(
            np.linalg.norm(poses[:, :3, 3] - bottom, axis=1) < 1e-10
        )
        assert len(matches)
        np.testing.assert_allclose(poses[matches[0], :3, :3], orientation, atol=1e-12)


def test_chain_solves_a_small_robot_without_importing_robot_packages(tmp_path):
    urdf = tmp_path / "arm.urdf"
    urdf.write_text("""<robot name="test">
      <link name="base"/><link name="arm"/><link name="tip"/>
      <joint name="turn" type="revolute"><parent link="base"/><child link="arm"/>
        <axis xyz="0 0 1"/><limit lower="-2" upper="2" velocity="1"/></joint>
      <joint name="tool" type="fixed"><parent link="arm"/><child link="tip"/>
        <origin xyz="1 0 0"/></joint></robot>""")
    chain = KinematicChain.from_urdf(
        urdf, base_link="base", tip_link="tip", movable_joint_names=["turn"]
    )
    angles = np.array((0.0, 0.1, 0.2))
    poses = np.stack([chain.fk([angle]) for angle in angles])
    np.testing.assert_allclose(
        poses[:, :2, 3], np.array((np.cos(angles), np.sin(angles))).T
    )
    solved = solve_path(chain, [0.0, 1.0, 2.0], poses, [0.0])
    np.testing.assert_allclose(solved[:, 0], angles, atol=2e-6)
    with pytest.raises(ValueError, match="velocity"):
        solve_path(chain, [0.0, 0.001, 0.002], poses, [0.0])
    with pytest.raises(ValueError, match="FK"):
        solve_path(chain, [0.0, 1.0, 2.0], poses, [0.3])


class CartesianRobot:
    lower_limits, upper_limits = np.full(7, -10.0), np.full(7, 10.0)
    velocity_limits = np.full(7, 10.0)

    def fk(self, q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        pose[:3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
        return pose

    def solve(self, pose, seed):
        return np.r_[
            pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_rotvec(), seed[6]
        ]


def test_cli_preserves_template_columns_and_only_speed_changes_timestamps(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        cli.KinematicChain, "from_urdf", lambda *args, **kwargs: CartesianRobot()
    )
    source = tmp_path / "input.csv"
    columns = ["timestamp", "left_obs_joint_0", *cli.RIGHT_COLUMNS, "label"]
    template = dict.fromkeys(columns, "0")
    template.update(left_obs_joint_0="0.123456789", label="kept")
    with source.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow(template)
    samples = []
    for speed in (1.0, 2.0):
        output = tmp_path / f"output-{speed}.csv"
        cli.main(
            [
                "--input",
                str(source),
                "--urdf",
                "injected.urdf",
                "--output",
                str(output),
                "--cut-count",
                "2",
                "--cut-separations-y",
                "-.004",
                "--speed-multiplier",
                str(speed),
                "--approach-offset",
                "0",
                "0",
                "0",
                "--cut-duration",
                "2",
                "--strokes-per-cut",
                "1",
                "--bottom-strokes",
                "0",
                "--precut-descent",
                ".001",
                "--descent",
                ".001",
                "--stroke-amplitude",
                ".001",
            ]
        )
        with output.open() as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == columns
            rows = list(reader)
        assert all(
            row["label"] == "kept" and row["left_obs_joint_0"] == "0.123456789"
            for row in rows
        )
        samples.append(rows)
    np.testing.assert_allclose(
        [float(r["timestamp"]) for r in samples[0]],
        [2 * float(r["timestamp"]) for r in samples[1]],
        atol=1e-9,
    )
    assert [[r[c] for c in cli.RIGHT_COLUMNS] for r in samples[0]] == [
        [r[c] for c in cli.RIGHT_COLUMNS] for r in samples[1]
    ]
