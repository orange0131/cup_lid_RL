from pathlib import Path
import json
import shutil

import pytest

from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
import numpy as np

from lia_scene_calibration.calibration import (
    base_to_camera,
    base_to_tabletop,
    camera_to_base,
    camera_to_tabletop,
    load_calibration,
    quaternion_xyzw_to_matrix,
    tabletop_to_camera,
    tabletop_to_base,
)
from lia_scene_calibration.calibrated_tf_publisher import (
    effective_camera_mount_frame,
    make_camera_to_base_transform,
    make_camera_mount_to_base_transform,
    make_tabletop_to_base_transform,
)
from lia_scene_calibration.tabletop_scene_publisher import (
    make_tabletop_collision_object,
)


CALIBRATION_DIR = Path(__file__).resolve().parent / "fixtures/synthetic_installation"


def test_explicit_synthetic_calibration_loads_without_task_assets():
    data = json.loads((CALIBRATION_DIR / "extrinsics.json").read_text())
    assert data["test_data"]["measured"] is False
    assert "Synthetic CPU test" in data["test_data"]["provenance"]
    calibration = load_calibration(CALIBRATION_DIR)

    assert calibration.camera_to_base_rotation.shape == (3, 3)
    assert calibration.camera_frame == "cam0_color_optical_frame"
    assert calibration.camera_to_base_frame == "left_fr3v2_link0"
    assert calibration.gravity_down_camera_frame == "cam0_color_optical_frame"
    assert calibration.tabletop_frame == "synthetic_level_axes"
    assert "cam0_color_optical_frame origin" in calibration.tabletop_origin
    assert "anti-gravity" in calibration.tabletop_z_axis
    assert "camera +Z" in calibration.tabletop_x_axis
    assert np.isclose(
        np.linalg.norm(calibration.gravity_down_camera),
        1.0,
    )
    assert np.isclose(np.linalg.norm(calibration.base_up_vector), 1.0)


def test_synthetic_transforms_match_independent_quarter_turn_geometry():
    calibration = load_calibration(CALIBRATION_DIR)
    np.testing.assert_allclose(
        camera_to_base(calibration, np.array([0.4, 0.5, 0.6])),
        [-0.4, 0.2, 0.9],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tabletop_to_camera(calibration, np.array([0.4, 0.5, 0.6])),
        [-0.5, -0.6, 0.4],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tabletop_to_base(calibration, np.array([0.4, 0.5, 0.6])),
        [0.7, -0.7, 0.7],
        atol=1e-12,
    )
    np.testing.assert_allclose(calibration.base_up_vector, [1.0, 0.0, 0.0], atol=1e-12)


def test_tabletop_base_transform_round_trip():
    calibration = load_calibration(CALIBRATION_DIR)
    point_tabletop = np.array([0.42, -0.10, -0.45])

    point_base = tabletop_to_base(calibration, point_tabletop)
    recovered_tabletop = base_to_tabletop(calibration, point_base)

    np.testing.assert_allclose(recovered_tabletop, point_tabletop, atol=1e-9)


def test_camera_base_transform_round_trip():
    calibration = load_calibration(CALIBRATION_DIR)
    point_camera = np.array([0.10, -0.02, 0.75])

    point_base = camera_to_base(calibration, point_camera)
    recovered_camera = base_to_camera(calibration, point_base)

    np.testing.assert_allclose(recovered_camera, point_camera, atol=1e-9)


def test_tabletop_camera_transform_round_trip():
    calibration = load_calibration(CALIBRATION_DIR)
    point_tabletop = np.array([0.42, -0.10, -0.45])

    point_camera = tabletop_to_camera(calibration, point_tabletop)
    recovered_tabletop = camera_to_tabletop(calibration, point_camera)

    np.testing.assert_allclose(recovered_tabletop, point_tabletop, atol=1e-9)


def test_camera_tf_message_matches_camera_to_base_calibration():
    calibration = load_calibration(CALIBRATION_DIR)
    identity = _transform(
        parent=calibration.camera_to_base_frame,
        child=calibration.camera_to_base_frame,
        translation=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )

    transform = make_camera_to_base_transform(
        calibration=calibration,
        base_frame=calibration.camera_to_base_frame,
        camera_frame="cam0_color_optical_frame",
        base_to_calibration_base=identity,
        stamp=_stamp(),
    )

    assert transform.header.frame_id == calibration.camera_to_base_frame
    assert transform.child_frame_id == "cam0_color_optical_frame"
    np.testing.assert_allclose(
        _translation(transform),
        calibration.camera_to_base_translation,
    )
    assert abs(transform.transform.rotation.w) > 0.0


def test_tabletop_tf_uses_camera_origin_and_calibrated_gravity_axes():
    calibration = load_calibration(CALIBRATION_DIR)
    identity = _transform(
        parent=calibration.camera_to_base_frame,
        child=calibration.camera_to_base_frame,
        translation=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    base_to_camera = make_camera_to_base_transform(
        calibration=calibration,
        base_frame=calibration.camera_to_base_frame,
        camera_frame="cam0_color_optical_frame",
        base_to_calibration_base=identity,
        stamp=_stamp(),
    )

    transform = make_tabletop_to_base_transform(
        calibration=calibration,
        base_frame=calibration.camera_to_base_frame,
        tabletop_frame="synthetic_level_axes",
        base_to_camera=base_to_camera,
        stamp=_stamp(),
    )

    assert transform.header.frame_id == calibration.camera_to_base_frame
    assert transform.child_frame_id == "synthetic_level_axes"
    np.testing.assert_allclose(
        _translation(transform),
        calibration.camera_to_base_translation,
    )
    np.testing.assert_allclose(
        _rotation(transform),
        calibration.camera_to_base_rotation @ calibration.tabletop_to_camera_rotation,
        atol=1e-12,
    )


def test_tabletop_collision_geometry_sits_below_the_calibrated_surface():
    tabletop = make_tabletop_collision_object(
        frame_id="lia_root",
        object_id="lemon_tabletop",
        size_xyz="1.2 1.8 0.04",
        center_xyz="0 0 -0.02",
    )

    assert tabletop.header.frame_id == "lia_root"
    assert tabletop.id == "lemon_tabletop"
    assert list(tabletop.primitives[0].dimensions) == [1.2, 1.8, 0.04]
    assert tabletop.primitive_poses[0].position.z == -0.02


def test_effective_camera_mount_frame_derives_orbbec_link():
    assert (
        effective_camera_mount_frame(
            configured_mount_frame="",
            camera_frame="cam0_color_optical_frame",
        )
        == "cam0_link"
    )


def test_effective_camera_mount_frame_uses_configured_override():
    assert (
        effective_camera_mount_frame(
            configured_mount_frame="fixture_camera_link",
            camera_frame="cam0_color_optical_frame",
        )
        == "fixture_camera_link"
    )


def test_camera_mount_tf_composes_mount_and_camera_calibration():
    calibration = load_calibration(CALIBRATION_DIR)
    mount_to_camera = _transform(
        parent="cam0_link",
        child="cam0_color_optical_frame",
        translation=(0.0, 0.024, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    identity = _transform(
        parent=calibration.camera_to_base_frame,
        child=calibration.camera_to_base_frame,
        translation=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )

    transform = make_camera_mount_to_base_transform(
        calibration=calibration,
        base_frame=calibration.camera_to_base_frame,
        camera_mount_frame="cam0_link",
        camera_mount_to_camera=mount_to_camera,
        base_to_calibration_base=identity,
        stamp=_stamp(),
    )

    assert transform.header.frame_id == calibration.camera_to_base_frame
    assert transform.child_frame_id == "cam0_link"
    np.testing.assert_allclose(
        _translation(transform),
        calibration.camera_to_base_translation
        - calibration.camera_to_base_rotation @ np.array([0.0, 0.024, 0.0]),
    )


def test_camera_tf_composes_calibration_parent_into_requested_base_frame():
    calibration = load_calibration(CALIBRATION_DIR)
    root_to_calibration_base = _transform(
        parent="lia_root",
        child=calibration.camera_to_base_frame,
        translation=(-0.038, -0.180, 0.304),
        quaternion_xyzw=(-0.167, -0.339, 0.845, -0.380),
    )

    transform = make_camera_to_base_transform(
        calibration=calibration,
        base_frame="lia_root",
        camera_frame="cam0_color_optical_frame",
        base_to_calibration_base=root_to_calibration_base,
        stamp=_stamp(),
    )

    root_rotation = quaternion_xyzw_to_matrix([-0.167, -0.339, 0.845, -0.380])
    expected_translation = (
        root_rotation @ calibration.camera_to_base_translation
        + np.array([-0.038, -0.180, 0.304])
    )
    assert transform.header.frame_id == "lia_root"
    np.testing.assert_allclose(_translation(transform), expected_translation)


def _transform(*, parent, child, translation, quaternion_xyzw):
    stamped = TransformStamped()
    stamped.header.stamp = _stamp()
    stamped.header.frame_id = parent
    stamped.child_frame_id = child
    stamped.transform.translation.x = float(translation[0])
    stamped.transform.translation.y = float(translation[1])
    stamped.transform.translation.z = float(translation[2])
    stamped.transform.rotation.x = float(quaternion_xyzw[0])
    stamped.transform.rotation.y = float(quaternion_xyzw[1])
    stamped.transform.rotation.z = float(quaternion_xyzw[2])
    stamped.transform.rotation.w = float(quaternion_xyzw[3])
    return stamped


def _stamp():
    return Time()


def _translation(transform):
    return np.array(
        [
            transform.transform.translation.x,
            transform.transform.translation.y,
            transform.transform.translation.z,
        ]
    )


def _rotation(transform):
    return quaternion_xyzw_to_matrix(
        [
            transform.transform.rotation.x,
            transform.transform.rotation.y,
            transform.transform.rotation.z,
            transform.transform.rotation.w,
        ]
    )


def test_invalid_calibration_does_not_generate_nan_tf():
    import pytest
    from lia_scene_calibration.calibration import (
        tabletop_basis,
        quaternion_xyzw_to_matrix,
    )

    for vector in ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [float("nan"), 1.0, 0.0]):
        with pytest.raises(ValueError):
            tabletop_basis(np.array(vector))
    with pytest.raises(ValueError):
        quaternion_xyzw_to_matrix([0.0, 0.0, 0.0, float("nan")])


def test_external_calibrations_are_independent_and_do_not_require_grasp_data(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    shutil.copyfile(CALIBRATION_DIR / "extrinsics.json", first / "extrinsics.json")
    data = json.loads((first / "extrinsics.json").read_text())
    data["camera_to_base"]["translation"] = [0.1, 0.2, 0.3]
    (second / "extrinsics.json").write_text(json.dumps(data))
    a = load_calibration(first)
    b = load_calibration(second)
    np.testing.assert_allclose(b.camera_to_base_translation, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(
        a.camera_to_base_translation, load_calibration(first).camera_to_base_translation
    )
    assert not np.allclose(a.camera_to_base_translation, b.camera_to_base_translation)


@pytest.mark.parametrize("path", ["", "  ", "relative/calibration"])
def test_calibration_requires_explicit_absolute_path(path):
    with pytest.raises(ValueError, match="calibration_dir"):
        load_calibration(path)


def test_missing_calibration_does_not_fall_back_to_package_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="extrinsics.json"):
        load_calibration(tmp_path)
