import xml.etree.ElementTree as ET

import pytest

from lia_robots.core.calibration import Mount, load_mounts, mount

URDF = """<robot name="r">
  <link name="base"/><link name="arm"/><link name="tool"/>
  <joint name="mount" type="fixed"><parent link="base"/><child link="arm"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
  <joint name="wrist" type="revolute"><parent link="arm"/><child link="tool"/></joint>
</robot>"""


def _origin(urdf, child):
    joint = next(
        j
        for j in ET.fromstring(urdf).iter("joint")
        if j.find("child").get("link") == child
    )
    return [float(v) for v in joint.find("origin").get("xyz").split()], [
        float(v) for v in joint.find("origin").get("rpy").split()
    ]


def test_no_mounts_keeps_the_urdf_byte_for_byte():
    assert mount(URDF, ()) is URDF


def test_mount_sets_a_fixed_joint_and_attaches_new_frames():
    quarter_turn_z = (0.0, 0.0, 0.7071067811865476, 0.7071067811865476)
    urdf = mount(
        URDF,
        (
            Mount("base", "arm", (0.1, 0.2, 0.3), quarter_turn_z),
            Mount("arm", "camera_optical", (0.0, 0.0, 0.05), (0.0, 0.0, 0.0, 1.0)),
        ),
    )
    xyz, rpy = _origin(urdf, "arm")
    assert xyz == [0.1, 0.2, 0.3] and rpy == pytest.approx([0, 0, 1.5707963267948966])
    assert _origin(urdf, "camera_optical")[0] == [0.0, 0.0, 0.05]


@pytest.mark.parametrize(
    "item,message",
    [
        (Mount("arm", "tool", (0, 0, 0), (0, 0, 0, 1)), "moves"),
        (Mount("tool", "arm", (0, 0, 0), (0, 0, 0, 1)), "another link"),
        (Mount("nowhere", "x", (0, 0, 0), (0, 0, 0, 1)), "not a URDF link"),
    ],
)
def test_mount_refuses_what_it_cannot_calibrate(item, message):
    with pytest.raises(ValueError, match=message):
        mount(URDF, (item,))


def test_mounts_belong_to_one_robot(tmp_path):
    path = tmp_path / "installation.yaml"
    path.write_text(
        "robot_type: r\nrobot_id: cell\ntransforms:\n"
        "  - {parent_frame: base, child_frame: arm, translation_m: [0, 0, 1], quaternion_xyzw: [0, 0, 0, 1]}\n"
    )
    assert load_mounts(str(path), robot_type="r", robot_id="cell")[0].translation_m == (
        0,
        0,
        1,
    )
    with pytest.raises(ValueError, match="not r/other"):
        load_mounts(str(path), robot_type="r", robot_id="other")
    with pytest.raises(ValueError, match="finite"):
        Mount("base", "arm", (0, 0, float("nan")), (0, 0, 0, 1))
