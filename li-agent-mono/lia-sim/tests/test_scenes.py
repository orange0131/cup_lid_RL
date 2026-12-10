from dataclasses import asdict
import subprocess
import sys

import pytest

from lia_sim.scenes import available_scenes, load_scene_config


def test_scenes_are_independent_of_robot_assembly():
    assert {"empty", "lemon_tabletop", "cube_tabletop"} <= set(available_scenes())
    assert not load_scene_config("empty").entities
    scene = load_scene_config("cube_tabletop")
    assert [entity.name for entity in scene.entities] == ["table", "cube"]
    assert "robot" not in asdict(scene)


def test_external_scene_composes_arbitrary_objects(tmp_path):
    scene_file = tmp_path / "scene.yaml"
    scene_file.write_text(
        "name: other\nentities:\n  - name: first\n    size: [0.1, 0.2, 0.3]\n  - name: second\n    dynamic: true\n"
    )
    scene = load_scene_config(scene_file)
    assert scene.name == "other" and len(scene.entities) == 2
    assert scene.entities[0].size == [0.1, 0.2, 0.3]
    assert scene.entities[1].dynamic
    scene_file.write_text("name: other\nrobot: franka\n")
    with pytest.raises(ValueError, match="robot"):
        load_scene_config(scene_file)


def test_scene_discovery_imports_no_robot_ros_or_isaac():
    code = "from lia_sim.__main__ import main; import sys; main(['--list-scenes']); assert not any(n.startswith(('lia_robots', 'isaacsim', 'rclpy')) for n in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "empty" in result.stdout
