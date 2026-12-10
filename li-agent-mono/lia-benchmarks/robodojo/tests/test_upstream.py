import ast
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from lia_robodojo.benchmark import inventory, layouts, resolve_native


def test_all_official_configurations_overrides_and_protocol(upstream):
    report = inventory(upstream)
    assert report["counts"]["runnable"] == 54
    assert report["full_suite_episodes"] == 6300 and report["episodes_per_seed"] == 2100
    assert report["paired_cells"] == 126
    assert report["dimensions"] == {
        "generalization": 24,
        "memory": 6,
        "precision": 8,
        "long-horizon": 8,
        "open": 8,
    }
    assert all(t["joint_supported"] and not t["ee_supported"] for t in report["tasks"])
    by_name = {t["name"]: t for t in report["tasks"]}
    support = {t["name"] for t in report["tasks"] if len(t["robots"]) == 3}
    assert support == {"imitate_sorting_sequence", "make_kong", "play_tic_tac_toe"}
    assert by_name["stack_bowls"]["episodes_per_seed"] == 25
    assert by_name["stack_bowls_random"]["episodes_per_seed"] == 25
    assert by_name["general_pickup"]["episodes_per_seed"] == 50
    assert by_name["stack_bowls"]["partial_score"]
    normal = resolve_native(upstream, "stack_bowls")
    assert normal.sim.physx.enable_stabilization
    assert normal.sim.dt == 0.004 and normal.sim.decimation == 1
    assert 1 / (normal.sim.dt * normal.eval_cfg.observation.collect_freq) == 10
    special = resolve_native(upstream, "store_laptop_and_headphones")
    assert special.sim.render_interval == 5
    assert all(not r.enabled_self_collisions for r in special.robot.robots)
    conveyor = resolve_native(upstream, "pick_from_conveyor_by_image")
    import yaml

    assert dict(conveyor.scene) == yaml.safe_load(
        (upstream / "env_cfg/scene/conveyor.yml").read_text()
    )


def test_layout_ids_are_sorted_enumeration_not_filename_suffix_or_inspect_hash(
    tmp_path,
):
    directory = tmp_path / "Assets/Eval_Layout/RoboDojo/arx_x5/1"
    directory.mkdir(parents=True)
    for i in (40, 2, 7):
        (directory / f"stack_bowls_{i}.json").write_text(json.dumps({"fixture": i}))
    (directory / "stack_bowls_random_0.json").write_text("{}")
    result = layouts(tmp_path, "stack_bowls", 1)
    assert [v["layout_id"] for v in result] == [0, 1, 2]
    assert [v["filename"] for v in result] == [
        "stack_bowls_2.json",
        "stack_bowls_7.json",
        "stack_bowls_40.json",
    ]
    assert len({v["sha256"] for v in result}) == 3


def test_environment_bootstrap_seed_is_distinct_from_benchmark_seed(upstream):
    # BaseEnv consumes sim.seed at construction, before saved-layout reset.
    # Official main.py initializes each environment with zero, independently
    # of the seed selecting the benchmark layout directory.
    for seed in (0, 1, 2):
        config = resolve_native(upstream, "stack_bowls", seed)
        assert list(config.sim.seed) == [0]
        assert config.eval_cfg.seed == seed


def patched_eval(upstream, tmp_path):
    destination = tmp_path / "src/eval_client"
    destination.mkdir(parents=True)
    source = (upstream / "src/eval_client/eval_env.py").read_text()
    (destination / "eval_env.py").write_text(source)
    patch = (
        Path(__file__).resolve().parents[3]
        / "data/benchmarks/robodojo/environment-only.patch"
    )
    subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True)
    return source, (destination / "eval_env.py").read_text()


def test_extension_preserves_native_actions_interpolation_and_done_call_schedule(
    upstream, tmp_path
):
    original, patched = patched_eval(upstream, tmp_path)

    def methods(text):
        return {
            n.name: n
            for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.FunctionDef)
        }

    a, b = methods(original), methods(patched)
    for name in (
        "take_action",
        "take_action_batch",
        "process_control_info",
        "step",
        "validate_action_dict",
    ):
        assert ast.dump(a[name], include_attributes=False) == ast.dump(
            b[name], include_attributes=False
        )
    for name in ("is_episode_end", "get_obs_batch", "reset"):
        for call in ("get_reward", "get_score", "is_episode_end", "step", "sim_step"):
            calls = lambda tree: sum(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == call
                for n in ast.walk(tree)
            )
            assert calls(a[name]) == calls(b[name]), (name, call)


def test_actual_native_interpolation_enqueues_both_arms_in_one_control_sequence(
    upstream, tmp_path
):
    """Execute the preserved upstream methods on a physics-free control sink."""
    from copy import deepcopy
    from types import SimpleNamespace as NS

    original, _ = patched_eval(upstream, tmp_path)
    methods = {
        n.name: n
        for n in ast.walk(ast.parse(original))
        if isinstance(n, ast.FunctionDef)
    }
    names = (
        "get_action_type",
        "validate_action_dict",
        "take_action",
        "take_action_batch",
        "process_control_info",
    )
    body = [methods[n] for n in names]
    klass = ast.ClassDef(
        name="NativeMethods", bases=[], keywords=[], body=body, decorator_list=[]
    )
    namespace = {"np": np, "deepcopy": deepcopy}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])),
            "official-action-methods",
            "exec",
        ),
        namespace,
    )
    env = namespace["NativeMethods"]()
    robots = [
        NS(
            type="target",
            arm_name=f"{side}_arm",
            gripper_name=f"{side}_gripper",
            ee_type="gripper",
            gripper_scale=[-0.01, 0.044],
            gripper_move={"sign": 1, "mimic": ["joint8", 1, 0]},
        )
        for side in ("left", "right")
    ]
    controls, physics = [], []

    def push(indices, sequences):
        assert indices == [0]
        controls.extend(sequences[0])

    def step(env_idx_list):
        physics.append(controls[len(physics)])

    env.robot_manager = NS(
        robot_list=robots,
        process_name=lambda name: name.replace("gripper", "ee") + "_joint_state",
        get_joint=lambda robot, env_idx_list: {0: np.zeros(6)},
        get_end_effector_real_val=lambda robot, env_idx_list: {0: [0.0]},
        control_manager=NS(push=push),
    )
    env.obs_manager = NS(collect_interval=10)
    env.robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
    env.physx_monitor_enabled = False
    env.take_action_cnt, env.end_flag, env.step_lim = [0], [False], 800
    env.num_envs = 1
    env.have_empty = lambda indices: len(physics) == len(controls)
    env.step = step
    reward_calls, done_calls = [], []
    env.reward_manager = NS(step=lambda env_idx_list: reward_calls.append(env_idx_list))
    env.is_episode_end = lambda: done_calls.append(True)
    env.take_action(
        {
            "left_arm_joint_state": [0.9] * 6,
            "right_arm_joint_state": [-0.9] * 6,
            "left_ee_joint_state": [0.2],
            "right_ee_joint_state": [0.8],
        }
    )
    assert env.take_action_cnt == [1] and len(physics) == 10
    assert len(reward_calls) == 1 and len(done_calls) == 1
    assert all(
        {
            "left_arm_joint_state",
            "right_arm_joint_state",
            "left_ee_joint_state",
            "right_ee_joint_state",
        }
        <= c.keys()
        for c in physics
    )
    assert physics[0]["left_arm_joint_state"]["position"] == pytest.approx([0.1] * 6)
    assert physics[0]["right_arm_joint_state"]["position"] == pytest.approx([-0.1] * 6)
    assert physics[7]["left_arm_joint_state"]["position"] == pytest.approx([0.8] * 6)
    assert physics[8]["left_arm_joint_state"]["position"] == pytest.approx([0.9] * 6)
    assert physics[9]["right_arm_joint_state"]["position"] == pytest.approx([-0.9] * 6)
    assert physics[-1]["left_ee_joint_state"]["position"][0] == pytest.approx(
        -0.01 + 0.2 * 0.054
    )
    assert physics[-1]["right_ee_joint_state"]["position"][0] == pytest.approx(
        -0.01 + 0.8 * 0.054
    )
