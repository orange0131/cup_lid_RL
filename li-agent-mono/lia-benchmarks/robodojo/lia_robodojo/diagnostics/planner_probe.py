"""Exercise the official X5 CUDA planner, optionally inside Kit without a stage."""

import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument(
    "--under-kit",
    action="store_true",
    help="check Kit's effective dependency versions; this does not create a scene or simulate a task",
)
args = parser.parse_args()
source, output = args.source.resolve(), args.output.resolve()
sys.argv = [sys.argv[0]]  # Keep probe arguments out of Kit's command-line parser.
sys.path[:0] = [str(source), str(source / "XPolicyLab")]

from lia_robodojo.runtime import source_identity
from lia_robodojo.runtime import check_source_profile, verify_installation

identity = source_identity(source)
profile = identity.get("runtime_profile", "official51")
check_source_profile(profile, identity)
verify_installation(profile, source)
app = None
try:
    if args.under_kit:
        import isaacsim
        from isaacsim import SimulationApp

        app = SimulationApp(
            {
                "headless": True,
                "hide_ui": True,
                "create_new_stage": False,
                "limit_cpu_threads": 32,
            },
            experience=str(
                (
                    Path(isaacsim.__file__).parent / "apps/isaacsim.exp.base.python.kit"
                    if profile == "isaac61"
                    else source
                    / "third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit"
                )
            ),
        )
        print("KIT_PLANNER_APP_READY", flush=True)

    import numpy as np
    import torch
    import warp as wp
    import yaml

    from lia_robodojo.assets import robot_configurations
    from lia_robodojo.runtime import source_identity
    from lia_workbench.record.storage import atomic_json
    from env.planner_manager.curobo_planner import CuroboPlanner

    result = {
        "status": "running",
        "scope": "native_cuda_planner_in_kit"
        if args.under_kit
        else "native_cuda_planner_probe",
        "simulated_episodes": 0,
        "create_new_stage_requested": False,
        "source": source_identity(source),
        "robot_configs": robot_configurations(source),
        "runtime": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "nvidia-curobo", "warp-lang")
        },
        "effective_versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "warp": wp.__version__,
        },
    }
    atomic_json(output, result)
    try:
        with (source / "env_cfg/robot/dual_x5.yml").open() as stream:
            robot = yaml.safe_load(stream)["robots"][0]
        with (source / "Assets/Robots/x5/robot_config.yml").open() as stream:
            arm_joints = yaml.safe_load(stream)["arm_joints_name"]
        print(
            "Constructing official X5 single/batch planners and IK with native warmups",
            flush=True,
        )
        planner = CuroboPlanner(
            robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            active_joints_name=arm_joints,
            all_joints=arm_joints,
            dt=0.004,
            yml_path=str(source / "Assets/Robots/x5/curobo.yml"),
            table_height=0.74 - robot["default_root_pos"][2],
        )
        result["warmup"] = "passed"
        atomic_json(output, result)
        joint_state = planner.motion_planner.default_joint_state
        pose = planner.motion_planner.compute_kinematics(
            joint_state
        ).tool_poses.get_link_pose(planner.ee_link)
        target = np.concatenate(
            (
                pose.position.detach().cpu().numpy().reshape(-1),
                pose.quaternion.detach().cpu().numpy().reshape(-1),
            )
        )
        if target.shape != (7,) or not np.isfinite(target).all():
            raise ValueError("X5 CUDA forward kinematics returned invalid pose")
        active = planner.cspace_retract_config[planner._active_to_cspace_idx]
        solution = planner.solve_ik_to_joint(
            active, target.tolist(), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        )
        if (
            solution["status"] != "Success"
            or np.asarray(solution["joint_value"]).shape != (6,)
            or not np.isfinite(solution["joint_value"]).all()
        ):
            raise ValueError(
                f"official X5 IK did not solve the known reachable FK pose: {solution}"
            )
        torch.cuda.synchronize()
        result.update(
            status="passed",
            cuda_device=torch.cuda.get_device_name(),
            fk_pose_wxyz=target.tolist(),
            ik_joint_names=solution["joint_names"],
            ik_joint_values=np.asarray(solution["joint_value"]).tolist(),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        del planner
    except BaseException as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        atomic_json(output, result)
        if app is not None:
            # Isaac 5.1 fast shutdown unconditionally exits 0; preserve a failed
            # probe instead. The OS releases this diagnostic process's GPU context.
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    atomic_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    if app is not None:
        app.close()
except BaseException:
    traceback.print_exc()
    if app is not None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    raise
