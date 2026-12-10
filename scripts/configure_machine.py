"""Generate machine paths without changing task timing or hardware limits."""

import argparse
import json
from pathlib import Path
import shlex


def configure(args):
    root = Path(__file__).resolve().parents[1]
    robot = root / "li-agent-mono"
    model = root / "expo-ft"
    templates = robot / "lia-workbench/lia_workbench/experiments/expo-ft"
    output = root / ".local"
    output.mkdir(exist_ok=True)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    initialization = Path(args.initialization).expanduser().resolve()
    client = json.loads((templates / "config.sharpa10000.rl.json").read_text())
    client["policy"]["checkpoint_ref"] = str(checkpoint)
    client["robot_config"] = str(robot / client["robot_config"])
    client["home_file"] = str(robot / client["home_file"])
    gello = json.loads((templates / "gello.sharpa10000.json").read_text())
    gello["repository"] = str(root / "third_party/gello_input")
    gello["gello_config"] = str(templates / "gello.ftb8hjz1.yaml")
    if args.pedal_device:
        gello["pedal_device"] = args.pedal_device
    manus = json.loads((templates / "manus.sharpa10000.json").read_text())
    manus["workspace"] = str(Path(args.glove_workspace).expanduser().resolve())
    manus["calibration_directory"] = str(Path(args.glove_calibration).expanduser().resolve())
    for name, value in (("client.rl.json", client), ("gello.json", gello), ("manus.json", manus)):
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    experts = [str(Path(value).expanduser().resolve()) for value in (args.expert_a, args.expert_b)]
    environment = dict(
        EXPO_ROOT=str(root),
        EXPO_SFT_CHECKPOINT=str(checkpoint),
        EXPO_LOCAL_CHECKPOINT=str(checkpoint),
        EXPO_DATASET=str(initialization),
        EXPO_LOCAL_DATASET=str(initialization),
        EXPO_LOCAL_PYTHON=str(model / ".venv/bin/python"),
        EXPO_EXPERT_DATASETS=json.dumps(experts),
        EXPO_CLIENT_CONFIG=str(output / "client.rl.json"),
        EXPO_GELLO_SETTINGS=str(output / "gello.json"),
        EXPO_MANUS_SETTINGS=str(output / "manus.json"),
        EXPO_LEARNER_HOST=args.learner_host,
    )
    (output / "environment.sh").write_text(
        "\n".join(f"export {key}={shlex.quote(value)}" for key, value in environment.items()) + "\n"
    )
    print(f"Generated {output}/environment.sh and three JSON settings. No device was opened.")
    print("Verify device serials/IP addresses in li-agent-mono/data/robots and gello.ftb8hjz1.yaml.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--initialization", required=True)
    parser.add_argument("--expert-a", required=True)
    parser.add_argument("--expert-b", required=True)
    parser.add_argument("--glove-workspace", default="~/cup-lid-glove/litchi_hardware")
    parser.add_argument("--glove-calibration", default="~/cup-lid-glove/litchi_hardware/calibration/metaglove")
    parser.add_argument("--pedal-device")
    parser.add_argument("--learner-host", default="29")
    configure(parser.parse_args())


if __name__ == "__main__":
    main()
