import json
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    repository = directory.parent.parent
    if directory != repository / ".lia" / "robot-mcp":
        raise SystemExit("Copy this directory to .lia/robot-mcp before configuring.")
    if not (repository / "pixi.toml").is_file():
        raise SystemExit("Expected .lia/robot-mcp inside the repository.")
    path = directory / "agent.json"
    config = json.loads(path.read_text())
    if config["endpoint"] == "unix://@REPO_ROOT@/.lia/run/robotd.sock":
        config["endpoint"] = "unix://" + str(repository / ".lia/run/robotd.sock")
        path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"robotd: {config['endpoint']}")
    print(f"robots: {', '.join(config['robots'])}")


if __name__ == "__main__":
    main()
