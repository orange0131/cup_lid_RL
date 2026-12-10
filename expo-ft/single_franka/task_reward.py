"""Keep task reward contracts consistent with saved critic and replay state."""

import json
from pathlib import Path


def bind_task_reward(checkpoint_dir, settings, *, resuming):
    path = Path(checkpoint_dir) / "task_reward.json"
    expected = (
        None if settings is None
        else settings.to_dict() if hasattr(settings, "to_dict") else dict(settings)
    )
    saved = json.loads(path.read_text()) if path.exists() else None
    if resuming and saved != expected:
        raise ValueError(
            "task reward differs from the saved replay; start a new EXPO_RUN_NAME "
            "instead of resuming an incompatible reward version"
        )
    if not resuming:
        path.write_text(json.dumps(expected, indent=2) + "\n")
