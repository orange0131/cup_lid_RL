import os
from pathlib import Path


def lia_home() -> Path:
    return Path(os.environ.get("LIA_HOME") or "~/.lia").expanduser().resolve()
