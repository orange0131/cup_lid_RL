"""Check the removed native cloth constructor; this never simulates a task."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
output = args.output.resolve()
sys.argv = [sys.argv[0]]
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "hide_ui": True,
        "create_new_stage": False,
        "limit_cpu_threads": 32,
    }
)
try:
    from isaacsim.core.prims import SingleClothPrim

    try:
        SingleClothPrim(prim_path="/World/cloth_capability_probe")
    except NotImplementedError as error:
        result = {
            "scope": "native_cloth_constructor_capability",
            "isaacsim": importlib.metadata.version("isaacsim"),
            "simulated_episodes": 0,
            "cloth_supported": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    else:
        raise RuntimeError(
            "cloth constructor did not reject; this SDK needs a separate physics validation"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
app.close()
