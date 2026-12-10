from pathlib import Path
import sys

import pytest

from lia_robodojo.configuration import RunConfig
from lia_robodojo.runner import run


@pytest.fixture(scope="session")
def synthetic_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-robodojo")
    return run(
        RunConfig(
            synthetic=True,
            worker_python=sys.executable,
            layout_ids=(2, 7),
            output_root=str(root),
            run_id="synthetic-contract",
            timeout_s=10,
        ),
        chunk_size=2,
    )


@pytest.fixture(scope="session")
def upstream():
    root = Path(__file__).resolve().parents[3] / "third_party/robodojo"
    assert (root / "env_cfg/arx_x5.yml").is_file(), (
        "initialize the pinned RoboDojo submodule for the CPU gate"
    )
    return root
