import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

tree = ast.parse((Path(__file__).parents[1] / "expo_ft/data/replay_buffer.py").read_text())
method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "sampleable_indices")
scope = {"np": np}
exec(compile(ast.Module(body=[method], type_ignores=[]), "<production ring eligibility>", "exec"), scope)
eligible = scope["sampleable_indices"]


@pytest.mark.parametrize("size,write", [(5, 5), (8, 0), (8, 1), (8, 5), (8, 7)])
def test_windows_follow_chronology_after_ring_wrap(size, write):
    capacity, horizon = 8, 3
    buffer = NS(_size=size, _capacity=capacity, _insert_index=write, _replan_steps=horizon)
    indices = eligible(buffer)
    chronological = [(write + i) % capacity for i in range(size)] if size == capacity else list(range(size))
    assert indices.tolist() == chronological[:-horizon]
    for start in indices:
        position = chronological.index(start)
        window = [(start + offset) % capacity for offset in range(horizon + 1)]
        assert window == chronological[position:position + horizon + 1]


def test_success_and_hil_filter_only_time_valid_starts():
    buffer = NS(_size=8, _capacity=8, _insert_index=5, _replan_steps=3,
                dataset_dict={"is_success": np.array([1, 0, 1, 1, 1, 1, 0, 1], bool),
                              "hil_chunk": np.array([1, 1, 1, 1, 1, 0, 0, 1], bool)})
    assert eligible(buffer, success_only=True).tolist() == [5, 7, 0]
    assert eligible(buffer, hil_only=True).tolist() == [7, 0, 1]
    assert eligible(buffer, success_only=True, hil_only=True).tolist() == [7, 0]
