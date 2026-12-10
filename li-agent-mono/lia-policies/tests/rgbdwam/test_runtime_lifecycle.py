import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lia_policies.rgbdwam import runtime


@pytest.fixture
def bundles(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "wuji_runtime", raising=False)
    monkeypatch.setattr(runtime, "_bundle_path", None, raising=False)
    empty_cache = Mock()
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(empty_cache=empty_cache)),
    )
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "wuji_runtime.py").write_text(f"""
import weakref
allocations = []
class Allocation:
    pass
class WujiRuntime:
    def __init__(self, *args, **kwargs):
        self.stats = {{}}
        self.marker = '{name}'
class ObservationContract:
    fail = False
    def __init__(self, *args):
        if self.fail:
            self.allocation = Allocation()
            allocations.append(weakref.ref(self.allocation))
            raise RuntimeError('contract startup failed')
    def reset(self):
        pass
""")
    yield tmp_path / "a", tmp_path / "b", empty_cache
    sys.modules.pop("wuji_runtime", None)


def test_process_reuses_same_bundle_but_rejects_other_frozen_code(bundles):
    first, second, _ = bundles
    model = runtime.BundleRuntime(first)
    assert model.runtime.marker == "a"
    model.close()
    model = runtime.BundleRuntime(first)
    assert model.runtime.marker == "a"
    model.close()
    with pytest.raises(ValueError, match="restart"):
        runtime.BundleRuntime(second)


def test_partial_model_startup_cleans_up_before_following_run(bundles, monkeypatch):
    first, _, empty_cache = bundles
    sys.path.insert(0, str(first))
    import wuji_runtime

    wuji_runtime.ObservationContract.fail = True

    def memory_must_be_released():
        assert all(ref() is None for ref in wuji_runtime.allocations)

    empty_cache.side_effect = memory_must_be_released
    closed = []
    original_close = runtime.BundleRuntime.close

    def close(self):
        closed.append(self)
        return original_close(self)

    monkeypatch.setattr(runtime.BundleRuntime, "close", close)
    with pytest.raises(RuntimeError, match="contract startup failed"):
        runtime.BundleRuntime(first)
    assert len(closed) == 1 and empty_cache.call_count == 1
    assert closed[0].runtime is closed[0].contract is None
    wuji_runtime.ObservationContract.fail = False
    model = runtime.BundleRuntime(first)
    assert model.runtime.marker == "a"
    model.close()
    assert len(closed) == 2 and empty_cache.call_count == 2
