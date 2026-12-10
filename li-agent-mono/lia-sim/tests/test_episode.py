from types import SimpleNamespace

import pytest

from lia_sim.episode import SceneEpisodes


def test_episodes_reset_the_world_with_the_seed_after_reading_the_clock():
    calls = []
    embodiment = SimpleNamespace(clock=SimpleNamespace(now_ns=lambda: 1_000_000_000))
    control = SimpleNamespace(
        set_seed=lambda value: calls.append(("seed", value)),
        reset_and_wait=lambda **kw: calls.append(("reset", kw)),
    )
    episodes = SceneEpisodes(control)
    episodes(embodiment, SimpleNamespace(setup=None), 42)
    assert calls == [("seed", 42), ("reset", {"clock_before_ns": 1_000_000_000})]
    assert {"seedable", "resettable", "auto_reset"} <= episodes.capabilities
    calls.clear()
    episodes(embodiment, SimpleNamespace(setup=None), None)
    assert calls == [("reset", {"clock_before_ns": 1_000_000_000})]
    calls.clear()
    with pytest.raises(ValueError, match="startup"):
        episodes(embodiment, SimpleNamespace(setup="another_world"), 42)
    assert not calls
