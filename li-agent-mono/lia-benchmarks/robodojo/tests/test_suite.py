import copy
import importlib.util

import pytest

from lia_robodojo.suite import aggregate_cells, protocol


def fixture_runs(specification):
    return [
        {
            "task": job["task"],
            "benchmark_seed": job["benchmark_seed"],
            "suite_id": "synthetic-protocol",
            "model_reference": "synthetic-v1",
            "source": {"synthetic": True},
            "synthetic": True,
            "bridge": {"synthetic": True},
            "runtime": {"synthetic": True},
            "episodes": [
                {
                    "success": False,
                    "score": 0.6 if job["task"].endswith("_random") else 0.2,
                }
                for _ in range(job["episodes"])
            ],
        }
        for job in specification["jobs"]
    ]


def test_complete_protocol_matches_pinned_official_summary_statistics(upstream):
    specification = protocol(upstream)
    assert len(specification["jobs"]) == 162 and specification["episodes"] == 6300
    assert len(specification["cells"]) == 126
    rows = fixture_runs(specification)
    result = aggregate_cells(specification, rows)
    assert (
        result["scope"] == "synthetic_protocol_fixture"
    )  # These are not rollout scores.
    spec = importlib.util.spec_from_file_location(
        "official_summary", upstream / "scripts/internal/summarize_result.py"
    )
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    for cell in result["cells"]:
        episodes = [
            e
            for row in rows
            if row["task"] in cell["configs"]
            and row["benchmark_seed"] == cell["benchmark_seed"]
            for e in row["episodes"]
        ]
        count, sr_percent, score_percent = official.stats(
            [(e["success"], e["score"]) for e in episodes]
        )
        assert count == 50 and cell["score"] == pytest.approx(score_percent / 100)
        assert cell["success_rate"] == sr_percent / 100
    paired = next(c for c in result["cells"] if c["task"] == "stack_bowls")
    assert paired["score"] == pytest.approx(0.4)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda rows: rows.pop(),
        lambda rows: rows.append(copy.deepcopy(rows[0])),
        lambda rows: rows[0]["episodes"].pop(),
        lambda rows: rows[0].update(model_reference="synthetic-v2"),
        lambda rows: rows[0].update(suite_id="another-suite"),
        lambda rows: rows[0].update(source={"different": True}),
        lambda rows: rows[0].update(bridge={"different": True}),
        lambda rows: rows[0].update(runtime={"different": True}),
        lambda rows: rows[0].update(synthetic=False),
        lambda rows: rows[0]["episodes"][0].update(score=37.5),
    ],
)
def test_suite_rejects_partial_counts_duplicates_mixed_identity_and_units(
    upstream, mutation
):
    specification = protocol(upstream)
    rows = fixture_runs(specification)
    mutation(rows)
    with pytest.raises(ValueError):
        aggregate_cells(specification, rows)
