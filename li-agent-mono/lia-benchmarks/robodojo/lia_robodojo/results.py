"""Native result units and layout accounting; no Inspect or simulator dependency."""

import json
import math
from pathlib import Path


def read_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key} in {path}")
            result[key] = value
        return result

    return json.loads(path.read_text(), object_pairs_hook=unique)


def normalize_native(result: dict, expected_ids: list[int]) -> list[dict]:
    count = result.get("eval_time")
    details = result.get("details")
    if (
        type(count) is not int
        or count < 1
        or count != len(expected_ids)
        or not isinstance(details, dict)
        or len(details) != count
    ):
        raise ValueError("native episode count or details do not match the run plan")
    if set(details) != {str(i) for i in range(count)}:
        raise ValueError("native detail indices must be contiguous and unique")
    normalized = []
    for i in range(count):
        detail = details[str(i)]
        layout, success, score = (
            detail.get("layout_id"),
            detail.get("success"),
            detail.get("score"),
        )
        if (
            type(layout) is not int
            or type(success) is not bool
            or type(score) not in (int, float)
        ):
            raise ValueError("native detail layout/success/score types are invalid")
        if not math.isfinite(score) or not 0 <= score <= 1 or (success and score != 1):
            raise ValueError("native detail scores must be 0..1; success must score 1")
        normalized.append(
            {
                "episode": i,
                "layout_id": layout,
                "success": success,
                "score": float(score),
                "score_percent": float(score) * 100,
            }
        )
    observed = [d["layout_id"] for d in normalized]
    if len(set(observed)) != len(observed) or observed != expected_ids:
        raise ValueError("missing, duplicated or reordered native layout episodes")
    for key, expected in (
        ("success_rate", sum(d["success"] for d in normalized) / count),
        ("score", sum(d["score_percent"] for d in normalized) / count),
    ):
        value = result.get(key)
        if (
            type(value) not in (float, int)
            or not math.isfinite(value)
            or not math.isclose(value, expected, abs_tol=1e-8)
        ):
            raise ValueError(
                f"native {key} aggregate has incorrect units or disagrees with details"
            )
    return normalized


def validate_exclusions(
    requested: list[int],
    completed: list[int],
    exclusions: list[dict],
    replacements: list[int],
):
    excluded = [e["layout_id"] for e in exclusions]
    if any(
        type(i) is not int or i < 0
        for i in requested + completed + excluded + replacements
    ):
        raise ValueError("layout accounting requires non-negative integer IDs")
    if any(
        len(set(ids)) != len(ids)
        for ids in (requested, completed, excluded, replacements)
    ) or any(
        e.get("reason") not in ("unstable_layout", "physx_broken_layout")
        for e in exclusions
    ):
        raise ValueError(
            "layout exclusions require unique IDs and an explicit native instability reason"
        )
    if set(excluded) & set(completed) or set(replacements) & set(requested):
        raise ValueError("excluded layouts cannot be scored or reused as replacements")
    if set(requested + replacements) != set(completed + excluded):
        raise ValueError(
            "layout plan, exclusions and completed episodes do not reconcile"
        )
    if len(completed) != len(requested) or len(replacements) != len(excluded):
        raise ValueError(
            "excluded layouts must be replaced to fulfill the requested episode count"
        )
