from types import SimpleNamespace as NS
import zlib

import numpy as np
import pytest

from single_franka.episode_transport import ENCODING, IMAGE_BYTES, decode_page
from single_franka.rtc_rollout import collect_episode


def page(count=1, offset=0, total=1):
    rows = [dict(observations=i, next_observations=i + 1,
                 actions=np.zeros(7, np.float32), source_time=10 + (offset + i) / 20,
                 rewards=float(offset + i == total - 1), masks=float(offset + i != total - 1),
                 dones=offset + i == total - 1, is_hil=False) for i in range(count)]
    return dict(encoding=ENCODING, observations=[{"observation/state": np.zeros(7)} for _ in range(count + 1)],
                transitions=rows, image_blob=zlib.compress(bytes(IMAGE_BYTES * 2 * (count + 1)), 1),
                episode_id="e", offset=offset, total=total, success=True, reward_events=[], encode_s=0.001)


@pytest.mark.parametrize("fault", ["truncated", "checksum", "trailing", "oversized", "index", "bool_index", "metadata", "encoding", "rows"])
def test_corrupt_compact_page_is_rejected(fault):
    payload = page()
    if fault == "truncated":
        payload["image_blob"] = payload["image_blob"][:-1]
    elif fault == "checksum":
        payload["image_blob"] = payload["image_blob"][:-1] + bytes([payload["image_blob"][-1] ^ 1])
    elif fault == "trailing":
        payload["image_blob"] += b"unexpected"
    elif fault == "oversized":
        payload["image_blob"] = zlib.compress(bytes(IMAGE_BYTES * 5))
    elif fault == "index":
        payload["transitions"][0]["observations"] = -1
    elif fault == "bool_index":
        payload["transitions"][0]["observations"] = True
    elif fault == "metadata":
        payload["observations"][0]["observation/image"] = None
    elif fault == "encoding":
        payload["encoding"] = "unknown"
    elif fault == "rows":
        payload["transitions"] *= 33
    with pytest.raises(ValueError):
        decode_page(payload)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("count", [33, 1200])
def test_upload_negotiates_format_and_keeps_episode_semantics(compact, count):
    offsets = []

    def operation(name, fields):
        if name == "rtc_poll":
            return dict(episode_id="e", state="done", count=count, episode_encodings=[ENCODING] if compact else [])
        assert name == "rtc_episode"
        assert fields.get("encoding") == (ENCODING if compact else None)
        offset = fields["offset"]
        offsets.append(offset)
        result = page(min(32 if compact else 8, count - offset), offset, count)
        if not compact:
            result["transitions"] = decode_page(result)
            del result["encoding"]
        return result

    result = collect_episode(NS(_call_operation=operation), "env", None, max_steps=1200)
    assert len(result["transitions"]) == count
    assert offsets == list(range(0, count, 32 if compact else 8))
    assert sum(r["rewards"] for r in result["transitions"]) == 1
    assert sum(r["dones"] for r in result["transitions"]) == 1
    assert all(r["episode_success"] for r in result["transitions"])


def test_encoding_cannot_silently_change_mid_upload():
    def operation(name, fields):
        if name == "rtc_poll":
            return dict(episode_id="e", state="done", count=1, episode_encodings=[ENCODING])
        result = page()
        del result["encoding"]
        return result

    with pytest.raises(ValueError, match="encoding changed"):
        collect_episode(NS(_call_operation=operation), "env", None)
