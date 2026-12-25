"""Station-specific head RGB gate. No camera or robot control is needed."""

from types import SimpleNamespace
import numpy as np
import pytest
import yaml

from dual import head_camera as head


def rgb(value, encoding="rgb8"):
    image = np.full((400, 640, 3), value, dtype=np.uint8)
    return SimpleNamespace(
        width=640, height=400, step=1920, encoding=encoding, data=image.tobytes()
    )


def observe(check, frame, source, arrival):
    check.observe(
        frame, 1_798_092_000_000_000_000 + round(1e9 * source), round(1e9 * arrival)
    )


def test_ae_settles_and_rechecks_after_gap():
    gate = head.HeadStartup()
    dark, good = rgb(7), rgb(133, "bgr8")
    for i in range(120):
        observe(gate, dark if i < 40 else good, i / 20, i / 20)
        if i < 100:
            assert gate.report is None
    assert gate.report["source_hz"] == 20
    assert gate.report["arrival_hz"] == 20
    assert gate.report["luma"] == 133
    observe(gate, good, 6.6, 6.6)
    assert gate.report is None


@pytest.mark.parametrize(
    "source,arrival,level",
    [
        (30, 30, 7),
        (30, 30, 130),
        (20, 20, 8),
        (20, 20, 245),
        (20, 16, 130),
        (15, 20, 130),
    ],
)
def test_wrong_rate_or_luma_never_passes(source, arrival, level):
    gate = head.HeadStartup()
    frame = rgb(level)
    with pytest.raises(RuntimeError, match="主相机"):
        for i in range(12 * arrival + 2):
            observe(gate, frame, i / source, i / arrival)
            assert gate.report is None


def test_badly_lit_region_and_aliased_30hz_stream():
    image = np.full((400, 640, 3), 7, dtype=np.uint8)
    image[:120] = 205
    frame = rgb(7)
    frame.data = image.tobytes()
    for data, alias in ((frame, False), (rgb(130), True)):
        gate = head.HeadStartup()
        for i in range(140):
            # Two out of every three 30 Hz frames retained: 20 observations/s.
            observe(gate, data, (i * 3 // 2) / 30 if alias else i / 20, i / 20)
            assert gate.report is None


def test_derived_profile_is_local_and_preserves_input(tmp_path, monkeypatch):
    cfg = dict(
        time_domain="global",
        enable_color=True,
        color_width=640,
        color_height=400,
        color_fps=20,
        enable_depth=False,
        enable_frame_sync=False,
        color_exposure=30,
        color_gain=16,
        enable_laser=False,
        enable_ldp=False,
        device_access_mode="ca",
    )
    shared = tmp_path / "shared.yaml"
    shared.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(head, "LOCAL", tmp_path)
    monkeypatch.setenv(head.PROFILE_ENV, str(shared))
    out = head.prepare_profile()
    saved = yaml.safe_load(out.read_text())
    assert shared != out and yaml.safe_load(shared.read_text()) == cfg
    assert saved["enable_depth"] and saved["depth_fps"] == saved["color_fps"] == 20
    assert not saved["enable_frame_sync"] and not saved["enable_laser"]
    assert saved["color_gain"] == saved["color_exposure"] == -1
    assert saved["enable_color_auto_exposure"] and saved["device_access_mode"] == "ca"
    monkeypatch.setenv(head.PROFILE_ENV, str(shared))
    shared.write_text(yaml.safe_dump(dict(cfg, color_fps=30)))
    with pytest.raises(ValueError):
        head.prepare_profile()
