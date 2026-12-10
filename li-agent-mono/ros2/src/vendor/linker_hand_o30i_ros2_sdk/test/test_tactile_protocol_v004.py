import threading
from pathlib import Path

from linker_hand_o30i_ros2_sdk.core.canfd.linker_hand_o30i_control import (
    LinkerHandO30IController,
    MI,
    SensorSI,
    SensorType,
    SENSOR_SWITCH_SETTLE_S,
)


def _sensor_info(description, total_length, rows=10, cols=7):
    info = {
        "name": "thumb",
        "rows": rows,
        "cols": cols,
        "total_length": total_length,
        "dist_desc": description,
    }
    LinkerHandO30IController._apply_sensor_layout(info)
    return info


def test_hop_v004_sensor_offsets_match_public_protocol():
    assert SensorSI.TOTAL_LENGTH == (0x6C, 2)
    assert SensorSI.SELECT == 0x6E
    assert SensorSI.DATA_ROWS == 0x6F
    assert SensorSI.DATA_COLS == 0x70
    assert SensorType.TSSP_JZG == "TSSP_JZG"
    assert SENSOR_SWITCH_SETTLE_S == 0.005


def test_seventy_byte_tactile_matrix_uses_two_canfd_reads():
    assert LinkerHandO30IController._build_sensor_plan(70) == [
        (MI.SENSOR_DATA1, 0, 61),
        (MI.SENSOR_DATA1, 61, 9),
    ]


def test_tssp_jzg_matrix_is_decoded_as_ten_by_seven():
    info = _sensor_info("Fn_U8_70", total_length=70)
    raw = bytes(range(70))
    parsed = LinkerHandO30IController.parse_tactile(raw, info)
    assert parsed["cells"] == list(range(70))
    assert parsed["matrix"][0] == list(range(7))
    assert parsed["matrix"][-1] == list(range(63, 70))
    assert parsed["force"] == {}


def test_force_header_and_matrix_share_one_tactile_payload():
    description = "FnS_U16_1;FtS_U16_1;FdS_U16_1;Rsv_U16_1;Fn_U8_70"
    info = _sensor_info(description, total_length=78)
    header = b"\x34\x12\x78\x56\xbc\x9a\x00\x00"
    parsed = LinkerHandO30IController.parse_tactile(
        header + bytes(range(70)), info
    )
    assert parsed["force"] == {
        "FnS": 0x1234,
        "FtS": 0x5678,
        "FdS": 0x9ABC,
    }
    assert parsed["matrix"][-1] == list(range(63, 70))


def test_response_dispatch_rejects_same_mi_with_wrong_si():
    controller = LinkerHandO30IController.__new__(LinkerHandO30IController)
    controller._rx_id = 0x401
    controller._lock = threading.Lock()
    controller._pending_event = threading.Event()
    controller._pending_resp = None
    controller._pending_mi = MI.SENSOR_CMD
    controller._pending_si = SensorSI.TOTAL_LENGTH[0]
    controller._si_mismatch = None
    controller.strict_si_match = True

    controller._process_response(0x401, bytes([MI.SENSOR_CMD, 0x00, 1, 0xFF]))
    assert not controller._pending_event.is_set()
    assert controller._pending_resp is None
    assert controller._si_mismatch == (MI.SENSOR_CMD, 0x00)

    controller._process_response(
        0x401,
        bytes([MI.SENSOR_CMD, SensorSI.TOTAL_LENGTH[0], 2, 70, 0]),
    )
    assert controller._pending_event.is_set()
    assert controller._pending_resp[-2:] == bytes([70, 0])


def test_ros_node_keeps_motion_read_only_while_enabling_tactile_probe():
    source = (
        Path(__file__).resolve().parents[1]
        / "linker_hand_o30i_ros2_sdk"
        / "linker_hand_o30i.py"
    ).read_text(encoding="utf-8")
    assert "self.declare_parameter('read_only', True)" in source
    assert "probe_sensor=self.is_touch" in source
    assert "threading.Thread(target=self.run_touch" in source
    assert "if self.read_only:" in source
