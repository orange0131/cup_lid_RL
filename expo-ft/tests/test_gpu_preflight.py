import pytest

from single_franka.gpu_preflight import check_gpus


OUTPUT = """0, GPU-bad, 1, 86, Yes, None
1, GPU-ok, 0, 0, No, None
2, GPU-other, 0, 0, No, Reset
3, GPU-no-ecc, [N/A], [N/A], [N/A], N/A
4, GPU-repaired, 0, 2, No, None
"""


def test_only_selected_healthy_devices_are_checked():
    check_gpus("1,GPU-no-ecc,4", OUTPUT)


@pytest.mark.parametrize("selection", ["0", "GPU-bad", "2"])
def test_unhealthy_selected_device_stops_startup(selection):
    with pytest.raises(RuntimeError, match="health check failed"):
        check_gpus(selection, OUTPUT)


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="identify"):
        check_gpus("5", OUTPUT)


def test_query_excludes_unselected_devices_and_has_a_timeout(monkeypatch):
    from single_franka import gpu_preflight

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,4")

    def query(command, **kwargs):
        assert "--id=1,4" in command
        assert kwargs == dict(text=True, timeout=20)
        return OUTPUT

    monkeypatch.setattr(gpu_preflight.subprocess, "check_output", query)
    gpu_preflight.main()


def test_unresponsive_driver_stops_startup(monkeypatch):
    from single_franka import gpu_preflight

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4,5,6")

    def query(*args, **kwargs):
        raise gpu_preflight.subprocess.TimeoutExpired("nvidia-smi", 20)

    monkeypatch.setattr(gpu_preflight.subprocess, "check_output", query)
    with pytest.raises(RuntimeError, match="device/driver state is unconfirmed"):
        gpu_preflight.main()
