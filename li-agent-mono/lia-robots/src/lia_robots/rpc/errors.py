from inspect_robots.errors import EmbodimentFault, SafetyAbort

from ..core.lock import DeviceLockedError


class ControlBusyError(SafetyAbort):
    """Another session owns the embodiment, or its previous control is still draining."""


class RemoteError(EmbodimentFault):
    """A remote implementation failed with an exception outside the public contract."""


_ERRORS = {
    cls.__name__: cls
    for cls in (
        ValueError,
        TypeError,
        RuntimeError,
        TimeoutError,
        ConnectionError,
        KeyError,
        EmbodimentFault,
        SafetyAbort,
        DeviceLockedError,
        ControlBusyError,
        RemoteError,
    )
}


def error_value(error):
    return {"type": type(error).__name__, "message": str(error)}


def raise_error(value):
    kind = value["type"]
    raise _ERRORS.get(kind, RemoteError)(
        value["message"] if kind in _ERRORS else f"{kind}: {value['message']}"
    )
