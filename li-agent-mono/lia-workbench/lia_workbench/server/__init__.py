__all__ = ["WorkbenchServer"]


def __getattr__(name):
    if name == "WorkbenchServer":
        from .http import WorkbenchServer

        return WorkbenchServer
    raise AttributeError(name)
