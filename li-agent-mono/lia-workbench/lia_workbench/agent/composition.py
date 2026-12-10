"""Default infrastructure wiring for the independent robot application."""

from contextlib import ExitStack

from .admission import AdmissionStore
from .recording import EventRecorder
from .application import RobotApplication
from .control import ControlProcess
from .monitor.projection import Monitor
from .monitor.archive import recover


class RobotdCatalog:
    def __init__(self, config):
        self.config = config

    def list(self):
        from .robots import list_robots

        return list_robots(self.config)

    def describe(self, robot_id):
        from .robots import connect

        adapter = connect(self.config, robot_id)
        try:
            return adapter.describe()
        finally:
            adapter.close()


def create_application(config):
    with ExitStack() as cleanup:
        admissions = AdmissionStore(config.root / "control.sqlite")
        cleanup.callback(admissions.close)
        recording = EventRecorder(config.root, "lia-calls")
        cleanup.callback(recording.close)
        monitor = Monitor(
            lambda name: EventRecorder(config.root, name),
            recovered=recover(config.root),
        )
        cleanup.callback(monitor.close)
        application = RobotApplication(
            config,
            admissions=admissions,
            recording=recording,
            control_factory=ControlProcess,
            catalog=RobotdCatalog(config),
            monitor=monitor,
        )
        cleanup.pop_all()
        return application
