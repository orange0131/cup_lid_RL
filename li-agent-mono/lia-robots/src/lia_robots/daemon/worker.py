"""Construct and own one embodiment inside its worker process."""

from importlib import import_module
import signal
import logging
import os
import sys

from .server import EmbodimentServer
from .launch import ManagedProcess


def run_worker(
    instance,
    instance_name,
    endpoint,
    heartbeat_s,
    stop,
    ready,
    log_path,
    image_transport="raw",
    image_encoder="x264",
    image_transports=None,
):
    with open(log_path, "a", buffering=1) as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True
    )
    log = logging.getLogger(__name__)
    log.info("worker starting")
    shutdown = False

    def request_shutdown(*_):
        nonlocal shutdown
        shutdown = True

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, request_shutdown)
    control = body = server = launch = None
    try:
        if instance.launch is not None:
            launch = ManagedProcess(
                instance.launch, robot_id=instance_name, log_path=log_path
            )
            launch.start(cancelled=lambda: shutdown or stop.poll())
        if instance.scene_reset:
            from lia_sim.control import SceneControl
            from lia_sim.episode import SceneEpisodes
            from ..core.control import command_guard

            control = SceneControl(dispatch_guard=command_guard).__enter__()
        if instance.robot_type == "lia_mock":
            if instance.config_file or instance.scene_reset:
                raise ValueError(
                    "mock uses constructor overrides, without an instance file or scene hook"
                )
            from ..robots.mock import MockEmbodiment

            body = MockEmbodiment(**instance.overrides)
        else:
            module = import_module(f"lia_robots.robots.{instance.robot_type}")
            options = dict(instance.overrides)
            if control:
                options["setup"] = SceneEpisodes(control)
            body = getattr(module, instance.robot_type)(instance.config_file, **options)
        server = EmbodimentServer(
            body,
            robot_id=instance_name,
            endpoint=endpoint,
            heartbeat_s=heartbeat_s,
            image_transport=image_transport,
            image_encoder=image_encoder,
            image_transports=image_transports,
        ).start()
        log.info("worker ready")
        ready.send({"endpoint": server.endpoint})
        ready.close()
        while not shutdown:
            if stop.poll(0.1):
                try:
                    stop.recv_bytes()
                except EOFError:
                    pass
                break
            if launch is not None:
                returncode = launch.poll()
                if returncode is not None:
                    raise RuntimeError(f"launch exited unexpectedly ({returncode})")
    except BaseException as error:
        log.exception("worker failed")
        try:
            ready.send({"error": f"{type(error).__name__}: {error}"})
        except (OSError, EOFError):
            pass
        raise
    finally:
        try:
            if server is not None:
                server.close()
            elif body is not None:
                body.close()
        finally:
            try:
                if control is not None:
                    control.close()
            finally:
                if launch is not None:
                    launch.close()
                log.info("worker cleanup finished")
