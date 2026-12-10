import argparse
from importlib.metadata import version
import json
from pathlib import Path
import signal
import ssl
import sys
import threading

from .client import DaemonClient
from .config import load_instances
from .supervisor import RobotDaemon
from ..core.paths import lia_home
from ..rpc.image_codecs import TRANSPORTS, encoder_backends
from ..rpc.transport import positive


_COLUMNS = {
    "daemon": ("endpoint", "state", "pid", "robots", "running_robots", "clients"),
    "robot": (
        "robot_id",
        "robot_type",
        "state",
        "device_state",
        "controller",
        "pid",
        "exitcode",
        "fault",
    ),
    "client": ("session_id", "source", "robot_id", "has_control"),
    "route": ("client_session", "robot_id"),
}


def _render(value, args):
    if args.output == "json":
        print(json.dumps(value, ensure_ascii=False))
        return
    rows = value if isinstance(value, list) else [value]
    columns = _COLUMNS[args.object]

    def cell(value):
        text = "-" if value is None else str(value)
        text = text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        return text if args.no_trunc or len(text) <= 32 else text[:29] + "..."

    table = [[column.upper() for column in columns]]
    table += [[cell(row.get(column)) for column in columns] for row in rows]
    widths = [max(len(row[index]) for row in table) for index in range(len(columns))]
    for row in table:
        print(
            "  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
        )


def _nonnegative(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return result


def _parser():
    parser = argparse.ArgumentParser(description="Host and manage Lia robot instances")
    endpoint = (
        (lia_home() / "run" / "robotd.sock").as_uri().replace("file://", "unix://", 1)
    )
    parser.add_argument("-e", "--endpoint", default=endpoint)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument(
        "--timeout", type=lambda value: positive(float(value), "timeout")
    )
    parser.add_argument("-o", "--output", choices=("table", "json"), default="table")
    parser.add_argument("--no-trunc", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "-V", "--version", action="version", version=f"robotd {version('lia-robots')}"
    )
    objects = parser.add_subparsers(dest="object", required=True)
    for name, commands in {
        "daemon": ("run", "status", "logs"),
        "robot": ("list", "start", "stop", "status", "logs"),
        "client": ("list",),
        "route": ("list",),
    }.items():
        actions = objects.add_parser(name).add_subparsers(dest="command", required=True)
        for command in commands:
            sub = actions.add_parser(command)
            if command in {"run", "start"}:
                sub.add_argument(
                    "-c", "--config", type=Path, required=command == "start"
                )
                sub.add_argument("--robots")
            if command == "run":
                images = sub.add_mutually_exclusive_group()
                images.add_argument(
                    "--image-transport", choices=TRANSPORTS, default="raw"
                )
                images.add_argument("--image-transports", choices=TRANSPORTS, nargs="+")
                sub.add_argument(
                    "--image-encoder", choices=encoder_backends(), default="x264"
                )
                sub.add_argument("--cert", type=Path)
                sub.add_argument("--key", type=Path)
            if name == "robot" and command in {"stop", "status", "logs"}:
                sub.add_argument("robot_id")
            if name in {"client", "route"}:
                sub.add_argument("--robot", dest="robot_id")
            if command == "logs":
                sub.add_argument("--tail", type=_nonnegative, default=100)
                sub.add_argument("-f", "--follow", action="store_true")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    token = None
    try:
        token = args.token_file.read_text().strip() if args.token_file else None
        if args.verbose:
            print(f"robotd {args.object} {args.command}", file=sys.stderr)
        if args.object == "daemon" and args.command == "run":
            if args.robots and not args.config:
                parser.error("--robots requires --config")
            if bool(args.cert) != bool(args.key):
                parser.error("TLS requires both --cert and --key")
            if (args.cert or args.key) and not args.endpoint.startswith("wss://"):
                parser.error("TLS certificates require a wss:// endpoint")
            if args.endpoint.startswith("wss://") and not args.cert:
                parser.error("wss:// requires --cert and --key")
            context = None
            if args.cert:
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                context.load_cert_chain(args.cert, args.key)
            stopped = threading.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: stopped.set())
            instances = load_instances(args.config, args.robots) if args.config else {}
            with RobotDaemon(
                instances,
                endpoint=args.endpoint,
                ssl_context=context,
                token=token,
                stop_event=stopped,
                image_transport=args.image_transport,
                image_encoder=args.image_encoder,
                image_transports=args.image_transports,
            ) as daemon:
                print(f"robotd ready at {daemon.endpoint}", file=sys.stderr, flush=True)
                stopped.wait()
            return 0
        client = DaemonClient(args.endpoint, token=token, timeout_s=args.timeout or 60)
        if args.command == "logs":
            for line in client.logs(
                getattr(args, "robot_id", None), tail=args.tail, follow=args.follow
            ):
                print(line, flush=True)
            return 0
        if args.command == "start":
            instances = load_instances(args.config, args.robots)
            client.options["timeout_s"] = args.timeout or max(
                60,
                sum(
                    45
                    + (
                        instance.launch.startup_timeout_s
                        + instance.launch.shutdown_timeout_s
                        + 10
                        if instance.launch
                        else 0
                    )
                    for instance in instances.values()
                ),
            )
            client.request(
                "robot.start",
                robots={
                    name: instance.payload() for name, instance in instances.items()
                },
            )
            return 0
        if args.command == "stop":
            client.request("robot.stop", robot_id=args.robot_id)
            return 0
        options = {"robot_id": args.robot_id} if hasattr(args, "robot_id") else {}
        _render(client.request(f"{args.object}.{args.command}", **options), args)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        message = str(error)
        if token:
            message = message.replace(token, "[redacted]")
        print(f"robotd: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
