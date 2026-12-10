"""Local console and one-shot experiment command."""

import argparse
import json
import os
from pathlib import Path
import signal
import time
import webbrowser


def main(argv=None):
    parser = argparse.ArgumentParser(prog="workbench")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("mcp", "up"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
    for name in ("inspect", "review"):
        command = commands.add_parser(name)
        command.add_argument("directory", type=Path)
        command.add_argument("--json", action="store_true")
        if name == "review":
            command.add_argument("--partial", action="store_true")
            command.add_argument("--videos", action="store_true")
        else:
            command.add_argument("--events", action="store_true")
            command.add_argument("--event")
            command.add_argument("--stage")
            command.add_argument("--offset", type=int, default=0)
            command.add_argument("--limit", type=int, default=50)
    for name in ("serve", "run"):
        command = commands.add_parser(name)
        command.add_argument(
            "experiment",
            nargs="?" if name == "serve" else None,
            help="packaged experiment, module, or Python file",
        )
        command.add_argument(
            "--root",
            type=Path,
            default=Path(os.environ.get("LIA_HOME", "~/.lia")).expanduser() / "runs",
        )
        command.add_argument(
            "--param", action="append", default=[], metavar="KEY=VALUE"
        )
        command.add_argument("--project", default="experiments")
        command.add_argument("--name")
        command.add_argument("--stop-timeout", type=float, default=5)
        command.add_argument("--no-review", action="store_true")
        command.add_argument("--videos", action="store_true")
        if name == "serve":
            command.add_argument("--port", type=int, default=8080)
            command.add_argument("--open", action="store_true")
            command.add_argument(
                "--web-dir",
                type=Path,
                help="serve a frontend directory alongside the HTTP API",
            )
    args = parser.parse_args(argv)
    if args.command in ("mcp", "up"):
        from .agent.config import AgentConfig
        from .agent.environment import serve

        return serve(AgentConfig.load(args.config), compose=args.command == "up")
    if args.command in ("inspect", "review"):
        from .review import build_review, read_events

        try:
            if args.command == "review":
                value = build_review(
                    args.directory, partial=args.partial, videos=args.videos
                )
            elif args.events:
                value = read_events(
                    args.directory,
                    offset=args.offset,
                    limit=args.limit,
                    event=args.event,
                    stage=args.stage,
                )
            else:
                value = json.loads(
                    (args.directory / "review" / "summary.json").read_text()
                )
            if args.json or "items" in value:
                print(json.dumps(value, ensure_ascii=False))
            else:
                print(value["name"])
                print(" | ".join(f"{k}: {v}" for k, v in value["outcomes"].items()))
                print(
                    f"Records: {value['counts'].get('records', 0)}; steps: {value['counts'].get('steps', 0)}; stages/operations: {len(value['stages'])}"
                )
                print(f"Review: {args.directory / 'review'}")
            return 0
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"workbench: {error}\n")
    if args.command == "serve" and args.open and args.web_dir is None:
        parser.error("--open requires --web-dir")
    config = {}
    for entry in args.param:
        key, separator, value = entry.partition("=")
        if not separator or not key:
            parser.error("--param must be KEY=VALUE")
        try:
            config[key] = json.loads(value)
        except ValueError:
            config[key] = value
    interrupted = False
    review = False if args.no_review else {"videos": args.videos}

    def stop_signal(*_):
        nonlocal interrupted
        interrupted = True

    previous = {
        sig: signal.signal(sig, stop_signal) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        if args.command == "serve":
            from .server import WorkbenchServer

            with WorkbenchServer(
                args.root,
                experiment=args.experiment,
                config=config,
                project=args.project,
                name=args.name,
                port=args.port,
                stop_timeout=args.stop_timeout,
                web_dir=args.web_dir,
                review=review,
            ) as server:
                print(f"Workbench: {server.url}", flush=True)
                if args.open:
                    webbrowser.open(server.url)
                while not interrupted:
                    time.sleep(0.1)
            return 0
        from .execution import Execution

        execution = Execution(
            args.root,
            args.experiment,
            config=config,
            project=args.project,
            name=args.name,
            stop_timeout=args.stop_timeout,
            review=review,
        )
        try:
            execution.setup()
            while True:
                status = execution.status()
                if interrupted:
                    execution.stop()
                elif status["phase"] == "ready":
                    execution.start()
                if status["phase"] in ("finished", "failed", "cancelled", "lost"):
                    print(json.dumps(status, ensure_ascii=False), flush=True)
                    return (
                        0
                        if status["phase"] == "finished"
                        else 130
                        if status["phase"] == "cancelled"
                        else 1
                    )
                time.sleep(0.05)
        finally:
            execution.close()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
