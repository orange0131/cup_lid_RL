"""The environment-only RPC lifecycle, independent of the simulator backend."""

from __future__ import annotations

from .contracts import image_digests, native_action
from .protocol import VERSION, RemoteError


class WorkerSession:
    def __init__(self, backend):
        self.backend = backend
        self.request_id = 0
        self.episode = None
        self.step_index = 0
        self.terminal = True
        self.closed = False

    def dispatch(self, request: dict) -> dict:
        request_id = request.get("id")
        try:
            if self.closed:
                raise RemoteError("closed", "worker session is closed", True)
            if (
                request.get("version") != VERSION
                or type(request_id) is not int
                or request_id != self.request_id + 1
            ):
                raise RemoteError(
                    "protocol", "version or request sequence mismatch", True
                )
            self.request_id = request_id
            op, args = request.get("op"), request.get("args", {})
            if not isinstance(args, dict):
                raise RemoteError("protocol", "args must be an object", True)
            if op == "describe":
                result = self.backend.describe()
            elif op == "reset":
                if not self.terminal:
                    raise RemoteError(
                        "ordering",
                        "finish or explicitly abort the active episode before reset",
                    )
                episode = args["episode"]
                if (
                    not isinstance(episode, str)
                    or not episode
                    or episode == self.episode
                ):
                    raise RemoteError(
                        "ordering", "reset requires a fresh non-empty episode id"
                    )
                self.episode = episode
                self.step_index = 0
                result = self.backend.reset(args["layout_id"], args.get("inspect_seed"))
                self.terminal = False
            elif op == "step":
                if (
                    self.terminal
                    or args.get("episode") != self.episode
                    or args.get("step") != self.step_index
                ):
                    raise RemoteError(
                        "ordering",
                        "step requires the active episode and next step index",
                    )
                description = self.backend.describe()
                try:
                    action = native_action(
                        args["action"],
                        description["low"],
                        description["high"],
                        args.get("mode", "joint"),
                    )
                except (ValueError, TypeError) as exc:
                    raise RemoteError("invalid_action", str(exc)) from exc
                result = self.backend.step(action)
                self.step_index += 1
                self.terminal = bool(result["outcome"]["complete"])
            elif op == "abort":
                if args.get("episode") != self.episode:
                    raise RemoteError(
                        "ordering", "abort requires the current episode id"
                    )
                result = self.backend.abort(args.get("reason", "external_cutoff"))
                self.terminal = True
            elif op == "close":
                # Acknowledge before worker finalization: native Kit close()
                # can terminate Python. The client also waits for process exit.
                self.closed = True
                result = {"closed": True}
            else:
                raise RemoteError("protocol", f"unsupported operation {op!r}", True)
            if op in ("reset", "step"):
                result["image_sha256"] = image_digests(result["observation"]["images"])
            return {"version": VERSION, "id": request_id, "ok": True, "result": result}
        except RemoteError as exc:
            error = exc
        except (KeyError, TypeError, ValueError) as exc:
            # A backend may have committed an action before raising: never retry it.
            error = RemoteError("infrastructure", f"{type(exc).__name__}: {exc}", True)
        except Exception as exc:
            code = (
                "physx_broken_layout"
                if type(exc).__name__ == "PhysXBrokenError"
                else "unstable_layout"
                if type(exc).__name__ == "UnStableError"
                or str(exc).startswith("unstable_layout:")
                else "infrastructure"
            )
            error = RemoteError(code, f"{type(exc).__name__}: {exc}", True)
        if error.fatal:
            self.closed = True
        return {
            "version": VERSION,
            "id": request_id,
            "ok": False,
            "error": {"code": error.code, "message": str(error), "fatal": error.fatal},
        }
