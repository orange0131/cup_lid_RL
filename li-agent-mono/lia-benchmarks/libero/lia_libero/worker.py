"""Isaac delivery process; the OpenPI model runs in a separate environment."""

import argparse
import socket
import traceback
from lia_workbench.transport.local import VERSION, receive, send


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--usd", required=True)
    parser.add_argument("--source-xml", required=True)
    parser.add_argument("--initial-state", required=True)
    args = parser.parse_args()
    sock = socket.socket(fileno=args.fd)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    environment = None
    code = 0
    try:
        from lia_sim.libero_isaac.environment import LiberoIsaac

        environment = LiberoIsaac(
            app,
            usd=args.usd,
            source_xml=args.source_xml,
            initial_state=args.initial_state,
        )
        while True:
            request = receive(sock, 3600)
            try:
                if request["version"] != VERSION:
                    raise ValueError("protocol version mismatch")
                method = request["method"]
                if method == "describe":
                    result = environment.describe()
                elif method == "observe":
                    result = environment.observation()
                elif method == "step":
                    result = environment.step(request["parameters"]["action"])
                elif method == "close":
                    final_state = environment.native_state()
                    environment.close()
                    result = {
                        "physical_stop_confirmed": True,
                        "final_native_state": final_state,
                    }
                else:
                    raise ValueError(f"unknown worker operation: {method}")
                send(
                    sock,
                    {"version": VERSION, "id": request["id"], "result": result},
                    120,
                )
                if method == "close":
                    break
            except Exception as error:
                traceback.print_exc()
                send(
                    sock,
                    {
                        "version": VERSION,
                        "id": request["id"],
                        "error": f"{type(error).__name__}: {error}",
                    },
                    120,
                )
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        sock.close()
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
