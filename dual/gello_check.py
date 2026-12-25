"""Read-only check. No ROS, follower, hand, pedal or torque control."""

import argparse
import time

from .inputs import dependencies
from .gello import SIDES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=30)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    reader, cfg, _ = dependencies()
    leaders = reader(cfg)
    try:
        leaders.sample(arm=True)
        start = time.monotonic()
        initial = {s: leaders.snapshot(s).frames for s in SIDES}
        while time.monotonic() - start < args.seconds:
            leaders.sample()
            time.sleep(1 / 30)
        leaders.report()
        elapsed = time.monotonic() - start
        for side in SIDES:
            state = leaders.snapshot(side)
            hz = (state.frames - initial[side]) / elapsed
            if not hz or state.max_gap > cfg.stale_timeout:
                raise RuntimeError(
                    f"{side}: GELLO read gap exceeded the configured limit"
                )
            print(f"{side}: {hz:.2f} Hz over {elapsed:.2f} s")
    finally:
        leaders.close()


if __name__ == "__main__":
    main()
