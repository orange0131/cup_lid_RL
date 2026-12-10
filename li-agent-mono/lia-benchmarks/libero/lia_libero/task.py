"""LIBERO On task predicate and measured release/stability acceptance."""

import numpy as np


def on_goal(state):
    bowl, plate = state["object_positions"][0], state["object_positions"][3]
    return bool(
        plate[2] <= bowl[2]
        and np.linalg.norm(bowl[:2] - plate[:2]) < 0.03
        and np.linalg.norm(state["bowl_plate_contact_force"]) > 1e-6
    )


class ReleasedOn:
    def __init__(self):
        self.since = None
        self.success = False
        self.last_time = None

    def evaluate(self, state):
        time = float(state["time_s"])
        if self.last_time is not None and time < self.last_time:
            raise ValueError("task evidence clock moved backwards")
        self.last_time = time
        goal = on_goal(state)
        released = bool(np.min(np.abs(state["q"][7:])) > 0.025)
        clear = bool(
            np.linalg.norm(state["libero_state"][:3] - state["object_positions"][0])
            > 0.08
        )
        if goal and released and clear:
            if self.since is None:
                self.since = time
        else:
            self.since = None
        duration = 0.0 if self.since is None else time - self.since
        self.success = duration >= 0.5 - 1e-9
        return {
            "time_s": time,
            "original_on": goal,
            "released": released,
            "eef_clear": clear,
            "stable_duration_s": duration,
            "task_success": self.success,
        }
