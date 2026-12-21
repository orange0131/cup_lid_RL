"""One writer. Overridden motion invalidates the entire pending RTC generation."""

import numpy as np


class Handoff:
    def __init__(self, inputs):
        self.inputs = inputs
        self.epoch = 0

    def choose(self, stream, now, previous, measured):
        old = self.inputs.mode
        override = self.inputs.tick(previous, measured, now)
        if override is None:
            return stream.sample(now)
        if old == "policy":
            self.epoch += 1
        # The old policy queue must never be replayed after a correction.
        stream._install(np.repeat(override[None], 50, axis=0), now, 0)
        return override

    def resume(self, epoch):
        if self.inputs.mode == "resume" and epoch == self.epoch:
            self.inputs.mode = "policy"
            return True
        return False

    def accepts(self, epoch):
        return self.inputs.mode == "policy" and self.epoch == epoch
