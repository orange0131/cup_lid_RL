from pathlib import Path
import sys
import threading
import traceback

import numpy as np


_bundle_path = None
_bundle_lock = threading.Lock()


class BundleRuntime:
    def __init__(
        self,
        bundle,
        *,
        device="cuda:0",
        steps=10,
        seed=42,
        on_processed=None,
        on_inputs=None,
    ):
        global _bundle_path
        bundle = Path(bundle).resolve()
        with _bundle_lock:
            loaded = sys.modules.get("wuji_runtime")
            selected = _bundle_path or (
                Path(loaded.__file__).resolve().parent if loaded else None
            )
            if selected is not None and selected != bundle:
                raise ValueError(
                    "restart the process before selecting a different frozen model bundle"
                )
            _bundle_path = bundle
            if str(bundle) not in sys.path:
                sys.path.insert(0, str(bundle))
            from wuji_runtime import WujiRuntime, ObservationContract
        self.runtime = self.contract = None
        try:
            self.runtime = WujiRuntime(bundle, device=device, verify=False)
            self.contract = ObservationContract(self.runtime.stats)
            self.steps, self.seed = steps, seed
            self._on_processed, self._on_inputs = on_processed, on_inputs
            self.reset()
        except BaseException as error:
            pending, seen = [error], set()
            while pending:
                failure = pending.pop()
                if id(failure) in seen:
                    continue
                seen.add(id(failure))
                traceback.clear_frames(failure.__traceback__)
                pending.extend(
                    item
                    for item in (failure.__cause__, failure.__context__)
                    if item is not None
                )
            self.close()
            raise

    def reset(self):
        self.contract.reset()
        self._last_index = None
        self._instruction = None

    def update(self, observation):
        from wuji_runtime import depth_to_mm

        index = observation.extra["frame_index"]
        time_s = observation.state_time
        if index != (0 if self._last_index is None else self._last_index + 1):
            raise ValueError("expected consecutive execution steps starting at zero")
        image_time = observation.image_times["head"]
        if not np.isfinite(time_s) or not np.isfinite(image_time):
            raise ValueError("observation timestamps must be finite")
        if observation.instruction not in self.runtime.texts:
            raise ValueError("instruction has no bundled text embedding")
        rgb = np.asarray(observation.images["head"])
        depth = depth_to_mm(observation.extra["depth_m"], "m")
        self.contract.update(rgb, depth, observation.state["joint_position"], index)
        self._instruction = observation.instruction
        self._last_index = index
        if self._on_processed:
            self._on_processed({"frame_index": index, "depth_mm": depth})

    def predict(self):
        inputs = self.contract.inputs()
        if self._on_inputs:
            self._on_inputs(
                {
                    "frame_index": self._last_index,
                    "instruction": self._instruction,
                    "inputs": {
                        key: value.numpy().copy() for key, value in inputs.items()
                    },
                }
            )
        return self.runtime.predict(
            inputs, self._instruction, steps=self.steps, seed=self.seed
        )

    def close(self):
        import gc
        import torch

        self.runtime = self.contract = None
        gc.collect()
        torch.cuda.empty_cache()
        return {"resource": "rgbdwam_model", "released": True}
