"""Station-local V4 adapter. Keep the upstream freshness and schema checks."""

from dataclasses import replace
import math
import time

# Correction budget per joint, not an extension of the mechanical range.
MAX_CORRECTION_RAD = 0.05


def limit_positions(names, positions, schema):
    if tuple(names) != schema.names or len(positions) != schema.size:
        raise ValueError("Invalid V4 joint schema")
    q = list(positions)
    clipped = []
    for i, (name, value, (lower, upper)) in enumerate(
        zip(names, positions, schema.limits)
    ):
        if not math.isfinite(value):
            raise ValueError(f"{name} non-finite V4 position")
        bound = min(upper, max(lower, value))
        if abs(bound - value) > MAX_CORRECTION_RAD + 1e-12:
            raise ValueError(
                f"{name}={value:.6f} outside [{lower}, {upper}] by more than {MAX_CORRECTION_RAD} rad"
            )
        if value != bound:
            # Keep the corrected value inside the limit even after float32 conversion.
            q[i] = bound + math.copysign(min(1e-6, (upper - lower) / 2), bound - value)
            clipped.append(name)
    return tuple(q), clipped


class LimitedV4:
    def __init__(self, backend, schema, logger):
        self.backend = backend
        self.schema = schema
        self.logger = logger
        self.last_log = {}

    def retarget(self, frame):
        action = self.backend.retarget(frame)
        values, clipped = limit_positions(
            action.features["joint_names"],
            action.features["joint_position"],
            self.schema,
        )
        if not clipped:
            return action
        now = time.monotonic()
        if now - self.last_log.get(frame.side, -math.inf) >= 10:
            self.logger.info(
                f"V4 limited {frame.side.value} joints: {', '.join(clipped)}"
            )
            self.last_log[frame.side] = now
        return replace(action, features={**action.features, "joint_position": values})

    def close(self):
        self.backend.close()


def main():
    import rclpy
    from manus_sharpa_teleop.retarget_node import RetargetNode, SHARPA_WAVE_JOINT_SCHEMA

    rclpy.init()
    node = None
    try:
        node = RetargetNode()
        if (
            node.get_parameter("backend").value != "v4"
            or node.get_parameter("max_output_age_s").value <= 0
        ):
            raise RuntimeError(
                "The RL glove adapter requires V4 and an output age limit"
            )
        node._retargeter = LimitedV4(
            node._retargeter, SHARPA_WAVE_JOINT_SCHEMA, node.get_logger()
        )
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
