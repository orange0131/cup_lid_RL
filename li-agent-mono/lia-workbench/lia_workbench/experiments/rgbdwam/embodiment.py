"""Binary hand feedback and model inputs for the Wuji WAM experiment."""

from dataclasses import replace

import numpy as np
from inspect_robots.spaces import ActionSemantics, Box, StateField, StateSpec


class ExperimentCancelled(Exception):
    pass


class HandFeedback:
    def __init__(self, arms, hands, flexion, thresholds):
        self.arms, self.hands, self.flexion, self.thresholds = (
            arms,
            hands,
            flexion,
            thresholds,
        )
        self.reset()

    def reset(self):
        self.values = [None, None]

    def __call__(self, positions):
        q = np.asarray(positions)
        if q.shape != (54,) or not np.isfinite(q).all():
            raise ValueError("expected finite measured 54D Wuji state")
        for side, hand in enumerate(self.hands):
            score = q[hand[self.flexion[side]]].mean()
            opened, grasped = self.thresholds[side]
            if score <= opened:
                self.values[side] = 0
            elif score >= grasped:
                self.values[side] = 1
            elif self.values[side] is None:
                raise ValueError(
                    "initial hand posture is ambiguous under binary hysteresis"
                )
        return np.concatenate(
            (q[self.arms[0]], [self.values[0]], q[self.arms[1]], [self.values[1]])
        )


class BinaryWuji:
    def __init__(self, body, *, hand_names, thresholds, presets):
        self.body, self.model = body, body.model
        names = tuple(body.info.action_space.semantics.dim_labels)
        chains = {chain.name: chain for chain in body.model.chains}
        arms = tuple(chains[side + "_arm"].joints for side in ("left", "right"))
        expected = (*arms[0], *arms[1], *hand_names[0], *hand_names[1])
        if len(names) != 54 or len(set(expected)) != 54 or set(names) != set(expected):
            raise ValueError(
                "binary Wuji view requires two 7D arms and two named 20D hands"
            )
        self.arms = tuple(np.array([names.index(n) for n in arm]) for arm in arms)
        self.hands = tuple(
            np.array([names.index(n) for n in hand]) for hand in hand_names
        )
        self.flexion = tuple(
            np.array([i for i, name in enumerate(hand) if not name.endswith("_abd")])
            for hand in hand_names
        )
        self.thresholds = np.asarray(thresholds, dtype=float)
        if (
            self.thresholds.shape != (2, 2)
            or not np.isfinite(self.thresholds).all()
            or np.any(self.thresholds[:, 0] >= self.thresholds[:, 1])
        ):
            raise ValueError("each hand needs ordered finite open/grasp thresholds")
        self.presets = np.array(
            [
                [presets[side][state] for state in ("open", "grasp")]
                for side in ("left", "right")
            ],
            dtype=float,
        )
        low, high = (
            np.broadcast_to(bound, (54,))
            for bound in (body.info.action_space.low, body.info.action_space.high)
        )
        if self.presets.shape != (2, 2, 20) or not np.isfinite(self.presets).all():
            raise ValueError(
                "presets must provide finite 20D open/grasp positions for each hand"
            )
        for side, hand in enumerate(self.hands):
            if np.any(self.presets[side] < low[hand]) or np.any(
                self.presets[side] > high[hand]
            ):
                raise ValueError("hand preset exceeds embodiment limits")
        labels = (*arms[0], "left_grasp", *arms[1], "right_grasp")
        limits = [
            np.concatenate((bound[self.arms[0]], [grip], bound[self.arms[1]], [grip]))
            for bound, grip in ((low, 0), (high, 1))
        ]
        self.info = replace(
            body.info,
            name="franka_wuji_binary",
            action_space=Box(
                (16,), *limits, ActionSemantics("joint_pos", dim_labels=labels)
            ),
            observation_space=replace(
                body.info.observation_space,
                state_keys=frozenset(),
                state=StateSpec(
                    (
                        *body.info.observation_space.state.fields,
                        StateField("joint_position", (16,), "arms: rad; hands: binary"),
                    )
                ),
            ),
        )
        self._feedback = self.feedback()

    def feedback(self):
        return HandFeedback(self.arms, self.hands, self.flexion, self.thresholds)

    def _observation(self, observation):
        return replace(
            observation,
            state={
                **observation.state,
                "joint_position": self._feedback(observation.state["joint_pos"]),
            },
        )

    def reset(self, scene, *, seed=None):
        self._feedback.reset()
        return self._observation(self.body.reset(scene, seed=seed))

    def get_observation(self):
        return self._observation(self.body.get_observation())

    def step(self, action):
        values = np.asarray(action.data)
        space = self.info.action_space
        if (
            values.shape != (16,)
            or not np.isfinite(values).all()
            or not np.isin(values[[7, 15]], [0, 1]).all()
        ):
            raise ValueError("expected finite 16D action with binary hands")
        if np.any(values < space.low) or np.any(values > space.high):
            raise ValueError("action exceeds embodiment limits")
        full = np.empty(54)
        for side, offset in enumerate((0, 8)):
            full[self.arms[side]] = values[offset : offset + 7]
            full[self.hands[side]] = self.presets[side, int(values[offset + 7])]
        result = self.body.step(replace(action, data=full))
        return replace(
            result,
            observation=self._observation(result.observation),
            info={**result.info, "command_joint_pos": full},
        )

    def stop(self):
        self.body.stop()

    def close(self):
        self.body.close()


def model_observation(observation, *, head, depth_key, simulated):
    metadata = observation.extra["sensors"]
    rgb, depth = observation.images[head], observation.state[depth_key]
    source = metadata[depth_key]
    if source["kind"] != "depth" or source["unit"] not in ("m", "mm"):
        raise ValueError("RGBDWAM requires metric depth")
    if depth.shape != (*rgb.shape[:2], 1):
        raise ValueError("RGBDWAM requires depth aligned to the head RGB image")
    if metadata[head].get("frame_id") != source.get("frame_id"):
        raise ValueError("RGB and depth must share the aligned optical frame")
    metres = depth[..., 0].astype(np.float32)
    if source["unit"] == "mm":
        metres /= 1000
    invalid = int(np.count_nonzero(~np.isfinite(metres)))
    if simulated:
        metres = np.clip(
            np.nan_to_num(metres, nan=1.5, posinf=1.5, neginf=0.0), 0.0, 1.5
        )
    return replace(
        observation,
        images={"head": rgb},
        image_times={"head": observation.image_times[head]},
        extra={
            **observation.extra,
            "depth_m": metres,
            "sensors": {
                "head": metadata[head],
                "depth": {**source, "unit": "m", "invalid_pixels": invalid},
            },
        },
    )
