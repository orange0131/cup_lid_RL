"""Lemon-cut with IK endpoints and collision-unchecked joint interpolation."""

from dataclasses import replace

import numpy as np

from .planning import motion_target
from .policy import LemonCutPolicy


class PyrokiLemonCutPolicy(LemonCutPolicy):
    name = "lemon_cut_pyroki"

    def __init__(self, info, *, data, motion, limits, **kwargs):
        if np.ndim(limits.velocity) or np.ndim(limits.acceleration):
            raise ValueError(
                "Pyroki lemon-cut requires scalar velocity and acceleration limits"
            )
        chains = {chain.name: chain for chain in motion.model.chains}
        config = dict(data.config)
        for section, name in (("lemon", "left_arm"), ("knife", "right_arm")):
            chain = chains[name]
            profile = config["planning"]["profiles"][name]
            if (
                tuple(profile["joint_names"]) != chain.urdf_joints
                or profile["end_effector_link"] != chain.tip
            ):
                raise ValueError(
                    "task profile must match the model chain joints and tip"
                )
            config[section] = dict(config[section], output_frame=chain.base)
        self.limits = limits
        super().__init__(
            info, data=replace(data, config=config), motion=motion, **kwargs
        )

    def _trajectory_for(self, stage, targets):
        model = self.motion.model
        positions = model.state(dict(zip(self.names, self._measured)))
        target = motion_target(
            self.data, self.motion.joint_limits, positions, stage, targets
        )
        chains, profile, seed = target["chains"], target["profile"], target["seed"]
        return self.motion.plan(
            chains[0] if len(chains) == 1 else chains,
            positions,
            target["goal"],
            limits=self.limits,
            seed=None
            if seed is None
            else [seed[name] for name in profile["joint_names"]],
            joint_bounds=target["joint_bounds"],
            velocity_scale=profile["max_velocity_scaling"],
            acceleration_scale=profile["max_acceleration_scaling"],
        )
