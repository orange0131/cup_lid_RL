"""Synthetic integration fixture only. No robot sockets, ROS or hardware imports."""
import time
import cv2
import numpy as np
from client.real_utils.lemon_reward import LemonInCupDetector


class MockDriver:
    def __init__(self, reward_config):
        d = LemonInCupDetector(reward_config)
        self.empty = d.reference.copy()
        self.inside = self.empty.copy()
        center = np.rint(d.points.mean(axis=0)).astype(int)
        radius = max(4, round(min(np.ptp(d.points, axis=0))*0.20))
        cv2.circle(self.inside, tuple(center), radius, (0, 220, 240), -1)
        self.reset()
        self.frame_id = 0
        self.holds = 0

    def reset(self):
        self.positions = np.zeros(12)
        self.commands = 0

    def get_observation(self):
        self.frame_id += 1
        now = time.monotonic()
        image = self.inside if self.commands >= 12 else self.empty
        return {'joint_positions': self.positions.copy(), 'state_timestamp_s': now,
                'image': {key: image.copy() for key in ('cam0', 'cam1', 'cam2')},
                'camera_timestamp_s': {key: now for key in ('cam0', 'cam1', 'cam2')},
                'camera_frame_id': {key: self.frame_id for key in ('cam0', 'cam1', 'cam2')}}

    def send_joint_positions(self, positions):
        self.positions = positions.copy()
        self.commands += 1
        return positions.copy()

    def hold(self):
        self.holds += 1

    def close(self):
        pass
