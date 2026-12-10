"""Shared task configuration. Robot bridge is loaded only on the client."""
import os
import numpy as np
from ml_collections import ConfigDict
from client.envs.dual_ur_env import DualUREnv


def get_config():
    c = ConfigDict()
    c.env_type = 'dual_ur'
    c.env_name = 'lemon_dual_ur'
    c.env = DualUREnv
    c.language_instruction = 'Scoop the lemon slice into the cup while the left hand supports it. If there are three lemon slices on the cutting board, choose the middle slice.'
    c.control_hz = float(os.environ.get('EXPO_CONTROL_HZ', '10'))
    c.auto_reset_steps = int(os.environ.get('EXPO_EPISODE_STEPS', '600'))
    c.example_action = np.zeros((1, 12), np.float64)  # Shape only; never sent as a startup pose.
    c.edit_action_xyzg = False
    c.critic_camera_keys = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')
    c.driver_config_path = os.environ.get('EXPO_UR_DRIVER_CONFIG', '')
    c.demo_manifest = os.environ.get('EXPO_DEMO_MANIFEST', '')
    c.image_size = 224
    c.strict_rpc = True
    return c
