"""Shared data contract for offline demonstrations and the robot bridge."""
import numpy as np

JOINT_SUFFIXES = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                  'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
ARM_NAMES = tuple(f'{side}_{joint}.position' for side in ('left', 'right') for joint in JOINT_SUFFIXES)
ARM_INDICES = tuple(range(6)) + tuple(range(26, 32))
CAMERAS = ('cam0', 'cam1', 'cam2')
POLICY_IMAGES = ('observation/image', 'observation/left_wrist_image', 'observation/right_wrist_image')


def vector12(value, name='action'):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (12,) or not np.isfinite(a).all():
        raise ValueError(f'{name} must be 12 finite joint positions, got {a.shape}')
    return a


def arm_state(value):
    a = np.asarray(value, dtype=np.float32)
    if a.shape == (52,):
        a = a[list(ARM_INDICES)]
    return vector12(a, 'arm state').astype(np.float32)


def policy_observation(state, images, prompt, *, color_order='RGB', resize_size=224):
    # Exactly the same EXPO OpenPI resize/pad helper used by ModelTransformFactory.
    from openpi_client.image_tools import resize_with_pad
    if color_order not in ('RGB', 'BGR'):
        raise ValueError('Explicit RGB/BGR color order required')
    result = {'observation/state': arm_state(state), 'prompt': prompt}
    for key, dst in zip(CAMERAS, POLICY_IMAGES):
        image = np.asarray(images[key])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f'{key} requires uint8 HWC3')
        if color_order == 'BGR':
            image = image[..., ::-1].copy()
        result[dst] = resize_with_pad(image, resize_size, resize_size)
    return result
