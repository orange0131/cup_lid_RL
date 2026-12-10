"""Exercise the real DualUREnv with synthetic frames; never imports ROS or a model."""
import json
from pathlib import Path
import tempfile
import time
import numpy as np
from client.envs.dual_ur_env import DualUREnv


def main():
    root=Path(__file__).resolve().parents[2]
    reward=root/'configs/reward/lemon_fixed_1280x800/config.json'
    cfg=dict(schema_version=1,factory='dual_ur.mock_driver:MockDriver',
             kwargs={'reward_config':str(reward)},reward_config=str(reward),
             control_hz=10,color_order='BGR',joint_lower=[-6.28]*12,
             joint_upper=[6.28]*12,max_joint_delta=[.06981317]*12,
             clip_joint_delta=True,max_observation_age_s=.5,empty_confirm_timeout_s=5)
    with tempfile.TemporaryDirectory(prefix='lemon-smoke-') as directory:
        path=Path(directory)/'bridge.json';path.write_text(json.dumps(cfg))
        env=DualUREnv(driver_config_path=path,language_instruction='synthetic test',control_hz=10)
        try:
            env.reset();total=0
            for _ in range(100):
                env.get_observation()
                done,success,reward_value,mask=env.get_info_for_step();total+=reward_value
                if done:break
                env.step(np.zeros(12));time.sleep(.1)
            assert done and success and total==1 and mask==0
            assert env.get_info_for_step()[2]==0
            print(json.dumps({'synthetic_success':True,'total_reward':total,
                              'commands':env.steps,'robot_connected':False}))
        finally:env.close()


if __name__=='__main__':main()
