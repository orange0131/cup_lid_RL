# Pi0.5 铲柠檬入杯：17500 真机成功版本

这是一份从数据转换、训练配置到真机部署的源码与配置覆盖包，对应已确认真机成功的 Haomin 17500 checkpoint。

- 本机 checkpoint：/home/descfly/Downloads/pi05_haomin_copy/17500

- 服务器训练来源：/mnt/data/users/haomin/workspace/code/openpi/checkpoints/pi05_lemon_arm12_nextstate_filtered/lemon_arm12_nextstate_filtered_8gpu_20k_rerun/17500
- checkpoint SHA-256：c493bd311c745137592325571882f138b3ccf0440a45d12bf1dce5a52e52b9d0
- 归一化文件 SHA-256：c283be8ed19e1d8d709f3530b260a963d27fe5f4bb1796035bbaaf003f031b64
- 真实部署记录：ur_overlay/PI05_REAL_ROBOT_DEPLOYMENT_RECORD.md

压缩包不包含约 12 GiB 的模型参数和完整 LeRobot 数据集。

checkpoint_reference/ 保存 checkpoint 指纹
## 训练契约
训练配置：pi05_lemon_arm12_nextstate_filtered。
文件：openpi_overlay/src/openpi/training/config.py。
入口：openpi_overlay/examples/lemon/train_nextstate_filtered_8gpu.sh。
官方 Pi0.5 base，全量微调（freeze_filter=Nothing）。
模型 action_dim=32，action_horizon=50。
全局 batch 64（8 卡，每卡 8），20,000 step。
1000 step warmup，峰值 2.5e-5，余弦降到 2.5e-6。
数据资产：ur_o30/lemon_wrist_nextstate_no_stationary。
输入 state 为 52 维，模型抽取左臂 state[0:6] 和右臂 state[26:32]，得到 12 维。
action[t] 是 observation.state[t+1] 的双臂 12 维绝对角（弧度），不是 delta。
转换脚本：openpi_overlay/examples/lemon/build_next_state_dataset.py。
归一化：data_contract/norm_stats_17500.json，state/actions 均为 12 维。
推理服务：pi05_runtime/scripts/serve_lemon_arm12_policy.py。
服务输出 (50,12) 绝对关节角弧度；部署使用三路 RGB、10 Hz、预测 50 步、执行 20 步。
真机配置：ur_overlay/config/lemon_pi05_haomin_17500_single_prompt.yaml。
真机入口：ur_overlay/tools/deploy_lemon_pi05.py。
启动前核对服务输出 checkpoint_sha256 与 checkpoint_reference/.lemon_checkpoint_sha256.json。
压缩包不含约 12 GiB checkpoint 和完整数据集；它是覆盖包，需放入完整 OpenPI/Pi05/UR 环境。
