# 单片柠檬入杯自动 reward

适用约定：主相机固定，每轮仅一片柠檬，杯子固定在标定位置。每次 reset 后先展示清晰空杯，再开始放入；若杯子位置变化，需要重新标定。模型无法从单目二维画面严格证明三维包含关系，因此必须用真实困难负例评估误报。

代码不调用机器人驱动、不联网、不下载模型。依赖现有 `numpy` 和 `cv2`，在客户端 CPU 运行；不需要额外占用 5090 推理显存。现有客户端通过 DROID 依赖提供 OpenCV，勿再叠加安装另一份 opencv-python。

## 文件及接入关系

- `client/real_utils/detector.py`：统一导出 `LemonInCupDetector`、`LemonRewardEvaluator`，保留原抓取/插头检测器。
- `client/real_utils/lemon_reward.py`：ROI、空杯参考比较、分类器加载、时间确认、一次性 reward。
- `client/real_utils/lemon_reward_tool.py`：标定、提取标注帧、训练、离线视频评估。
- `client/envs/droid_env.py`：增加可选 `lemon_detector_config` 接入；不配置时沿用原检测方式。
- `tests/test_lemon_reward.py`：合成图像/视频与接口测试，不代表真实识别准确率。

当前仓库没有双 UR 机器人环境实现。下面的通用评分器供同事接到已有双 UR 环境中，不能用 DROID 的 Franka 执行器代替双 UR 驱动。

## 检测流程和奖励

```text
reset
  → 连续看到清晰空杯，允许开始检测
  → 杯内候选出现
  → 杯沿四侧无遮挡变化、局部画面稳定、连续确认
  → success=True, reward=1, done=True, mask=0
```

之前 reward=0、done=False、mask=1。超时/明确失败时 reward=0、done=True、mask=0。
终止后重复请求仍返回 done=True，但 reward=0；reset 后清空状态。
图像缺失、格式错误、帧号重复、时间戳倒退、长间隔会阻止成功累积。完全看不清时继续等待，不冒充“确认空杯”。

默认空杯确认 0.4 秒，成功确认 0.8 秒，各至少 4 个有效新帧，相邻新帧间隔最多 0.35 秒。按相机实际采集时间计算，与 `replan_steps=8` 无关。低帧率相机需根据实际采集间隔调节 `max_frame_gap`。

两种检测后端：

1. `reference`：无需训练的基线。比较空杯参考图，检测杯内新增黄色连通区域，并检查杯沿四侧变化及运动。参考杯壁原有的黄色不会直接算新增柠檬；光照、杯子移动仍可能造成问题。
2. `classifier`：CPU OpenCV 随机森林，输入杯子局部 Lab 空间特征与 HSV 直方图，分类为 `empty/inside/uncertain`。保留参考图、杯沿和稳定性检查。它是适合固定视角的轻量基线，不是已训练好的通用视觉模型；需要你的录像标注。

`reference` 的 score=1 仅表示规则成立；分类器 score 是投票比例，均不是经过校准的成功概率。
杯口上方静止悬放、片卡在杯沿且视觉相似等情况，规则可能误报，需作为 `uncertain` 训练/测试样本。若真实测试仍分不清，增加侧视角或释放状态信号，不能仅降低阈值让成功率看起来变高。

## 1. 在清晰空杯原始画面上标定

从项目根目录运行，使用能导入 cv2/numpy 的 Python：

```bash
cd '/home/descfly/ws/expo-ft'
python -m client.real_utils.lemon_reward_tool calibrate \
  --video /path/to/raw_main_camera_episode.mp4 --time 0.0 \
  --camera-key main --color-order BGR \
  --output /tmp/lemon-calibration
```

`--time` 必须选空杯、没有手/工具挡住的时刻。也可用 `--image /path/to/empty_cup.png`。
`main` 要换成 `raw_obs['image']` 里主相机的真实 key；BGR/RGB 要与程序收到的原始数组一致。磁盘图片和视频由 OpenCV 按 BGR 解码；配置中的 color_order 描述实时相机数组。

弹窗内沿**杯口内沿**依次左键点击，形成完整多边形，不包含外侧杯壁；右键撤回一个点，Enter 保存，Esc 取消。蓝框是周围上下文，绿/黄多边形是杯内区域。
不要在含播放器边框的截图上标定后用于原始视频，坐标和分辨率不会对应。

无桌面环境可使用 `--polygon /path/to/polygon.json`，内容为归一化点列表，例如 `[[0.4,0.4],[0.6,0.4],[0.6,0.7],[0.4,0.7]]`。这里是格式示例，不是你杯子的坐标。

输出：

```text
/tmp/lemon-calibration/
  config.json
  empty.png
  roi_preview.jpg
```

每次工具输出目录应不存在，防止覆盖已有标定/模型。
检查预览中杯口位置正确，再用视频跑基线。分辨率必须保持一致；移动相机、杯子或改变图像裁剪后重新标定。

## 2. 用完整视频验证基线

```bash
python -m client.real_utils.lemon_reward_tool evaluate \
  --config /tmp/lemon-calibration/config.json \
  --video /path/to/success_episode.mp4 \
  --expected success --annotated --output /tmp/lemon-eval-success
```

失败轨迹用 `--expected failure`。每个文件一整条 episode，开头包含空杯确认，不能只截取放入后的几秒。
输出 `frames.jsonl`、`summary.json`，以及可选 `annotated.mp4`。记录首次奖励时间、逐帧状态及 reward，可检查是否在手尚未离开时提前成功。
视频时间由 FPS 重建，只用于离线重放；实际客户端必须使用采集时间戳。

先测试空杯反光、片在杯外、片从杯口经过、手托片停在上方、片卡杯沿、杯子移动、遮挡和真正放入。规则阈值应根据这些测试调节，不应只对一张成功截图调参。

## 3. 标注和训练三分类器

可从已有录像选择语义一致的时间区间，自动提取间隔帧；一次区间内若状态变化，应拆成多个标注区间。

```bash
python -m client.real_utils.lemon_reward_tool sample \
  --video /path/to/episode001.mp4 --start 0 --end 2 --every 0.5 \
  --label empty --episode-id ep001 --split train --output /tmp/lemon-labels

python -m client.real_utils.lemon_reward_tool sample \
  --video /path/to/episode001.mp4 --start 15 --end 18 --every 0.5 \
  --label inside --episode-id ep001 --split train --output /tmp/lemon-labels

python -m client.real_utils.lemon_reward_tool sample \
  --video /path/to/episode002.mp4 --start 8 --end 10 --every 0.5 \
  --label uncertain --episode-id ep002 --split train --output /tmp/lemon-labels
```

- `empty`：清晰空杯。杯外有柠檬、杯内为空也属于这一类。
- `inside`：确认片已落入，手/工具退出后的清晰画面。
- `uncertain`：手、工具遮挡；悬放；卡杯沿；无法确认进入。不要把这些标为 inside。

上述时间仅示例，必须按真实录像判断。`--split val` 标注**另外整条录像**；train 和 val 都必须包含三类。可额外留 test 集。
工具根据 episode ID 和源视频 SHA256 阻止同一视频/episode 跨集合，防止相邻帧泄漏；重复帧也会拒绝。需要多条不同 episode、光照和动作姿态，不能只用一条成功录像的重复帧。

```bash
python -m client.real_utils.lemon_reward_tool train \
  --config /tmp/lemon-calibration/config.json \
  --manifest /tmp/lemon-labels/samples.jsonl \
  --output /tmp/lemon-model-v1
```

输出模型 XML、校验/几何元数据、训练报告和可直接使用的 `config.json`。
报告包括按真实标签行/预测标签列排列的混淆矩阵、非成功帧误报数量和成功召回率。置信度阈值默认 0.9，是初始值，不能当作准确率承诺。
然后使用新的配置对**留出完整视频**运行 evaluate，重点看失败 episode 是否出现任何一次 reward=1，以及是否过早给分。帧级指标通过不代表 episode 级已通过。

## 4. 接到同事的双 UR 环境

初始化一次，保留对象跨帧状态：

```python
from client.real_utils.detector import LemonRewardEvaluator

reward_evaluator = LemonRewardEvaluator('configs/reward/lemon_fixed_1280x800/config.json')

# 每轮重置：随后让相机观察空杯一小段时间，再启动放入动作。
reward_evaluator.reset()

# 在每次观测更新后调用一次，将返回值用于该观测对应的 transition。
# 不要在相机回调中消费奖励后，又在控制循环中重复评分。
raw_obs = {
    'image': {'main': main_camera_frame},          # uint8 HWC，原始分辨率
    'camera_timestamp_s': {'main': capture_time_s}, # 相机采集时刻，秒
    'camera_frame_id': {'main': capture_frame_id},  # 可选，但强烈建议来自相机
}
done, success, reward, mask = reward_evaluator.get_info_for_step(
    raw_obs,
    timeout=episode_timeout,
    failure=explicit_task_failure,
)
info = reward_evaluator.last_info  # 保存检测状态和证据，便于追踪误报
```

时间戳、帧号必须与这张图来自同一次采集。不能每次 RPC 用 `time.time()` 给缓存图补新时间，否则无法识别过期图。允许同一递增单调时钟的相对秒数，不要求绝对 UTC。
不要用整个观测/机械臂状态的更新时间替代相机采集时间。timestamp_key 和 frame_id_key 可在配置中改名；既支持相机 key 字典，也支持单个数值。

如果只使用 detector 接口：

```python
from client.real_utils.detector import LemonInCupDetector

detector = LemonInCupDetector('configs/reward/lemon_fixed_1280x800/config.json')
success, terminate = detector.detect(raw_obs)  # success 在确认后保持 True
```

此时环境自己负责成功终止和一次性 reward。推荐使用上面的 `LemonRewardEvaluator`，它已处理重复请求和超时。

已有 DROID 环境可通过 `lemon_detector_config='/tmp/lemon-model-v1/config.json'` 启用相同评分器；必须同时由相机采集层提供上述时间戳字段。未启用时不改变原抓取/插头判定。
保留手动成功/失败覆盖，覆盖结果记录在 info 中。明确失败优先于同一帧的自动/手动成功。

## 当前验证范围

已用合成图像和视频验证状态机、遮挡/杯外负例、重复帧、RGB 输入、一次性奖励、环境接入、分类器训练/加载和数据划分检查。
用户现已补充 750×469 空杯图，并确认分辨率和裁剪范围与实时相机一致。对应标定保存于 `configs/reward/lemon_fixed_750x469/config.json`，预览在同目录 `roi_preview.jpg`。
2026-10-21 已回放用户成功录像（实际 1280×800、10 FPS、299 帧）。原杯内 ROI 偏小导致漏判，已按可见杯口内缘扩展；所有阈值保持不变。修正后在 29.2 秒只输出一次 reward=1，之前均为 0。
新增 `configs/reward/lemon_fixed_1280x800/config.json`；原 750×469 配置同步修正。严格按实际相机数组尺寸选择，不自动裁剪或缩放。相机 key 暂为 main、实时数组顺序暂为 BGR，需要匹配实际采集接口。
本仓库重新回放结果见 `runs/lemon_reward/migration_20261021/`（本地生成，不提交录像）。这段视频参与了标定修改，不是独立测试；仍无完整失败录像，未训练真实分类器、未测真实准确率，也没有操作机器人。


## 新仓库快速验证和交接

从 `/home/descfly/ws/expo-ft` 根目录运行，使用已有客户端环境（cv2、numpy）；测试还需 pytest：

```bash
python -m pytest -q tests/test_lemon_reward.py tests/test_lemon_reward_integration.py
python -m client.real_utils.lemon_reward_tool evaluate \
  --config configs/reward/lemon_fixed_1280x800/config.json \
  --video '/home/descfly/Videos/飞书20261021-173449.mp4' \
  --expected success --annotated --output /tmp/expo-lemon-eval
```

示例输出目录需不存在。这份本地录像不随代码发布；同事应替换为自己的原始主相机录像。环境输入必须为配置尺寸的 uint8 HWC3 原图，不能使用给 π0.5 缩放/填充后的图。

DROID 接口可通过现有 task config 增加 `config.lemon_detector_config = "configs/reward/lemon_fixed_1280x800/config.json"` 启用；该配置由 run_client 的 create_env 自动传入环境。默认不启用，不要为双 UR 选择 DROID 的机器人驱动。

双 UR 环境直接持有上面的 LemonRewardEvaluator，在 reset() 调用 reset()，在 get_info_for_step() 传入最新原始观测及结束标志，返回原有的 `(done, success, reward, mask)`。run_client 和服务器 EnvClient 已支持这个四元组，无需改变服务器训练逻辑。真实双 UR 驱动不在当前仓库中，采集字段需由同事的环境提供；代码不会伪造时间戳。

评分在每个新观测上进行，不要只在执行完 8 个动作后调用一次。若 10 Hz 下每 8 步才送一次图，间隔 0.8 秒超过 max_frame_gap=0.35，确认将持续重置。若使用独立相机线程，须把一次性奖励保留到对应 transition 被控制循环取走，不能在后台提前消费掉。

排查漏判查看 `reward_evaluator.last_info`：`guard_changed` 为杯沿区域变化过大，`motion_detected` 为局部画面运动过大，`waiting_empty` 为尚未完成空杯确认。缺图、分辨率错误、时间戳异常不会触发视觉成功；人工 success 覆盖是显式例外。
