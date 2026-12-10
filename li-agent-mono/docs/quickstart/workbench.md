# Workbench quickstart

从仓库根目录执行。无硬件示例使用 Pixi `recording` 环境，不启动 robotd、ROS 或 Isaac。

## 无硬件工作台

```bash
pixi install --locked -e recording
pixi run --locked -e recording workbench-web-build
export LIA_HOME="$PWD/.lia"
pixi run --locked -e recording workbench serve mock_hold \
  --port 8088 --web-dir lia-hub/web/dist \
  --param steps=200 --param interval=0.05 --name sensor-check
```

打开 `http://127.0.0.1:8088`，点击准备、运行。应看到合成相机、深度、触觉和六维力数据；停止后从历史打开本次记录，查看详情或下载原生 RRD。这些是合成数据。左侧「Rerun」可打开只显示查看器的页面；历史详情也可跳转到该记录的独立 Rerun 页。

完成后在终端按 Ctrl-C 关闭服务；仅关闭浏览器不会停止实验。记录保留在 `.lia/runs/`。下一个示例使用同一端口，先关闭当前服务。

## 命令行执行与历史浏览

以下命令先执行 5 步合成实验，再启动只读历史页面：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e recording workbench run mock_hold --param steps=5
pixi run --locked -e recording workbench serve --port 8088 --web-dir lia-hub/web/dist
```

第一次命令应输出 `phase: finished` 和 Run ID；随后打开 `http://127.0.0.1:8088` 查看记录。Ctrl-C 关闭历史服务，文件保留。

## 独立记录 SDK

不需要启动服务。此示例写入 3 条标量和数组记录，并立即读回：

```bash
pixi install --locked -e recording
export LIA_HOME="$PWD/.lia"
pixi run --locked -e recording python - <<'PYRECORD'
import numpy as np
import lia_workbench as wb

run = wb.init(project="quickstart", name="sdk-example", config={"steps": 3})
try:
    for step in range(3):
        wb.log({"value": step, "vector": np.array([step, step + 1], dtype=np.float32)})
except BaseException:
    wb.finish(exit_code=1)
    raise
else:
    wb.finish()

print(run.path)
print("records:", sum(1 for _ in wb.read_records(run.path)))
PYRECORD
```

应输出 原生 RRD 路径和 `records: 3`，随后程序退出。使用上面的历史服务可看到这次 SDK 记录。

## 通过工作台连接 robotd mock

该示例需要 Pixi `default` 环境。终端 A 启动 mock：

```bash
pixi install --locked
export LIA_HOME="$PWD/.lia"
pixi run --locked robotd daemon run --config data/robotd.yaml --robots mock
```

终端 B 启动工作台；先关闭前面的 8088 端口服务：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked workbench serve remote_hold \
  --port 8088 --web-dir lia-hub/web/dist \
  --param robot_id=mock --param steps=20
```

打开页面，准备并运行，完成后在历史中查看观测与动作记录。这里连接两关节 mock；不要直接把实例名换成未准备的真机。

关闭时先在终端 B 按 Ctrl-C，再执行：

```bash
pixi run --locked robotd robot stop mock
```

最后在终端 A 按 Ctrl-C 关闭 robotd。
