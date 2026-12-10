# lia-hub

包含 [web](web/README.md) 前台和 [hub](hub/README.md) 集中服务。
web 已提供本机操作台、实时预览和运行历史，通过 HTTP API 连接 Workbench；
hub 集中服务仍为目录骨架。

Workbench 负责实验执行、记录 SDK、本机历史和 HTTP API。
Hub 后续负责跨机器产物上传、保存、索引和团队访问，当前没有接通这些链路。
