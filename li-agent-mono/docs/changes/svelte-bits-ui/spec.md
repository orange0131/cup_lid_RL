# Workbench 前端迁移

## 目标与范围

将 `lia-hub/web` 迁移到 TypeScript、Svelte 和 Bits UI，同时重新设计布局与视觉样式。保留配置、Setup／Run／Stop、状态与错误、历史检索和复核流程；现有 Workbench 外观不作为兼容要求。

范围包括前端源码、构建与依赖配置、相关浏览器检查和使用文档。机器人、Task／Policy、记录格式及后端接口保持原有职责；领域逻辑不迁入前端组件。

## 技术选择

- TypeScript 与 Svelte 5：使用类型化 HTTP 数据和声明式组件管理页面状态，构建包含严格类型与 Svelte 检查。
- Bits UI：使用无样式的交互原语。Select 承担历史结果筛选及键盘导航，Collapsible 承担配置和元数据折叠。
- Tailwind CSS 4：通过官方 Vite 插件生成静态 CSS，主题、响应式工具及状态变体负责布局、焦点与反馈样式。
- Vite：产出静态 `dist/`，继续随现有 Workbench 服务部署，无需新增 SvelteKit 服务端。

CSS 选型比较了 UnoCSS 和 Skeleton。当前需求不需要 UnoCSS 的自定义规则引擎，也不需要 Skeleton 额外的组件与主题体系；Tailwind 可直接配合 Bits UI 的无样式组件和现有静态构建。

实现依据为 Bits UI 的 [LLM 文档入口](https://www.bits-ui.com/docs/llms)、[样式指南](https://www.bits-ui.com/docs/styling)、[Select](https://www.bits-ui.com/docs/components/select/llms.txt)、[Collapsible](https://www.bits-ui.com/docs/components/collapsible/llms.txt)，以及 Tailwind 的 [Vite 集成](https://tailwindcss.com/docs/installation/using-vite)。依赖版本以 `lia-hub/web/package.json` 和 `package-lock.json` 为准；Node 环境仍由根 Pixi 管理。

## 页面与交互

控制台保留实验配置、Setup／Run／Stop、执行状态与实时预览。历史页保留搜索、结果筛选、分页和记录详情；详情提供摘要、阶段、事件筛选与时间定位，以及产物访问。控件支持键盘操作，窄屏仍可访问导航与主要操作。

左侧导航新增独立 Rerun 入口，右侧内容区只包含 Rerun 查看器：

- `#rerun` 默认打开当前 Run，没有当前 Run 时打开最近记录；没有记录时显示 Rerun 欢迎页。
- `#rerun/<Run ID>` 固定打开指定记录，详情页提供对应入口，刷新后恢复该记录。
- 独立页面的连接或查询错误显示在侧栏，右侧不增加配置、摘要或其他面板。

图像、曲线、3D 与时间轴继续由 Rerun 提供。前端不根据进程退出或画面存在推断物理任务成功；执行结果、停止确认、清理和证据完整性沿用服务返回的独立状态。

## 职责与兼容约束

类型化 HTTP 层封装请求和操作令牌；Svelte 组件负责交互与呈现；查看器组件独立管理 Rerun 连接、定位和释放。具体源码分工由[前端包文档](../../../lia-hub/web/README.md)维护。

迁移继续使用同源 `/api/`，保留 Host、Origin 与操作令牌校验，不新增浏览器直连机器人的路径。静态资源与 API 的部署边界保持不变，前端依赖通过锁文件可复现安装。

实时与历史数据来源继续由 Workbench 管理。状态轮询不得反复重建同一 Run 的查看器；切页或切换 Run 后取消旧轮询和回调，并安全释放异步启动中的查看器。刷新能够重新获取数据并恢复连接。实时与历史的记录缓存预算分别保持 512 MiB 和 2 GiB，不将其表述为浏览器总内存上限。

## 验收

1. Pixi 管理的锁定构建通过 TypeScript／Svelte 检查并生成可由 Workbench 托管的静态产物；相关 HTTP、静态资源与安全契约检查通过。
2. 浏览器覆盖配置错误、Setup／Run／Stop、状态反馈、Bits UI 键盘交互、历史筛选与分页、摘要、事件定位和产物入口。
3. 检查实时刷新重连、独立 Rerun 页面及指定记录刷新、空历史、无效记录错误恢复、快速切页时的查看器释放和窄屏布局。
4. 在 Isaac 中运行机器人，通过迁移后的页面操作，确认真实状态与运动、实时预览、停止后状态、刷新重连，并复核本次新 Run 的历史记录；合成数据检查不能替代该项。
5. 原生验证前核对共享进程、端口、ROS domain 和机器人所有权，隔离仿真资源，不连接物理硬件或影响其他会话。结束后关闭本次拥有的服务与仿真。
6. 命令、日志、截图、Run 标识和独立反馈保存在运行产物中。报告分别说明软件检查、原生 Isaac 结果、停止状态、证据完整性及任务成功；未测能力和阻塞明确列出。

检查入口和浏览器参数由[测试指南](../../testing.md#工作台浏览器检查)维护；具体运行结果保存在 PR、CI 报告或运行产物中。
