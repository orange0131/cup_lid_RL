# lia-hub/web

本机操作台与运行历史的前台源码。使用 TypeScript、Svelte 5、Bits UI 和 Tailwind CSS 4；Vite 将 `app.ts`、`src/` 组件、样式及固定版本 Rerun Web Viewer／WASM 构建到 `dist/`。页面通过 HTTP 调用 [Workbench](../../lia-workbench/README.md) 的 `/api/`，
不导入 Python 对象，也不直接连接本体。

开发时由 `workbench serve --web-dir lia-hub/web/dist` 托管静态文件和 API，保持同源。
前台与 Workbench 分开发行；部署时提供构建后的 `dist/` 目录，并将 `/api/` 路由到 Workbench。
浏览器请求仍须满足 Workbench 的本机 Host、Origin 和操作令牌校验。

浏览器端到端检查位于 [`tests/browser_smoke.py`](tests/browser_smoke.py)。
Hub 集中服务的上传、跨机器查询和团队访问仍待实现。

图像、曲线、3D 和时间轴由 Rerun 负责；页面保留配置、执行控制、结果摘要、历史与产物入口。实时代理和历史数据服务由 Workbench 管理，均为本机服务。

Viewer 的记录缓存预算为实时 512 MiB、历史 2 GiB；这不是浏览器进程总内存上限。历史事件通过分页列表定位，默认不打开会请求全程日志的 TextLog 面板。

`src/api.ts` 封装 HTTP 请求与操作令牌，`src/types.ts` 描述前台使用的响应契约；
`App.svelte` 管理路由和实验状态，`RunTable.svelte` 显示记录，`Review.svelte` 管理摘要与事件，
`Viewer.svelte` 独立管理 Rerun 连接、时间定位和销毁。切换页面或 Run 时释放旧查看器与轮询。
Bits UI Select 提供结果筛选的键盘导航，Collapsible 提供参数和元数据折叠；
Tailwind 的主题、响应式工具和状态变体负责布局与控件外观。

左侧「Rerun」进入 `#rerun`，右侧只显示查看器，默认打开当前 Run，否则打开最近记录。
详情中的「在 Rerun 页打开」进入 `#rerun/<Run ID>`；链接可刷新并恢复该记录。
独立查看器页面的连接错误显示在侧栏，不遮挡回放。

构建通过根 Pixi 的 `workbench-web-build` 任务执行 `npm ci`、严格 TypeScript／Svelte 检查和 Vite 构建。
Node.js 由根 Pixi 环境提供，前端依赖固定在 `package.json` 与 `package-lock.json`；
无需 SvelteKit 服务端或浏览器端机器人依赖。
