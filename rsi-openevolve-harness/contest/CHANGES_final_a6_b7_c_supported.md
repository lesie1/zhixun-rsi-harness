# 最终定稿镜像 `zhixun-rsi:a6-b7-c-supported` 说明

- **对应平台运行**：2026-11-30 00:45（北京时间）第 8 次平台试运行（A/B/C 共 30 轮全绿通过）
- **镜像文件**：`A6-B7-C-supported.tar`（`194,312,192` bytes）
- **镜像标签**：`zhixun-rsi:a6-b7-c-supported`
- **SHA256**：`a05f81516ab952b6bff1f0490b605547a266cb3bc05180e806899e9e7ddd61e7`

## 一、三任务物理隔离路由架构

顶层 `/app/contest_submission.py` 按任务精确路由至独立模块，确保三任务升级零相互干扰：

| 任务 | 路由目标 | 版本来源 | 核心机制 | 平台隐藏测试集实测 |
| :--- | :--- | :---: | :--- | :--- |
| **A · 气体识别**（4,886 条） | `image6.contest_submission`（`/app/image6/`） | **镜像 v1.6** | 显式保函数迁移双视角物理漂移不变适配器（`bl2_sl2` 球面 L2 + `bl2_slog` 对数归一化）+ 单/多批自适应 + 双通道验收门 + `correct_floor` 底线 | `Macro-F1 = 0.929607`<br>`Accuracy = 0.931232` |
| **B · 轴承寿命**（200 条） | `image7_submission`（`/app/image7_submission.py` + `/app/rsi/`） | **镜像 v1.7** | 初始底座 `q40` 自适应去注水 + `/state/b_stage_state.json.gz` 三桶分离回放（`r05×53`）+ `s20/s50 × cont/pick` 2×2 候选新验证选轮 + 分阶段独立护栏 | `RMSE = 59.923398 分钟`<br>`MAE = 45.799595 分钟` |
| **C · 发动机寿命**（9,687 条） | `current_c.contest_submission`（`/app/current_c/`） | **v1.8 + 试运行 8 校准升级** | 显式保函数迁移 6 工况分桶标准化 + 热力学配对差分 + 二阶交叉岭回归 + 3 头融合 SiLU 残差小网络 + 高寿软上限 + 首轮长寿命群体分段先验 `prior_curve` + 增量轮四折交叉验证支持域核偏移校准 `c_arrival_supported` + 老样本高估 95 分位尾部风险护栏 + 紧凑表格审阅 | `RMSE = 52.544077 循环`<br>`MAE = 37.894624 循环`<br>`NASA = 3.655 × 10⁹` |

- **全局 Token 消耗（30 轮合计）**：`42,064` tokens（输入 `40,424` + 输出 `1,640`，较初次正式评测 `v1.4` 的 `203,157` 下降 `79.3%`）。

## 二、与 `v1.8` 的增量升级点（`current_c/`）

1. **长寿命健康群体分段先验校准（`prior_curve` / `c_prior_mild` & `c_prior_full`）**：仅用首轮训练集拟合 17 节点（`0..320` 步长 `20`）非负偏移曲线，与常规候选同门槛验收，首轮公开验证 RMSE 由 `46.885` 进一步降至 `46.154`。
2. **新释放标签支持域核偏移校准（`c_arrival_supported` / `c_arrival_*`）**：在新增训练样本上通过四折交叉验证拟合局部偏移并自动收缩强度，在支持域外按高斯核平滑衰减，搭配 `arrival_window` / `retained_static_gain` 验收路径与老验证样本高估 95 分位风险护栏（`old_upper_error_p95`）。
3. **审阅与工程优化**：补齐 `brief()` 中的 `mae` 数值，通过 `c_review_messages` 将候选摘要压缩为紧凑列数组（`candidate_columns`）节省 Token，新增 `_CMAPSS_PATHS` 快速解析路径与块级向量化 bootstrap，严格校验 Qwen 返回的 JSON 布尔类型。
