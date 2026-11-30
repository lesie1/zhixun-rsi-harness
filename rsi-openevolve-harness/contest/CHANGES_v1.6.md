# 比赛镜像 v1.6 改动说明（2026-11-28，A/B/C 三任务整合版）

镜像标签 `zhixun-rsi:v1.6`。直接上传 `zhixun-rsi-v1.6.tar`：193,402,880 字节（约 188,870 KB），SHA256：`4d6346d2d71ec1a0a1b40ab3768af929a061c8b6ee0e037ca4ad1112cfa86bbe`（见 `SHA256SUMS`）。

## 三任务完整配置

1. **A 任务（UCI 气体分类）— 合入队友最新默认漂移适配器（`A-81fad13`）**：
   - 默认启用双视角物理漂移不变适配器（`ARS_A_DRIFT_ADAPTER` 默认 `"1"`，含 `baselines/drift_adapter.py`、`baselines/model.py`、`baselines/data.py`、`harness/a_drift_adapter.py`、`harness/gate.py`）。
   - 从平台父检查点保函数兼容迁移，单批阶段采用球面 + 单传感器 L2 归一化视图（`bl2_sl2`）CV 岭回归与续训官方 MLP 融合；多批阶段引入对数等温线视图（`bl2_slog`）+ 批次均衡近期加权残差 MLP 混合集成；无新增训练/验证样本时零重训复用父模型。
   - 双通道验收门（全局置信度 `P≥90%` 或新样本增益 `P_new≥80%` + 老样本防遗忘护栏 + 判对数下限 `correct_floor`）+ 严格审阅回执校验（`review_gas_decision`）。
2. **B 任务（XJTU-SY 轴承剩余寿命预测）— 完整保留 v1.5 全部升级**：
   - 三桶数据分离（`/state/b_stage_state.json.gz`）：历史新阶段保底回放（`0.30×底座`，封顶 `60×`）、各历史阶段独立防遗忘护栏（`≥10` 条退化 `≤15%`，`<10` 条保留相对静态基线 `≥65%` 收益）、桶 ① 底座 `25%` 护栏，以及静默轮严格保留父模型防误回滚。
   - 初始底座全程统一 `q40` 去注水 + 自适应抬升保险栓 `max(base_q40, max_stage_y)`（新阶段样本 100% 保留不删）。
   - 新阶段 `2×2` 自适应占比选轮候选池（`s20`/`s50` × `cont`/`pick`，`≥3` 条新验证样本即按新验证子集选最优 epoch）。
3. **C 任务（C-MAPSS 发动机剩余寿命预测）— 完整保留 v1.3 队友有限动作智能体**：
   - 保持 `/app/c_agent` 与 `run_c_agent` 逻辑零改动。

## 验证结果
从打好的 `zhixun-rsi-v1.6.tar` 中解出镜像内 `/app`（设为 `0555`/`0444` 严格只读模拟容器 `65534:65534`）与镜像内置 `numpy==1.26.4` + `contest_harness==1.0.4`：
- 队友 A 专项单元测试（`test_gas_bootstrap.py` + `test_gas_drift_adapter.py`）：全部通过。
- A/B/C 全套 20 项镜像集成测试（含双路径入口预检、`describe`、A 默认漂移适配器 3 轮迁移/跳过/多批续训与 `predict`、A 旧模式回归、B 5 轮带真实 `static` 恢复的防遗忘与静默轮防回滚测试、C 智能体跨轮经验与验收测试）：20/20 全部通过。
