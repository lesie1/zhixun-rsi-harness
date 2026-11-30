# 智训引擎 · 工业模型自进化系统 —— 最终版源代码仓（`zhixun-rsi:a6-b7-c-supported`）

本仓库存放第二届北京市大学生“人工智能+”创新大赛（赛题 9：智训引擎——工业制造场景下的模型训练与超参数优化）最终定稿镜像 **`zhixun-rsi:a6-b7-c-supported`**（对应 `A6-B7-C-supported.tar`，2026-11-30 第 8 次平台试运行）的完整源代码、离线研发工具链与演进文档。

> 最终镜像二进制产物 `A6-B7-C-supported.tar`（`194,312,192` bytes，SHA256 `a05f81516ab952b6bff1f0490b605547a266cb3bc05180e806899e9e7ddd61e7`）超过 Git 单文件 100 MB 上限，已发布在本仓库 **GitHub Releases (`final-20261130`)** 中，下载后可直接 `docker load -i A6-B7-C-supported.tar` 加载。

## 最终版三任务平台隐藏测试实测（14,773 条隐藏样本，30 轮合计 42,064 Token）

| 任务 | 路由实现 | 初次正式评测（`v1.4`） | **最终定稿版（`a6-b7-c-supported`）** | 相对初次提升 |
| :--- | :--- | :---: | :---: | :---: |
| **A · 气体识别**（4,886 条） | `image6`（v1.6 双视角漂移不变适配器） | Macro-F1 `0.8846` / Acc `0.8901` | **Macro-F1 `0.9296` / Acc `0.9312`** | **`+4.50` pp** |
| **B · 轴承寿命**（200 条） | `image7_submission`（v1.7 三桶回放 + q40 去注水） | RMSE `91.24` / MAE `67.54` 分钟 | **RMSE `59.92` / MAE `45.80` 分钟** | **`-34.32%`** |
| **C · 发动机寿命**（9,687 条） | `current_c`（6 工况残差小网络 + 支持域校准） | RMSE `56.48` / NASA `8.09×10¹⁰` | **RMSE `52.54` / MAE `37.89` / NASA `3.66×10⁹`** | **`-6.98%`（NASA `-95.5%`）** |

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `rsi-openevolve-harness/contest/` | **最终比赛镜像入口（`zhixun-rsi:a6-b7-c-supported`）**：顶层三路路由 `contest_submission.py`、最终镜像完整源码树 `app_final/`（含 `image6/`、`image7_submission.py`、`current_c/`、`rsi/`）、`Dockerfile`、`build_context.sh`、`build_image_nodocker.py`、端到端测试 `test_contest_submission.py` 及 `CHANGES_v1.1.md`–`CHANGES_v1.8.md`、`CHANGES_final_a6_b7_c_supported.md` |
| `rsi-openevolve-harness/baselines/` | 官方 NumPy MLP 基线与显式保函数迁移扩展（`drift_adapter.py`、`c_reg_adapter.py`、`model.py`、`data.py`） |
| `rsi-openevolve-harness/harness/` | 冻结续训 runner、指标、向量化配对 bootstrap 验收门、A 漂移适配器引擎（`a_drift_adapter.py`）、C 工况残差校准引擎（`c_reg_adapter.py`） |
| `rsi-openevolve-harness/team_sim/` | B 任务数据流模拟器（12 根公开轴承轮换 × 10 轮）、目标截断策略、SwanLab 补录脚本见 `scripts/swanlab_backfill.py` |
| `rsi-openevolve-harness/team_ace/`、`team_loop/`、`team_gas/`、`team_adapt/`、`team_split/` | 离线研发期 ACE 经验库适配、逐批循环、气体任务回放与划分工具 |
| `rsi-openevolve-harness/third_party/openevolve/` | OpenEvolve 0.4.1（commit 3e72b5b，Apache-2.0，原 LICENSE 保留），仅扩展 `process_parallel.py` |
| `rsi-openevolve-harness/docs/` | 钩子约定、反馈、ACE、划分、模拟器、补录与各阶段修改记录 |

## 不包含的内容

- 官方数据集与隐藏测试数据（镜像运行时由平台只读挂载 `/data`）、模型权重与检查点（`.npz`）、二进制 `.tar` 镜像（请前往 Releases 下载）。
- 任何 API 密钥或凭据（推送前经全仓正则扫描确认 0 密钥泄露）。
- 比赛 SDK（`contest_harness` 1.0.4，由组委会提供，构建镜像时从 SDK 目录安装）。

## 复现构建与验证命令

```bash
python3 -m pip install numpy==1.26.4
# 1. 组装最终版 Docker 构建上下文（需提供官方 contest-harness-sdk-1.0.4 目录）
cd rsi-openevolve-harness
contest/build_context.sh <SDK 目录>
# 2. 构建并导出最终镜像
docker build -t zhixun-rsi:a6-b7-c-supported contest/build
docker save zhixun-rsi:a6-b7-c-supported -o A6-B7-C-supported.tar
# 3. 运行单元测试
python3 -m unittest discover -s tests -p 'test_gas_*.py' -v
```

## 开源组件与许可证

见 `THIRD_PARTY_LICENSES.md`。
