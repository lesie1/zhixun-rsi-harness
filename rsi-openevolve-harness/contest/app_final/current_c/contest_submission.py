"""智训引擎 · 工业模型自进化 Harness（比赛镜像 v1）。

平台每轮调用 train(rnd)：读本轮公开数据和父模型 → 从父模型便宜续训出几个候选 → 在公开验证集上用
配对 bootstrap 验收（候选必须以 ≥90% 的概率优于父模型且护栏不破）→ 调一次 Qwen 审阅这个决定
（Qwen 只能否决上线，不能强行上线）→ 提交候选或保留父模型 / 退回静态基线 → 把本轮摘要存进 /state。
predict(sample, model_dir) 用选中的检查点逐行预测。

v1 的取舍：OpenEvolve 搜索和 ACE 经验库不在镜像里运行（单次 Qwen 调用 1–10 分钟、平台每轮时限未知），
候选策略是团队实验里定下的固定几种：官方续训、目标截断续训（回归，B 任务的 v3 规则）、
学习率减半衰减 + 按验证集选 epoch（C 任务搜索得到的种子策略）。

v1.1（2026-11-27）把经验卡 A-00-BASE-CLASSMIX-01（原 GASMIX 卡的通用版）编译成候选：
- 类别加权（分类）：每类在损失里的总份量相同，样本少的类不被多数类淹没；权重只用训练集统计。
- 新数据加权：/state 里记下以前各轮训练集出现过的样本（id 的哈希），本轮没见过的就是新样本；
  另写一份训练文件，新样本各多复制 NEW_DATA_COPIES 份（按 1 + NEW_DATA_COPIES 条计）。第 1 轮、
  或本轮全是新样本 / 没有新样本时不训练这类候选。
新候选和原有候选一样都要过验收门，不通过就不上线。每轮的行数和新样本数写进记录（configuration.data）。

v1.2（2026-11-27，只对 B）：平台在 B 上每隔几轮才给一次新数据，新数据看起来来自一根没见过的轴承
（训练、验证、隐藏测试按约 32% / 8% / 60% 从同一根轴承抽取，这是从数字推出的假设）。所以：
- 第 2 轮起，训练集里没有新样本就不训练，直接保留父模型（照样调用一次 Qwen）；
- 有新样本时只训练"新样本加重"的候选（每条按 10 条或 30 条计，官方续训方式）；
- 验收看本阶段新出现的验证样本（验证集 id 同样记在 /state 里）：候选要以 ≥90% 的概率在新样本上
  优于父模型、点估计更好，且在老验证样本上的 RMSE 变差不超过 10%；新验证样本少于 3 条时仍按整个验证集。
用公开数据模拟（把一根验证轴承当新轴承，32/8/60 随机切分，3 次）：×30 在新轴承测试上比父模型好 27%（1_4）
和 73%（3_4）；按整个验证集挑会选到 ×1 或 ×3，按新验证样本挑每次都选 ×30。

v1.3（2026-11-28，只对 C）：接入队友的 C 有限动作智能体（C_agent_delivery_20261127 的 agent/ 代码原样放在
/app/c_agent）。每轮：本轮公开验证集按分组切成挑选集和验收集 → 官方续训作参照 → 最多 C_AGENT_STEPS 步，每步
Qwen（经 rnd.model()）读挑选集诊断和经验卡，从 12 个固定动作里选一个，控制器训练并在挑选集上按护栏决定是否
保留 → 最后在验收集上和父模型、官方续训比较（智能体自己的验收门），通过才上线。经验库放在 /state 跨轮保留。
智能体出错时本轮退回 v1.1 的候选做法。

v1.4（2026-11-28，只对 A）：借鉴队友 A 条件校准源码（067e1af 的 a_same_period.py），
去掉空清单硬锁，直接复用 /state 的新样本识别结果，将 20 步同期校准（按新样本覆盖类别数与占比
自动选 history_mix 或 recent_only，每步有放回抽 128 条）作为额外候选 same_period 加入 A 的候选池，
与其他候选一起走相同的配对 bootstrap 验收门和 Qwen 审阅。

v1.5（2026-11-28，只对 B）：三项针对性升级（A 和 C 与 v1.4 相同）：
- 三桶数据分离（/state/b_stage_state.json.gz）：严格区分“第 1 轮初始底座 / 历史新阶段 / 本轮新阶段”。
  后续新阶段到来时，此前各历史新阶段在训练中继续保底回放（目标 ~0.30×底座，封顶 60x），且在验收时各自
  独立设护栏（大样本退化 ≤15%，小样本保留相对静态基线 ≥65% 收益；初始底座容差 ≤25%），且第 2 轮起静默轮
  严格保留父模型，杜绝全量长轴承验证集触发误回滚。
- 初始底座全程统一去注水 + 自适应保险栓：仅对第 1 轮初始底座剔除高于 base_cutoff 的超长健康期行，
  其中 base_cutoff = max(第 1 轮训练集 40% 分位数, 后续全部新阶段样本最大标签)；第 2 轮起新增样本
  全部保留不删。第 1 轮同时保留清洗底座与全量底座候选。
- 新阶段 2×2 候选池：按干净底座规模自动计算温和档（s20，目标 0.20×底座）与强力档（s50，目标 0.50×底座）
  两档复制倍数，各配 policy_initial（cont）与 policy_pick（pick，按本轮新验证样本选最优轮）共 4 个候选。

v1.6（2026-11-28，A/B/C 三任务整合）：合入队友最新版 A 默认漂移适配器（81fad13），完整保留 v1.5 B 升级与 v1.3 C 智能体：
- A 任务默认启用双视角物理漂移不变适配器（ARS_A_DRIFT_ADAPTER 默认 "1"，baselines/drift_adapter.py + harness/a_drift_adapter.py），
  支持保函数权重迁移、单批/多批自适应训练、无新数据零重训与双通道验收门（全局置信度或新阶段增益+防遗忘护栏+判对数下限）。
- B 任务保持 v1.5 全部升级（三桶分离回放 + 底座 q40 自适应去注水 + 2×2 候选新验证集选轮 + 分阶段独立护栏 + 静默轮防回滚）。
- C 任务保持 v1.3 队友有限动作智能体不变。

v1.7（2026-11-29，A/B/C 三任务最终整合）：以 v1.6 为底座完整保留 A/B 最终升级，并合入 C 任务重写（移除 /app/c_agent）：
- A 任务与 v1.6 完全一致（默认双视角物理漂移不变适配器 + 双通道验收门 + review_gas_decision）。
- B 任务与 v1.6 完全一致（三桶数据分离回放 + 底座 q40 自适应去注水 + 2×2 候选池 + 分阶段独立护栏 + 静默轮防回滚）。
- C 任务改用固定候选策略与内存加权：第 1 轮在 continue / pick / tail_pick（低寿命高估与高寿命低估平方误差 ×1.1）中择优；
  第 2 轮起无新样本不训练直接保留父模型，有新样本时用内存赋权 c_new_x5/x15/x30_pick（不复制大训练文件）并按本阶段新验证样本选轮与验收，
  叠加全验证集 NASA（≤1.20×）与 MAE（≤1.08×）护栏。

v1.8（2026-11-29，只对 C 升级，A/B 100% 零回归）：以 v1.7 为底座完整保留 A/B 全部逻辑，C 任务默认启用工况去趋势残差适配器
（ARS_C_REG_ADAPTER 默认 "1"，baselines/c_reg_adapter.py + harness/c_reg_adapter.py）：
- 显式保函数权重迁移（contest.cpu-mlp-reg-adapter.v1）：完整保留官方 MLP 权重、Adam 状态与输入/目标缩放，
  外挂 6 工况无监督分桶标准化 + 二阶传感器交叉闭式岭回归 + 3 头融合 SiLU 残差小网络（Huber+MSE 损失）+ 高寿平滑软上限。
- 后续轮次无新数据 0 秒跳过；有新数据时采用 1× / 3× 零复制数学样本权重温和微调（废弃 15×/30× 复制偏科）。
- 全局防遗忘双守卫验收门（全量 RMSE 下降或新样本增益≥0.5 且老样本退化≤0.2%、全量总 RMSE 不变差、MAE≤+5%、NASA≤+20%）
  + 专属 review_c_decision 审阅。
"""
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parent
RSI = APP / "rsi"
# /app/harness.py is the SDK entry file and /app/rsi/harness/ is our package: both are importable as "harness".
# rsi/ must always come first, however the platform starts the process (a plain `python3 /app/harness.py` puts
# /app first by itself, the 2026-11-27 entry pre-check did not), and the entry file must not stay cached as "harness".
for path in (str(RSI), str(APP)):
    while path in sys.path:
        sys.path.remove(path)
sys.path[0:0] = [str(RSI), str(APP)]
if "harness" in sys.modules and not hasattr(sys.modules["harness"], "__path__"):
    del sys.modules["harness"]

TASKS = ("classification", "regression")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
ADOPT_PROBABILITY = 0.90          # P(candidate better than parent) needed to deploy it
RESAMPLES = 1000                  # paired bootstrap resamples
GUARD = {"classification": ("accuracy", 0.02), "regression": ("mae", 0.05)}   # tolerated relative worsening
PRIMARY = {"classification": "macro_f1", "regression": "rmse"}
EPOCHS = 5
MAX_EPOCHS = 30
SEED = 42
NEW_DATA_COPIES = 2               # a training row unseen in earlier rounds counts 1 + 2 = 3 times in "recent" candidates
MAX_TRAIN_BYTES = 120 * 1024 * 1024   # the reference loader refuses files over 128 MiB
CARD = "A-00-BASE-CLASSMIX-01"  # the experience card the class / new-data weighting candidates come from
SEEN_FILE = "seen_train_ids.txt.gz"
SEEN_VAL_FILE = "seen_validation_ids.txt.gz"
NEW_ROW_DATASETS = ("B",)         # datasets that use the v1.2 new-rows rules (train only on new data, judge on new rows)
NEW_WEIGHTS = (10, 30)            # each new training row counts this many times in the new-rows candidates
MIN_NEW_VALIDATION = 3            # fewer new validation rows than this: judge on the whole validation set instead
OLD_ROWS_GUARD = 0.10             # tolerated relative RMSE worsening on the validation rows seen in earlier rounds
BASE_OLD_GUARD = 0.25             # tolerated relative RMSE worsening on Bucket-1 base validation (not in hidden test)
STAGE_ROWS_GUARD = 0.15           # tolerated relative RMSE worsening on each historical new-stage slice
STAGE_SMALL_MIN_ROWS = 10         # slices smaller than this use small-sample gain-retention tolerance
STAGE_GAIN_RETAIN = 0.65          # on small historical slices (<10 rows), retain >= 65% of parent gain over static
B_STAGE_FILE = "b_stage_state.json.gz"  # 3-bucket stage tracker (base / prev_stages / cur_stage) for B
B_BASE_QUANTILE = 0.40            # drop initial base-pool rows above max(q40, max_stage_y)
B_MIN_CLEAN_BASE = 64             # fallback to unfiltered base if fewer rows remain after filtering
B_REPLAY_SHARE = 0.30             # each historical new stage replayed to ~30% of clean base size
B_REPLAY_MAX_MULT = 60            # max multiplier per historical new stage during replay
B_STAGE_SHARES = (("s20", 0.20, 35), ("s50", 0.50, 60))   # (tier, target share of clean base, max mult)
CAP_DATASETS = ("B",)             # only these regression datasets get the cap1.0 (target capped at the label mean) candidate
C_DATASETS = ("C",)               # v1.7 C rules: new-rows loop with in-memory weights and NASA/MAE guards
C_NEW_WEIGHTS = (5, 15, 30)       # each new training row weighs this much in the C new-rows candidates
C_TAIL_FACTOR = 1.1               # tail_pick: squared error x1.1 for low-target overestimation / high-target underestimation
C_NASA_GUARD = 0.20               # tolerated relative NASA-score worsening on all validation rows
C_MAE_GUARD_NEW = 0.08            # tolerated relative MAE worsening on all validation rows when judging on new rows
C_PICK_ON_NEW_VALIDATION = True   # new-rows candidates choose their epoch on the new validation rows only
C_MAX_RANGES = 50000              # more row ranges than this: skip the weighted candidates (policy source too large)
SAME_PERIOD_DATASETS = ("A",)     # datasets that also try the 20-step same-period calibration candidate
CALIBRATION_UPDATES = 20          # Adam updates per calibration candidate (from teammate a_same_period.py)
CALIBRATION_DRAWS = 128           # draws per update when parent batch_size is 128
CALIBRATION_SEED = 20261127       # fixed seed prefix from teammate a_same_period.py


def log(message):
    print(f"[rsi] {message}", file=sys.stderr, flush=True)


def clip_utf8(text, max_bytes=3900):
    """Clip a string so its UTF-8 encoding never exceeds the SDK's 4000-byte _TEXT_LIMIT."""
    raw = str(text).encode("utf-8")
    if len(raw) <= max_bytes:
        return str(text)
    return raw[:max_bytes].decode("utf-8", errors="ignore")


# ---------------------------------------------------------------- candidates
UNIFORM_WEIGHTS = "def sample_weights(y, task, num_classes):\n    return np.ones(len(y))\n"
CLASS_WEIGHTS = """def sample_weights(y, task, num_classes):
    if task != "classification":
        return np.ones(len(y))
    counts = np.bincount(y, minlength=num_classes).astype(float)
    w = (1.0 / np.maximum(counts, 1.0))[y]
    return w / w.mean()
"""


def class_weighted(source):
    """The same policy with class-balanced sample weights: every class gets the same total weight in the loss."""
    if source.count(UNIFORM_WEIGHTS) != 1:
        raise ValueError("policy has no uniform sample_weights to replace")
    return source.replace(UNIFORM_WEIGHTS, CLASS_WEIGHTS)


def candidate_policies(task, label_mean, target_mean, target_scale, recent_path=None, dataset_key=None):
    """(name, policy source, one-line description, training file or None). Order = training order.

    recent_path: training file in which rows unseen in earlier rounds appear 1 + NEW_DATA_COPIES times.
    dataset_key: cap1.0 only for CAP_DATASETS (B); tail_pick only for C_DATASETS.
    """
    from team_sim.policy import render
    initial = (RSI / "harness" / "policy_initial.py").read_text(encoding="utf-8")
    pick = (RSI / "policies" / "policy_pick.py").read_text(encoding="utf-8")
    items = [("continue", initial, f"官方续训 {EPOCHS} 轮（参考做法）", None),
             ("pick", pick, f"续训 {EPOCHS} 轮，学习率线性降到一半，按公开验证集选最好的一轮", None)]
    if task == "classification":
        items += [("balanced", class_weighted(initial),
                   f"官方续训 {EPOCHS} 轮，按类别加权：每类在损失里的总份量相同（经验卡 {CARD}）", None),
                  ("pick+balanced", class_weighted(pick), f"选轮续训 + 按类别加权（经验卡 {CARD}）", None)]
    if task == "regression" and target_scale and dataset_key in CAP_DATASETS:
        items.append(("cap1.0", render(1.0, label_mean, target_mean, target_scale, epochs=EPOCHS),
                      f"续训 {EPOCHS} 轮，训练目标截断在本轮训练标签均值（{label_mean:.1f}）以内，评分仍用真实标签", None))
    if task == "regression" and dataset_key in C_DATASETS:
        items.append(("tail_pick", tail_weighted(pick),
                      f"选轮续训，低寿命（本批 Q25 以下）高估、高寿命（本批 Q75 以上）低估的平方误差乘 {C_TAIL_FACTOR}", None))
    if recent_path is not None:
        weight = 1 + NEW_DATA_COPIES
        if task == "classification":
            items.append(("recent+balanced", class_weighted(pick),
                          f"选轮续训 + 按类别加权 + 新样本每条按 {weight} 条计（经验卡 {CARD}）", recent_path))
        else:
            items.append(("recent+pick", pick, f"选轮续训，新样本每条按 {weight} 条计（经验卡 {CARD}）", recent_path))
    return items


# ---------------------------------------------------------------- C (v1.7): policies rendered from policy_pick.py
MSE_GRAD = ("    err = out[:, 0] - target\n"
            "    loss = np.sum(w * err ** 2)\n"
            "    return loss, (2 * w * err / len(target))[:, None]\n")


def tail_weighted(source, factor=C_TAIL_FACTOR):
    """The same policy whose regression loss multiplies the squared error by `factor` only for low-target
    overestimation (target <= batch Q25, prediction above) and high-target underestimation (target >= batch Q75,
    prediction below). Thresholds come from the training batch targets only."""
    if source.count(MSE_GRAD) != 1:
        raise ValueError("policy has no plain regression output_grad to replace")
    tail = ("    err = out[:, 0] - target\n"
            "    low = np.quantile(target, 0.25)\n"
            "    high = np.quantile(target, 0.75)\n"
            "    harmful = ((target <= low) & (err > 0)) | ((target >= high) & (err < 0))\n"
            f"    m = np.where(harmful, {float(factor)!r}, 1.0)\n"
            "    loss = np.sum(w * m * err ** 2)\n"
            "    return loss, (2 * w * m * err / len(target))[:, None]\n")
    return source.replace(MSE_GRAD, tail)


def mask_ranges(mask):
    """Half-open [start, stop) runs of True in a boolean mask, as a list of int pairs."""
    import numpy as np
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(a), int(b)) for a, b in zip(edges[0::2], edges[1::2])]


def new_row_weighted(source, ranges, train_rows, weight):
    """The same policy whose sample_weights give the rows in `ranges` (row positions in the training file, which is
    the order the frozen runner passes y in) `weight` times the weight of the other rows, normalised to mean one.
    If the runner ever passes a different number of rows, the policy falls back to uniform weights."""
    if source.count(UNIFORM_WEIGHTS) != 1:
        raise ValueError("policy has no uniform sample_weights to replace")
    if not ranges or any(not 0 <= a < b <= train_rows for a, b in ranges):
        raise ValueError("new-row ranges must be non-empty and inside the training file")
    body = ",\n".join(f"    ({a}, {b})" for a, b in ranges)
    weighted = (f"NEW_ROW_RANGES = (\n{body},\n)\n"
                f"TRAIN_ROWS = {int(train_rows)}\n"
                f"NEW_ROW_WEIGHT = {float(weight)!r}\n\n\n"
                "def sample_weights(y, task, num_classes):\n"
                "    w = np.ones(len(y))\n"
                "    if len(y) != TRAIN_ROWS:\n"
                "        return w\n"
                "    for start, stop in NEW_ROW_RANGES:\n"
                "        w[start:stop] = NEW_ROW_WEIGHT\n"
                "    return w / w.mean()\n")
    return source.replace(UNIFORM_WEIGHTS, weighted)


def c_new_row_candidates(ranges, train_rows):
    """(name, policy source, description, training file) for the C new-rows round: one per C_NEW_WEIGHTS."""
    pick = (RSI / "policies" / "policy_pick.py").read_text(encoding="utf-8")
    return [(f"c_new_x{weight}_pick", new_row_weighted(pick, ranges, train_rows, weight),
             f"选轮续训 {EPOCHS} 轮（学习率线性降到一半），本阶段新样本每条按 {weight} 倍权重（内存加权，不复制训练文件）",
             None)
            for weight in C_NEW_WEIGHTS]


# ---------------------------------------------------------------- new training rows across rounds
def row_key(identity):
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]


def load_seen(state_dir, name=SEEN_FILE):
    path = Path(state_dir) / name
    try:
        with gzip.open(path, "rt", encoding="ascii") as stream:
            return {line.strip() for line in stream if line.strip()}
    except (OSError, EOFError, UnicodeDecodeError):
        return set()


def save_seen(state_dir, keys, name=SEEN_FILE):
    with gzip.open(Path(state_dir) / name, "wt", encoding="ascii") as stream:
        stream.write("\n".join(sorted(keys)) + "\n")


def write_recent(train_path, new_keys, out_path, copies=NEW_DATA_COPIES):
    """Copy of the training file in which every new row appears 1 + copies times (copies get an id suffix,
    since sample IDs must be unique). Returns the path, or None when the file would be too large."""
    out_path = Path(out_path)
    total = Path(train_path).stat().st_size
    with open(train_path, "r", encoding="utf-8") as source, open(out_path, "w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            target.write(line if line.endswith("\n") else line + "\n")
            row = json.loads(line)
            if row_key(row["id"]) in new_keys:
                for n in range(1, copies + 1):
                    extra = json.dumps(dict(row, id=f"{row['id']}#recent{n}"), ensure_ascii=False) + "\n"
                    total += len(extra.encode("utf-8"))
                    if total > MAX_TRAIN_BYTES:
                        target.close()
                        out_path.unlink()
                        return None
                    target.write(extra)
    return str(out_path)


# ---------------------------------------------------------------- B: 3-bucket stage tracking & clean base helpers
def load_b_stages(state_dir):
    path = Path(state_dir) / B_STAGE_FILE
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            obj = json.load(stream)
        if isinstance(obj, dict) and "base_q40" in obj and "base_train_keys" in obj:
            return obj
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        pass
    return None


def save_b_stages(state_dir, state):
    path = Path(state_dir) / B_STAGE_FILE
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(state, stream, ensure_ascii=False, separators=(",", ":"))


def write_b_clean_base(train_path, base_keys, cutoff, out_path):
    """Write a filtered copy of the initial base training rows with answer <= cutoff.
    Returns (path_str, kept_count), or (None, 0) if fewer than B_MIN_CLEAN_BASE rows remain."""
    out_path = Path(out_path)
    kept_lines = []
    with open(train_path, "r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row_key(row["id"]) in base_keys and float(row["answer"]) <= cutoff:
                kept_lines.append(line if line.endswith("\n") else line + "\n")
    if len(kept_lines) < B_MIN_CLEAN_BASE:
        return None, 0
    out_path.write_text("".join(kept_lines), encoding="utf-8")
    return str(out_path), len(kept_lines)


def write_subset_jsonl(src_path, keep_keys, out_path):
    """Write rows from src_path whose row_key(id) is in keep_keys. Returns (path_str, count)."""
    out_path = Path(out_path)
    kept = []
    with open(src_path, "r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row_key(row["id"]) in keep_keys:
                kept.append(line if line.endswith("\n") else line + "\n")
    if not kept:
        return None, 0
    out_path.write_text("".join(kept), encoding="utf-8")
    return str(out_path), len(kept)


def write_b_stage_train(train_path, base_keys, base_cutoff, prev_stages, cur_keys, cur_mult, out_path):
    """Build a 3-bucket training file for B:
    - Bucket 1 (base_keys): filtered by answer <= base_cutoff (falls back to all base rows if < B_MIN_CLEAN_BASE)
    - Bucket 2 (prev_stages): every historical new stage replayed to ~B_REPLAY_SHARE * B_clean (capped at B_REPLAY_MAX_MULT)
    - Bucket 3 (cur_keys): current round's new stage replicated cur_mult times
    All duplicated IDs receive unique suffixes and never exceed MAX_TRAIN_BYTES.
    """
    out_path = Path(out_path)
    prev_lookup = {}
    for st in prev_stages:
        r_idx = int(st["round"])
        for k in st["keys"]:
            prev_lookup[k] = r_idx

    base_all, base_clean = [], []
    prev_rows = {}
    cur_rows, other_rows = [], []
    with open(train_path, "r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            k = row_key(row["id"])
            if k in base_keys:
                base_all.append(row)
                if float(row["answer"]) <= base_cutoff:
                    base_clean.append(row)
            elif k in prev_lookup:
                prev_rows.setdefault(prev_lookup[k], []).append(row)
            elif k in cur_keys:
                cur_rows.append(row)
            else:
                other_rows.append(row)

    selected_base = base_clean if len(base_clean) >= B_MIN_CLEAN_BASE else base_all
    b_clean = max(1, len(selected_base))
    if not cur_rows:
        return None, None

    prev_mults = {}
    for r_idx, rows in sorted(prev_rows.items()):
        if rows:
            prev_mults[r_idx] = max(2, min(B_REPLAY_MAX_MULT, int(round(B_REPLAY_SHARE * b_clean / len(rows)))))

    total_bytes = 0
    total_rows = 0
    with open(out_path, "w", encoding="utf-8") as target:
        def emit(obj):
            nonlocal total_bytes, total_rows
            text = json.dumps(obj, ensure_ascii=False) + "\n"
            size = len(text.encode("utf-8"))
            if total_bytes + size > MAX_TRAIN_BYTES:
                return False
            target.write(text)
            total_bytes += size
            total_rows += 1
            return True

        for row in selected_base + other_rows:
            if not emit(row):
                target.close()
                out_path.unlink(missing_ok=True)
                return None, None
        for r_idx in sorted(prev_rows):
            mult = prev_mults[r_idx]
            for row in prev_rows[r_idx]:
                if not emit(row):
                    target.close()
                    out_path.unlink(missing_ok=True)
                    return None, None
                for c in range(1, mult):
                    if not emit(dict(row, id=f"{row['id']}#p{r_idx}_{c}")):
                        break
        for row in cur_rows:
            if not emit(row):
                target.close()
                out_path.unlink(missing_ok=True)
                return None, None
            for c in range(1, cur_mult):
                if not emit(dict(row, id=f"{row['id']}#cur_{c}")):
                    break

    info = {
        "base_clean_rows": int(len(selected_base)),
        "base_filtered": bool(len(base_clean) >= B_MIN_CLEAN_BASE),
        "prev_stage_mults": {f"r{r:02d}": int(m) for r, m in prev_mults.items()},
        "cur_mult": int(cur_mult),
        "total_rows": int(total_rows),
    }
    return str(out_path), info


def train_same_period_calibration(parent_ckpt, tr, new_mask, round_index, out_dir):
    """Borrow teammate's 20-step same-period calibration (a_same_period.py) as an extra classification candidate.

    Uses the frozen Qwen card rule: if new rows cover <= 2 classes and account for <= 10% of the training pool,
    sample uniformly from old + new rows (history_mix); otherwise sample only from new rows (recent_only).
    """
    import numpy as np
    from baselines.model import Model

    new_mask = np.asarray(new_mask, dtype=bool)
    new_indices = np.flatnonzero(new_mask)
    if not len(new_indices):
        return None
    old_indices = np.flatnonzero(~new_mask)
    new_labels = tr["y"][new_indices]
    coverage = int(np.unique(new_labels).size)
    if coverage <= 2 and 10 * len(new_indices) <= len(old_indices) + len(new_indices):
        action = "history_mix"
        sample_pool = np.concatenate([old_indices, new_indices]).astype(np.intp)
    else:
        action = "recent_only"
        sample_pool = new_indices.astype(np.intp)

    model = Model.load(str(parent_ckpt))
    draws = CALIBRATION_DRAWS if model.meta["batch_size"] == CALIBRATION_DRAWS else int(model.meta["batch_size"])
    if not 1 <= draws <= 4096:
        raise ValueError(f"unsupported calibration batch_size: {draws}")
    rng = np.random.default_rng(np.random.SeedSequence([CALIBRATION_SEED, int(round_index), int(model.meta["seed"])]))
    initial_steps = model.meta["steps"]
    x, y = tr["x"], tr["y"]
    for _ in range(CALIBRATION_UPDATES):
        draw = (rng.random(draws) * len(sample_pool)).astype(np.intp)
        rows = sample_pool[draw]
        model.fit(x[rows], y[rows], 1)
    if model.meta["steps"] != initial_steps + CALIBRATION_UPDATES:
        raise ValueError("unexpected number of calibration updates")

    out_dir = Path(out_dir)
    if out_dir.exists() or out_dir.is_symlink():
        raise ValueError("calibration output must be a new directory")
    out_dir.mkdir(parents=True)
    ckpt_path = out_dir / "checkpoint.npz"
    model.save(str(ckpt_path))
    info = {
        "action": action,
        "new_rows": int(len(new_indices)),
        "old_rows": int(len(old_indices)),
        "released_classes": coverage,
        "updates": CALIBRATION_UPDATES,
        "draws_per_update": draws,
    }
    return ckpt_path, info


# ---------------------------------------------------------------- evaluation
def evaluate(task, num_classes, y, predictions, with_nasa=False):
    from harness.metrics import classification_metrics, regression_metrics
    if task == "classification":
        return classification_metrics(y, predictions, num_classes)
    return regression_metrics(y, predictions, with_nasa=with_nasa)


def better(task, a, b):
    return a > b if task == "classification" else a < b


def not_worse(new, old, tolerance):
    """Lower-is-better metric: new may exceed old by at most `tolerance` (relative)."""
    return new <= old * (1 + tolerance)


def predict_array(checkpoint, x):
    from baselines.model import Model
    model = Model.load(str(checkpoint))
    out = model.predict(x)
    return out.argmax(axis=1) if model.meta["task"] == "classification" else out


def decide(task, num_classes, y, pool, round_index, c_guards=False):
    """pool: {name: predictions}; "parent" must be in it. Returns (choice, table).
    c_guards (C only): the NASA score may worsen by at most C_NASA_GUARD as well."""
    from harness.gate import gas_bootstrap_probabilities, probability_better
    primary = PRIMARY[task]
    guard_name, guard_tol = GUARD[task]
    nasa = bool(c_guards) and task == "regression"
    metrics = {name: evaluate(task, num_classes, y, pred, with_nasa=nasa) for name, pred in pool.items()}
    base = metrics["parent"]
    table = {"parent": {"metrics": metrics["parent"]}}
    eligible = []
    gas_probabilities = None
    if task == "classification" and num_classes == 6 and primary == "macro_f1":
        gas_probabilities = gas_bootstrap_probabilities(y, pool, RESAMPLES, SEED + round_index)
    for name, pred in pool.items():
        if name == "parent":
            continue
        if gas_probabilities is None:
            p = probability_better(task, primary, y, pred, pool["parent"], num_classes, mode="sample",
                                   resamples=RESAMPLES, seed=SEED + round_index)
        else:
            p = gas_probabilities[name]
        g_new, g_old = metrics[name][guard_name], base[guard_name]
        if task == "classification":
            guard_ok = g_new >= g_old * (1 - guard_tol)
        else:
            guard_ok = g_new <= g_old * (1 + guard_tol)
        if nasa:
            nasa_ok = not_worse(metrics[name]["nasa_score"], base["nasa_score"], C_NASA_GUARD)
            guard_ok = guard_ok and nasa_ok
        passes = p >= ADOPT_PROBABILITY and guard_ok and better(task, metrics[name][primary], base[primary])
        table[name] = {"metrics": metrics[name], "p_better_than_parent": round(p, 4), "guard_ok": guard_ok,
                       "passes": passes}
        if nasa:
            table[name]["nasa_ok"] = nasa_ok
        if passes:
            eligible.append(name)
    if not eligible:
        return "parent", table
    best = eligible[0]
    for name in eligible[1:]:
        if better(task, metrics[name][primary], metrics[best][primary]):
            best = name
    return best, table


# ---------------------------------------------------------------- the one model call per round
def decide_on_new_rows(task, num_classes, y, pool, round_index, new_mask, stage_masks=None, base_mask=None,
                       c_guards=False):
    """Like decide(), but judged on the validation rows that are new in this stage (new_mask): a candidate must be
    better than the parent there with probability >= ADOPT_PROBABILITY and in point estimate, its metric on the
    initial/older validation rows may worsen by at most OLD_ROWS_GUARD, and (when stage_masks is provided) its
    metric on EACH historical new-stage slice (>= MIN_NEW_VALIDATION rows) may worsen by at most STAGE_ROWS_GUARD.
    c_guards (C only): in addition the NASA score on all validation rows may worsen by at most C_NASA_GUARD,
    and the MAE on all validation rows by at most C_MAE_GUARD_NEW.
    Returns (choice, table)."""
    import numpy as np
    from harness.gate import probability_better
    primary = PRIMARY[task]
    nasa = bool(c_guards) and task == "regression"
    new_mask = np.asarray(new_mask, dtype=bool)
    old_mask = np.asarray(base_mask, dtype=bool) if base_mask is not None else ~new_mask
    y_new, y_old = y[new_mask], y[old_mask]
    metrics = {name: evaluate(task, num_classes, y, pred, with_nasa=nasa) for name, pred in pool.items()}
    on_new = {name: evaluate(task, num_classes, y_new, pred[new_mask], with_nasa=nasa) for name, pred in pool.items()}
    on_old = {name: (evaluate(task, num_classes, y_old, pred[old_mask], with_nasa=nasa) if old_mask.any() else None)
              for name, pred in pool.items()}

    active_stages = {}
    if stage_masks:
        for s_name, s_mask in stage_masks.items():
            sm = np.asarray(s_mask, dtype=bool)
            if int(sm.sum()) >= MIN_NEW_VALIDATION:
                active_stages[str(s_name)] = sm
    on_stages = {
        name: {s_name: evaluate(task, num_classes, y[sm], pred[sm]) for s_name, sm in active_stages.items()}
        for name, pred in pool.items()
    }

    parent_entry = {"metrics": metrics["parent"], "new_rows": on_new["parent"], "old_rows": on_old["parent"]}
    if active_stages:
        parent_entry["prev_stages"] = on_stages["parent"]
    table = {"parent": parent_entry}
    eligible = []
    for name, pred in pool.items():
        if name == "parent":
            continue
        p = float(probability_better(task, primary, y_new, pred[new_mask], pool["parent"][new_mask], num_classes,
                                     mode="sample", resamples=RESAMPLES, seed=SEED + round_index))
        failed_guards = []
        base_tol = BASE_OLD_GUARD if base_mask is not None else OLD_ROWS_GUARD
        if on_old[name] is None:
            base_ok = True
        elif task == "classification":
            base_ok = bool(on_old[name][primary] >= on_old["parent"][primary] * (1 - base_tol))
        else:
            base_ok = bool(on_old[name][primary] <= on_old["parent"][primary] * (1 + base_tol))
        if not base_ok:
            failed_guards.append("base_old_rows")

        for s_name, sm in active_stages.items():
            cand_val = float(on_stages[name][s_name][primary])
            par_val = float(on_stages["parent"][s_name][primary])
            n_s = int(sm.sum())
            if task == "classification":
                s_ok = cand_val >= par_val * (1 - STAGE_ROWS_GUARD)
            else:
                if n_s >= STAGE_SMALL_MIN_ROWS:
                    limit = max(par_val * (1 + STAGE_ROWS_GUARD), par_val + 25.0)
                else:
                    static_val = (float(on_stages["static"][s_name][primary])
                                  if "static" in on_stages and s_name in on_stages["static"] else None)
                    if static_val is not None and par_val < static_val:
                        limit = max(par_val * (1 + STAGE_ROWS_GUARD),
                                    par_val + (1.0 - STAGE_GAIN_RETAIN) * (static_val - par_val))
                    else:
                        limit = max(par_val * (1 + STAGE_ROWS_GUARD), par_val + 45.0)
                s_ok = cand_val <= limit
            if not s_ok:
                failed_guards.append(s_name)

        if nasa:
            nasa_ok = not_worse(metrics[name]["nasa_score"], metrics["parent"]["nasa_score"], C_NASA_GUARD)
            mae_ok = not_worse(metrics[name]["mae"], metrics["parent"]["mae"], C_MAE_GUARD_NEW)
            if not nasa_ok:
                failed_guards.append("nasa_score")
            if not mae_ok:
                failed_guards.append("mae")

        guard_ok = len(failed_guards) == 0
        passes = bool(name != "static" and p >= ADOPT_PROBABILITY and guard_ok
                      and better(task, on_new[name][primary], on_new["parent"][primary]))
        entry = {"metrics": metrics[name], "new_rows": on_new[name], "old_rows": on_old[name],
                 "p_better_than_parent": round(p, 4), "guard_ok": guard_ok, "passes": passes}
        if nasa:
            entry.update(nasa_ok=nasa_ok, mae_ok=mae_ok)
        if active_stages:
            entry["prev_stages"] = on_stages[name]
        if failed_guards:
            entry["failed_guards"] = failed_guards
        table[name] = entry
        if passes:
            eligible.append(name)
    if not eligible:
        return "parent", table
    best = eligible[0]
    for name in eligible[1:]:
        if better(task, on_new[name][primary], on_new[best][primary]):
            best = name
    return best, table


def ask_model(rnd, summary):
    system = ("你是工业模型自进化系统的上线审阅者。系统已用固定规则（配对 bootstrap，候选以至少 90% 的概率"
              "优于父模型且护栏不破才上线）给出本轮决定。请审阅数据，只回复 JSON："
              '{"agree": true 或 false, "reason": "一句中文理由"}。你只能否决上线，不能要求上线规则以外的模型。')
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(summary, ensure_ascii=False, default=str)}]
    limit = max(1, min(400, int(rnd.max_output_tokens)))
    try:
        receipt = rnd.model(messages, max_tokens=limit, temperature=0, enable_thinking=False)
    except Exception as error:      # option rejected or provider error: retry once with plain options
        if "OUTCOME_UNKNOWN" in str(getattr(error, "code", "")) or "OUTCOME_UNKNOWN" in str(error):
            raise
        log(f"model call with enable_thinking=False failed ({type(error).__name__}: {error}); retrying plain")
        receipt = rnd.model(messages, max_tokens=limit, temperature=0)
    text = receipt.text or ""
    verdict = {"agree": True, "reason": "", "raw": text[:500], "call_id": receipt.call_id}
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        parsed = json.loads(text[start:end])
        verdict["agree"] = bool(parsed.get("agree", True))
        verdict["reason"] = str(parsed.get("reason", ""))[:300]
    except (ValueError, json.JSONDecodeError):
        verdict["reason"] = text.strip()[:300]
    return verdict


# ---------------------------------------------------------------- one round
def train(rnd):
    import numpy as np
    from baselines.model import Model
    from harness import runner
    from harness.dataio import load_dataset

    started = time.time()
    wall = float(rnd.wall_seconds) if rnd.wall_seconds else 1800.0
    train_budget = started + 0.5 * wall
    work = Path(os.environ.get("CONTEST_WORK", "/workspace")) / f"rsi-round-{rnd.round_index:02d}"
    work.mkdir(parents=True, exist_ok=True)
    log(f"dataset {rnd.dataset_key} round {rnd.round_index} task {rnd.task.get('task')} wall {wall:.0f}s")

    try:
        history = rnd.history()
    except Exception as error:
        log(f"history unavailable: {error}")
        history = []
    state_dir = rnd.state_workspace(work / "state")
    memory_path = state_dir / "memory.json"
    try:
        memory = json.loads(memory_path.read_text(encoding="utf-8")) if memory_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        memory = {}
    static_id = memory.get("static_artifact_id") or rnd.parent.artifact_id
    if rnd.dataset_key == "C" and rnd.round_index > 1 and not memory.get("static_artifact_id"):
        static_id = None

    previous_root = os.environ.get("CONTEST_PREVIOUS", "/previous")
    parent_rel = rnd.parent.descriptor["checkpoint_paths"][0]
    parent_ckpt = rnd.parent.path(parent_rel, root=previous_root)
    parent = Model.load(str(parent_ckpt))
    task, classes = parent.meta["task"], parent.meta["classes"]
    num_classes = len(classes)
    train_path, validation_path = rnd.data.train_path, rnd.data.validation_path
    c_mode = rnd.dataset_key in C_DATASETS and task == "regression"
    c_reg_mode = False
    if c_mode and os.environ.get("ARS_C_REG_ADAPTER", "1") != "0":
        from baselines.c_reg_adapter import parse_c_feature_indices
        c_reg_mode = parse_c_feature_indices(parent.meta["paths"]) is not None
    # The C adapter trains directly on these arrays. No downstream trainer reopens its NPZ.
    cache = None if c_reg_mode else work / "cache"
    tr = load_dataset(train_path, task, classes, parent.meta["paths"], cache_dir=cache)
    va = load_dataset(validation_path, task, classes, parent.meta["paths"], cache_dir=cache)
    label_mean = float(np.mean(tr["y"])) if task == "regression" else 0.0

    # New training rows = rows whose id did not appear in the training data of earlier rounds (/state).
    keys = [row_key(identity) for identity in tr["ids"]]
    seen = load_seen(state_dir)
    new_mask = np.array([key not in seen for key in keys]) if seen else np.zeros(len(keys), dtype=bool)
    new_keys = {key for key, new in zip(keys, new_mask) if new}
    val_keys = [row_key(identity) for identity in va["ids"]]
    seen_val = load_seen(state_dir, SEEN_VAL_FILE)
    val_new_mask = (np.array([key not in seen_val for key in val_keys]) if seen_val
                    else np.zeros(len(val_keys), dtype=bool))
    # v1.6 (A default): dual-view physics-invariant drift adapter (81fad13); default enabled unless ARS_A_DRIFT_ADAPTER=0.
    gas_drift_mode = (rnd.dataset_key == "A" and task == "classification"
                      and os.environ.get("ARS_A_DRIFT_ADAPTER", "1") == "1")
    # v1.5 (B only): 3-bucket stage tracking (base / prev_stages / cur_stage), unified q40 clean base with
    # adaptive cutoff, historical stage replay + independent per-stage validation guards, and 2x2 candidates.
    # v1.7 (C only): B-style new-rows loop with in-memory weights (c_new_x5/15/30_pick) and NASA/MAE guards.
    b_mode = rnd.dataset_key in NEW_ROW_DATASETS and task == "regression"
    b_state = load_b_stages(state_dir) if b_mode else None
    new_rows_mode = (b_mode and (b_state is not None or bool(seen))) or (c_mode and not c_reg_mode and bool(seen))
    b_clean_base_path, b_clean_base_rows, b_base_cutoff = None, 0, None
    b_stage_files = []           # [(tier, train_file, info), ...]
    b_val_new_path = None
    b_prev_val_masks = {}
    b_base_val_mask = None
    b_stage_plan = None
    c_ranges = []

    if b_mode:
        if b_state is None and not seen:
            # Round 1: initialize Bucket 1 (base) and compute base_q40
            base_q40 = float(np.quantile(tr["y"], B_BASE_QUANTILE))
            b_base_cutoff = base_q40
            base_train_keys = set(keys)
            base_val_keys = set(val_keys)
            try:
                b_clean_base_path, b_clean_base_rows = write_b_clean_base(
                    train_path, base_train_keys, base_q40, work / "train_clean_q40.jsonl"
                )
            except Exception as error:
                log(f"B clean base file failed: {type(error).__name__}: {error}")
            save_b_stages(state_dir, {
                "base_q40": base_q40,
                "base_train_keys": sorted(base_train_keys),
                "base_val_keys": sorted(base_val_keys),
                "train_stages": [],
                "val_stages": [],
            })
        else:
            if b_state is None:
                # Defensive fallback if state had seen_train_ids without b_stage_state
                b_state = {
                    "base_q40": float(np.quantile(tr["y"], B_BASE_QUANTILE)),
                    "base_train_keys": sorted(seen),
                    "base_val_keys": sorted(seen_val),
                    "train_stages": [],
                    "val_stages": [],
                }
            base_train_keys = set(b_state["base_train_keys"])
            base_val_keys = set(b_state["base_val_keys"])
            prev_train_stages = list(b_state.get("train_stages", []))
            prev_val_stages = list(b_state.get("val_stages", []))

            known_train = set(base_train_keys)
            for st in prev_train_stages:
                known_train.update(st["keys"])
            known_val = set(base_val_keys)
            for st in prev_val_stages:
                known_val.update(st["keys"])

            new_mask = np.array([k not in known_train for k in keys], dtype=bool)
            new_keys = {k for k, m in zip(keys, new_mask) if m}
            val_new_mask = np.array([k not in known_val for k in val_keys], dtype=bool)
            val_new_keys = {k for k, m in zip(val_keys, val_new_mask) if m}

            b_base_val_mask = np.array([k in base_val_keys for k in val_keys], dtype=bool)
            for st in prev_val_stages:
                sk = set(st["keys"])
                b_prev_val_masks[f"stage_r{int(st['round']):02d}"] = np.array([k in sk for k in val_keys], dtype=bool)

            stage_max_ys = [float(st.get("max_y", 0.0)) for st in prev_train_stages]
            if new_mask.any():
                stage_max_ys.append(float(np.max(tr["y"][new_mask])))
            b_base_cutoff = max([float(b_state["base_q40"])] + stage_max_ys)

            # Persist updated 3-bucket state for subsequent rounds
            next_train_stages = list(prev_train_stages)
            if new_keys:
                next_train_stages.append({
                    "round": int(rnd.round_index),
                    "keys": sorted(new_keys),
                    "max_y": float(np.max(tr["y"][new_mask])),
                })
            next_val_stages = list(prev_val_stages)
            if val_new_keys:
                next_val_stages.append({
                    "round": int(rnd.round_index),
                    "keys": sorted(val_new_keys),
                })
            save_b_stages(state_dir, {
                "base_q40": float(b_state["base_q40"]),
                "base_train_keys": sorted(base_train_keys),
                "base_val_keys": sorted(base_val_keys),
                "train_stages": next_train_stages,
                "val_stages": next_val_stages,
            })

            if new_keys:
                # Estimate clean base count to compute adaptive multipliers for s20 / s50
                base_mask_tr = np.array([k in base_train_keys for k in keys], dtype=bool)
                clean_count = int(np.sum(base_mask_tr & (tr["y"] <= b_base_cutoff)))
                b_clean_est = clean_count if clean_count >= B_MIN_CLEAN_BASE else max(1, int(np.sum(base_mask_tr)))
                n_cur = len(new_keys)
                mults = []
                for idx_tier, (tier, share, cap_m) in enumerate(B_STAGE_SHARES):
                    raw_m = int(round(share * b_clean_est / n_cur))
                    if idx_tier == 0:
                        m = max(2, min(cap_m, raw_m))
                    else:
                        m = max(mults[-1][1] + 5, min(cap_m, raw_m))
                    mults.append((tier, m))
                for tier, cur_mult in mults:
                    try:
                        path, info = write_b_stage_train(
                            train_path, base_train_keys, b_base_cutoff, prev_train_stages,
                            new_keys, cur_mult, work / f"train_{tier}.jsonl"
                        )
                        if path:
                            b_stage_files.append((tier, path, info))
                    except Exception as error:
                        log(f"B stage file {tier} failed: {type(error).__name__}: {error}")
                if b_stage_files:
                    b_stage_plan = {
                        "base_q40": round(float(b_state["base_q40"]), 3),
                        "base_cutoff": round(float(b_base_cutoff), 3),
                        "base_clean_rows": int(b_stage_files[0][2]["base_clean_rows"]),
                        "prev_stage_mults": b_stage_files[0][2]["prev_stage_mults"],
                        "tiers": {t: int(inf["cur_mult"]) for t, _, inf in b_stage_files},
                    }
            if int(val_new_mask.sum()) >= MIN_NEW_VALIDATION:
                try:
                    b_val_new_path, _ = write_subset_jsonl(validation_path, val_new_keys, work / "val_cur_new.jsonl")
                except Exception as error:
                    log(f"B new validation subset file failed: {type(error).__name__}: {error}")

    judge_on_new = new_rows_mode and int(val_new_mask.sum()) >= MIN_NEW_VALIDATION
    recent_path = None
    if c_mode and new_rows_mode and seen and 0 < len(new_keys) < len(keys):
        try:
            c_ranges = mask_ranges(new_mask)          # C: in-memory weights, no copied training file
            if len(c_ranges) > C_MAX_RANGES:
                log(f"{len(c_ranges)} new-row ranges exceed {C_MAX_RANGES}: no weighted candidates")
                c_ranges = []
        except Exception as error:
            log(f"C new-row ranges failed: {type(error).__name__}: {error}")
    elif not b_mode and not c_mode and not gas_drift_mode and seen and 0 < len(new_keys) < len(keys):
        try:
            recent_path = write_recent(train_path, new_keys, work / "train_recent.jsonl")
        except Exception as error:
            log(f"new-data training file failed: {type(error).__name__}: {error}")
    data = {"train_rows": len(keys), "train_new_rows": int(new_mask.sum()) if (seen or b_state is not None) else None,
            "validation_rows": int(len(va["y"])),
            "validation_new_rows": int(val_new_mask.sum()) if (seen_val or b_state is not None) else None,
            "recent_candidates": (bool(seen and 0 < len(new_keys) < len(keys)) if (gas_drift_mode or c_reg_mode)
                                  else (recent_path is not None or bool(b_stage_files) or bool(c_ranges)))}
    if c_mode and not c_reg_mode:
        data["new_row_ranges"] = len(c_ranges)
    if b_base_cutoff is not None:
        data["b_base_cutoff"] = round(float(b_base_cutoff), 3)
    if b_clean_base_rows:
        data["b_clean_base_rows"] = int(b_clean_base_rows)
    if b_stage_plan:
        data["b_stage_plan"] = b_stage_plan
    if task == "regression":
        data["train_label_mean"] = round(label_mean, 3)
        if new_mask.any():
            data["new_label_mean"] = round(float(np.mean(tr["y"][new_mask])), 3)
        if val_new_mask.any():
            data["new_validation_label_mean"] = round(float(np.mean(va["y"][val_new_mask])), 3)
    arrival_rounds = None
    if gas_drift_mode:
        from harness.a_drift_adapter import load_arrival_rounds, save_arrival_rounds
        arrival_map = load_arrival_rounds(state_dir)
        for key in keys:
            if key not in arrival_map:
                arrival_map[key] = 1 if key in seen else int(rnd.round_index)
        arrival_rounds = [arrival_map[key] for key in keys]
        save_arrival_rounds(state_dir, arrival_map)
    if not c_reg_mode or not seen or new_mask.any():
        save_seen(state_dir, seen | set(keys))
    if not c_reg_mode or not seen_val or val_new_mask.any():
        save_seen(state_dir, seen_val | set(val_keys), SEEN_VAL_FILE)
    log(f"rows train {data['train_rows']} (new {data['train_new_rows']}) validation {data['validation_rows']} "
        f"(new {data['validation_new_rows']})")

    if gas_drift_mode:
        parent_preds = parent.predict(va["x"]).argmax(axis=1)
    else:
        parent_preds = parent.predict(va["x"]) if c_reg_mode else predict_array(parent_ckpt, va["x"])
    pool = {"parent": parent_preds}
    checkpoints = {"parent": parent_ckpt}
    notes = {"parent": "父模型（上一轮选定的模型）"}
    candidates = []
    if gas_drift_mode:
        from harness.a_drift_adapter import decide_gas_drift, train_gas_drift_candidates
        c_ckpts, c_pool, c_notes, drift_diag = train_gas_drift_candidates(
            parent_ckpt, tr, va, arrival_rounds, val_new_mask,
            rnd.round_index, work, train_budget,
            has_new_train=bool(new_mask.any()),
            has_new_val=bool(val_new_mask.any()),
            seed=SEED,
            parent_model=parent,
        )
        checkpoints.update(c_ckpts)
        pool.update(c_pool)
        notes.update(c_notes)
        data["gas_drift_adapter"] = drift_diag
        log(f"A drift adapter ({drift_diag['regime']}, batches={drift_diag['n_arrival_batches']}, "
            f"skipped={drift_diag['skipped_no_new_data']}): trained {sorted(c_pool)}")
    elif c_reg_mode:
        from harness.c_reg_adapter import decide_c_reg, train_c_reg_candidates
        if seen and not new_mask.any() and not val_new_mask.any():
            c_res = ({}, {}, {}, {"mode": "c_reg_adapter", "skipped_no_new_data": True,
                                  "seconds": 0, "candidates": []})
        elif time.time() >= train_budget:
            c_res = ({}, {}, {}, {"mode": "c_reg_adapter", "skipped_no_new_data": False,
                                  "skipped_no_training_budget": True, "seconds": 0, "candidates": []})
        else:
            c_res = train_c_reg_candidates(
                parent_ckpt, tr, va, new_mask, rnd.round_index, work, train_budget,
                has_seen=bool(seen), has_new_train=bool(new_mask.any()), seed=SEED, parent_model=parent,
            )
        if c_res is not None:
            c_ckpts, c_pool, c_notes, c_diag = c_res
            checkpoints.update(c_ckpts)
            pool.update(c_pool)
            notes.update(c_notes)
            data["c_reg_adapter"] = c_diag
            log(f"C reg adapter (skipped={c_diag['skipped_no_new_data']}, "
                f"regimes={c_diag.get('n_regimes')}): trained {sorted(c_pool)} in {c_diag['seconds']}s")
    else:
        if new_rows_mode and c_mode:
            c_val_new_path = None
            raw_cands = c_new_row_candidates(c_ranges, len(keys)) if c_ranges else []
            if not raw_cands:
                log("no new training rows: keep the parent without training")
            else:
                if judge_on_new and C_PICK_ON_NEW_VALIDATION:
                    from harness.dataio import write_subset
                    new_val_ids = [identity for identity, new in zip(va["ids"], val_new_mask) if new]
                    c_val_new_path = str(write_subset(validation_path, new_val_ids, work / "validation_new.jsonl"))
                    data["epoch_selection"] = "new_validation_rows"
                candidates = [(n, s, nt, tf, c_val_new_path) for n, s, nt, tf in raw_cands]
        elif new_rows_mode:
            initial = (RSI / "harness" / "policy_initial.py").read_text(encoding="utf-8")
            pick_src = (RSI / "policies" / "policy_pick.py").read_text(encoding="utf-8")
            pick_val = b_val_new_path if (judge_on_new and b_val_new_path) else None
            for tier, path, info in b_stage_files:
                replay_note = (f"，历史阶段回放 {info['prev_stage_mults']}" if info["prev_stage_mults"] else "")
                candidates.append((
                    f"{tier}_cont", initial,
                    f"固定步长续训 {EPOCHS} 轮，清洗底座（≤{b_base_cutoff:.0f}）+ 本阶段新样本 ×{info['cur_mult']}{replay_note}",
                    path, None,
                ))
                candidates.append((
                    f"{tier}_pick", pick_src,
                    f"学习率减半衰减 + 按{'新验证集' if pick_val else '验证集'}选轮，清洗底座（≤{b_base_cutoff:.0f}）+ 本阶段新样本 ×{info['cur_mult']}{replay_note}",
                    path, pick_val,
                ))
            if not candidates:
                log("no new training rows: keep the parent without training")
        else:
            raw_cands = candidate_policies(task, label_mean, parent.meta["target_mean"], parent.meta["target_scale"],
                                           recent_path=recent_path, dataset_key=rnd.dataset_key)
            candidates = [(n, s, nt, tf, None) for n, s, nt, tf in raw_cands]
            if b_mode and b_clean_base_path:
                initial = (RSI / "harness" / "policy_initial.py").read_text(encoding="utf-8")
                pick_src = (RSI / "policies" / "policy_pick.py").read_text(encoding="utf-8")
                candidates += [
                    ("clean_q40_cont", initial,
                     f"剔除初始训练集 >40% 分位（>{b_base_cutoff:.0f}）超长健康行后官方续训 {EPOCHS} 轮（保留 {b_clean_base_rows} 条）",
                     b_clean_base_path, None),
                    ("clean_q40_pick", pick_src,
                     f"剔除初始训练集 >40% 分位（>{b_base_cutoff:.0f}）后衰减学习率选轮续训（保留 {b_clean_base_rows} 条）",
                     b_clean_base_path, None),
                ]
        for name, source, note, train_file, val_file in candidates:
            if time.time() > train_budget:
                log(f"time budget reached; skip candidate {name}")
                break
            policy_path = work / "policies" / f"{name}.py"
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            policy_path.write_text(source, encoding="utf-8")
            out = work / "candidates" / name
            try:
                runner.train(str(policy_path), str(parent_ckpt), train_file or train_path, val_file or validation_path, str(out),
                             stage_id=f"r{rnd.round_index:02d}-{name}", max_epochs=MAX_EPOCHS, cache_dir=str(cache))
                checkpoints[name] = out / "checkpoint.npz"
                pool[name] = predict_array(checkpoints[name], va["x"])
                notes[name] = note
            except Exception as error:
                log(f"candidate {name} failed: {type(error).__name__}: {error}")

        if (rnd.dataset_key in SAME_PERIOD_DATASETS and task == "classification"
                and seen and 0 < int(new_mask.sum()) < len(keys)):
            if time.time() > train_budget:
                log("time budget reached; skip candidate same_period")
            else:
                try:
                    cal = train_same_period_calibration(parent_ckpt, tr, new_mask, rnd.round_index,
                                                        work / "candidates" / "same_period")
                    if cal is not None:
                        cal_ckpt, cal_info = cal
                        checkpoints["same_period"] = cal_ckpt
                        pool["same_period"] = predict_array(cal_ckpt, va["x"])
                        mix_desc = "新老混抽" if cal_info["action"] == "history_mix" else "仅抽新样本"
                        notes["same_period"] = (
                            f"同期校准 {cal_info['updates']} 步（{cal_info['action']}/{mix_desc}，"
                            f"新样本 {cal_info['new_rows']} 条覆盖 {cal_info['released_classes']} 类，"
                            f"每步有放回抽 {cal_info['draws_per_update']} 条）"
                        )
                        data["same_period_calibration"] = cal_info
                        log(f"same_period candidate ({cal_info['action']}): new={cal_info['new_rows']} "
                            f"old={cal_info['old_rows']} classes={cal_info['released_classes']}")
                except Exception as error:
                    log(f"candidate same_period failed: {type(error).__name__}: {error}")

    if (static_id != rnd.parent.artifact_id
            and (not new_rows_mode or (b_mode and judge_on_new))
            and any(a.get("artifact_id") == static_id for a in rnd.artifacts)):
        try:
            static_root = rnd.restore_artifact(static_id, work / "static")
            static_desc = next(a for a in rnd.artifacts if a.get("artifact_id") == static_id)["artifact"]
            checkpoints["static"] = static_root / static_desc["checkpoint_paths"][0]
            pool["static"] = predict_array(checkpoints["static"], va["x"])
            notes["static"] = ("静态基线（第 1 轮官方模型，仅作参考与护栏对照）"
                               if new_rows_mode else "静态基线（第 1 轮的官方模型），用于回滚")
        except Exception as error:
            log(f"static baseline unavailable: {type(error).__name__}: {error}")

    primary = PRIMARY[task]
    if gas_drift_mode:
        choice, table, rule, judged_on = decide_gas_drift(
            num_classes, va["y"], pool, val_new_mask, rnd.round_index,
            adopt_prob=ADOPT_PROBABILITY, guard_tol=GUARD["classification"][1],
            resamples=RESAMPLES, seed=SEED,
        )
    elif c_reg_mode:
        choice, table, rule, judged_on = decide_c_reg(
            va["y"], pool, val_new_mask, rnd.round_index,
            adopt_prob=ADOPT_PROBABILITY, resamples=RESAMPLES, seed=SEED,
        )
    elif judge_on_new:
        choice, table = decide_on_new_rows(
            task, num_classes, va["y"], pool, rnd.round_index, val_new_mask,
            stage_masks=b_prev_val_masks if b_mode else None,
            base_mask=b_base_val_mask if b_mode else None,
            c_guards=c_mode,
        )
        if c_mode:
            rule = (f"本阶段有 {int(val_new_mask.sum())} 条新验证样本：候选须在这些新样本上以 ≥90% 概率优于父模型且点估计更好，"
                    f"同时在老验证样本上 {primary} 变差不超过 {OLD_ROWS_GUARD:.0%}"
                    f"、全验证集 NASA 分数变差不超过 {C_NASA_GUARD:.0%}、MAE 变差不超过 {C_MAE_GUARD_NEW:.0%}，才上线；否则保留父模型")
        else:
            guarded_stages = [k for k, m in b_prev_val_masks.items() if int(m.sum()) >= MIN_NEW_VALIDATION] if b_mode else []
            stage_note = (f"，且历史新阶段 {guarded_stages} 各自独立护栏通过（退化 ≤{STAGE_ROWS_GUARD:.0%} 或小样本保留 ≥{STAGE_GAIN_RETAIN:.0%} 相对静态基线收益）"
                          if guarded_stages else "")
            rule = (f"本阶段有 {int(val_new_mask.sum())} 条新验证样本：候选须在这些新样本上以 ≥90% 概率优于父模型且点估计更好，"
                    f"同时初始底座验证样本 {primary} 变差不超过 {(BASE_OLD_GUARD if b_mode else OLD_ROWS_GUARD):.0%}{stage_note}，才上线；否则保留父模型")
        judged_on = "new_validation_rows"
    else:
        choice, table = decide(task, num_classes, va["y"], pool, rnd.round_index, c_guards=c_mode)
        rule = "候选以 ≥90% 概率优于父模型、护栏不破且点估计更好才上线；否则保留父模型"
        if c_mode:
            rule = (f"候选以 ≥90% 概率优于父模型、MAE 变差 ≤{GUARD[task][1]:.0%} 且 NASA 变差 ≤{C_NASA_GUARD:.0%}、"
                    "点估计更好才上线；否则保留父模型")
        if new_rows_mode and not candidates:
            rule = "本轮训练集没有新样本：不训练，保留父模型"
        judged_on = "all_validation_rows"

    def brief(name):
        row = {"what": notes[name], primary: round(float(table[name]["metrics"][primary]), 6)}
        if c_mode and "mae" in table[name]["metrics"]:
            row["mae"] = round(float(table[name]["metrics"]["mae"]), 6)
        if c_mode and "nasa_score" in table[name]["metrics"]:
            row["nasa_score"] = round(float(table[name]["metrics"]["nasa_score"]), 2)
        for key in ("p_better_than_parent", "p_new_better_than_parent", "arrival_reference",
                    "p_new_better_than_reference", "old_upper_error_p95", "old_upper_error_p95_reference", "correct", "correct_floor",
                    "correct_floor_ok", "guard_ok", "old_guard_ok", "nasa_ok", "mae_ok", "passed_gate", "passes"):
            if key in table[name]:
                row[key] = table[name][key]
        for key in ("new_rows", "old_rows"):
            if table[name].get(key):
                row[f"{primary}_{key}"] = round(float(table[name][key][primary]), 6)
                if c_mode and "mae" in table[name][key]:
                    row[f"mae_{key}"] = round(float(table[name][key]["mae"]), 6)
                if c_mode and "nasa_score" in table[name][key]:
                    row[f"nasa_{key}"] = round(float(table[name][key]["nasa_score"]), 2)
        if table[name].get("prev_stages"):
            row[f"{primary}_prev_stages"] = {
                s_k: round(float(s_v[primary]), 6) for s_k, s_v in table[name]["prev_stages"].items()
            }
        if table[name].get("failed_guards"):
            row["failed_guards"] = list(table[name]["failed_guards"])
        return row

    summary = {"dataset": rnd.dataset_key, "round": rnd.round_index, "task": task, "primary_metric": primary,
               "validation_rows": int(len(va["y"])), "train_rows": int(len(tr["y"])),
               "train_new_rows": data["train_new_rows"], "validation_new_rows": data["validation_new_rows"],
               "rule": rule,
               "candidates": {name: brief(name) for name in table},
               "rule_decision": choice,
               "recent_rounds": memory.get("rounds", [])[-3:]}
    if gas_drift_mode:
        from harness.a_drift_adapter import review_gas_decision
        summary["recent_rounds"] = [
            {k: r.get(k) for k in ("round", "choice", "primary")}
            | {"score": r.get("metrics", {}).get(r.get("choice"))}
            for r in summary["recent_rounds"]
        ]
        verdict = review_gas_decision(rnd, summary, compact=os.environ.get("ARS_A_COMPACT_REVIEW", "1") == "1")
    elif c_mode:
        from harness.c_reg_adapter import review_c_decision
        if table[choice].get("passed_gate") == "arrival_window":
            summary["arrival_min_support"] = ADOPT_PROBABILITY
        verdict = review_c_decision(rnd, summary)
    else:
        verdict = ask_model(rnd, summary)
    final = choice
    if choice != "parent" and not verdict["agree"]:
        final = "parent"
        log(f"model vetoed deploying {choice}: {verdict['reason']}")

    if final == "parent":
        selected = rnd.parent.artifact_id
        change = "保留父模型，本轮不上线新模型。"
    elif final == "static":
        selected = static_id
        change = "回滚到静态基线（第 1 轮的官方模型）。"
    else:
        cand_cfg = {"candidate": final, "adopt_probability": ADOPT_PROBABILITY}
        if gas_drift_mode and "gas_drift_adapter" in data:
            cand_cfg["gas_drift_adapter"] = data["gas_drift_adapter"]
            cand_cfg["passed_gate"] = table[final].get("passed_gate", "global")
        elif c_reg_mode and "c_reg_adapter" in data:
            cand_cfg["c_reg_adapter"] = data["c_reg_adapter"]
            cand_cfg["passed_gate"] = table[final].get("passed_gate", "global")
        elif final == "same_period" and "same_period_calibration" in data:
            cand_cfg["same_period_calibration"] = data["same_period_calibration"]
        else:
            cand_cfg["epochs"] = EPOCHS
        if gas_drift_mode and table[final].get("passed_gate") == "drift_new_rows":
            cand_hyp = (f"候选 {final} 在本轮新增公开验证样本上以 {table[final]['p_new_better_than_parent']:.0%} 的概率优于父模型，"
                        f"且满足老验证样本防遗忘护栏，预计在漂移阶段表现更好。")
        elif c_reg_mode and table[final].get("passed_gate") == "retained_static_gain":
            cand_hyp = (f"候选 {final} 的新验证 RMSE 从 {table['parent']['new_rows']['rmse']:.2f} "
                        f"降至 {table[final]['new_rows']['rmse']:.2f}。在旧验证行上仍保留父模型相对静态优势的至少四分之一。")
        elif c_reg_mode and table[final].get("passed_gate") == "arrival_window":
            ref = table[final]["arrival_reference"]
            cand_hyp = (f"候选 {final} 用新释放训练行校准。相对公开验证选出的普通模型 {ref}，"
                        f"新验证 RMSE 从 {table[ref]['new_rows']['rmse']:.2f} 降到 "
                        f"{table[final]['new_rows']['rmse']:.2f}，并通过同批与历史风险检查。")
        elif c_reg_mode and table[final].get("passed_gate") == "gentle_new_rows":
            cand_hyp = (f"候选 {final} 在本轮新增公开验证样本上以 {table[final]['p_new_better_than_parent']:.0%} 的概率优于父模型，"
                        f"且满足老样本退化≤0.2%与全量RMSE不变差护栏，预计在多工况发动机测试集表现更好。")
        else:
            cand_hyp = f"候选 {final} 在本轮公开验证集上以 {table[final]['p_better_than_parent']:.0%} 的概率优于父模型，预计在下一阶段也更好。"
        submitted = rnd.submit_candidate(
            checkpoints[final].parent,
            hypothesis=clip_utf8(cand_hyp),
            change_summary=clip_utf8(notes[final]),
            configuration=cand_cfg,
            seed=SEED,
            checkpoint_paths=["checkpoint.npz"],
            code_paths=[],
            predict_argv=PREDICT_ARGV,
        )
        selected = submitted["artifact_id"]
        change = notes[final]
        log(f"platform measurement for {final}: {json.dumps(submitted.get('summary'), ensure_ascii=False)[:500]}")

    record = {"round": rnd.round_index, "choice": final, "rule_decision": choice, "selected": selected,
              "primary": primary, "metrics": {n: round(float(t["metrics"][primary]), 6) for n, t in table.items()},
              "model_agree": verdict["agree"], "seconds": round(time.time() - started, 1), "data": data,
              "judged_on": judged_on}
    memory.setdefault("rounds", []).append(record)
    memory["rounds"] = memory["rounds"][-20:]
    memory["static_artifact_id"] = static_id
    memory_path.write_text(json.dumps(memory, ensure_ascii=False, indent=1), encoding="utf-8")
    rnd.save_state(state_dir)

    reason = (f"规则决定：{choice}；最终选择：{final}。{primary}：" +
              "，".join(f"{n} {float(t['metrics'][primary]):.4f}" for n, t in table.items()))
    if judge_on_new or ((gas_drift_mode or c_reg_mode) and "new_rows" in table["parent"]):
        reason += (f"。本阶段新验证样本 {int(val_new_mask.sum())} 条上的 {primary}：" +
                   "，".join(f"{n} {float(t['new_rows'][primary]):.4f}" for n, t in table.items()))
        if table["parent"].get("prev_stages"):
            for s_name in sorted(table["parent"]["prev_stages"]):
                reason += (f"。历史阶段 {s_name} 独立护栏 {primary}：" +
                           "，".join(f"{n} {float(t['prev_stages'][s_name][primary]):.4f}"
                                    for n, t in table.items() if t.get("prev_stages") and s_name in t["prev_stages"]))
    elif new_rows_mode and not candidates:
        reason += "。本轮训练集没有新样本，不训练"
    elif gas_drift_mode and data.get("gas_drift_adapter", {}).get("skipped_no_new_data"):
        reason += "。本轮训练集没有新样本，未重复训练，保留已迁移父模型"
    elif c_reg_mode and data.get("c_reg_adapter", {}).get("skipped_no_new_data"):
        reason += "。本轮训练集没有新样本，未重复训练，保留已迁移父模型"
    reason += f"。Qwen 审阅：{'同意' if verdict['agree'] else '否决'}，{verdict['reason'] or '无补充'}"
    if gas_drift_mode:
        round_hyp = "从官方父检查点保函数兼容迁移至双视角物理漂移不变适配器；按双通道验收门（全局置信度或新阶段增益+老样本防遗忘护栏）择优上线，弱于静态基线时回滚。"
    elif c_reg_mode:
        round_hyp = "从父模型出发，用已释放训练数据拟合工况模型与寿命校准。根据全体验证或新增验证的误差及历史风险决定是否更新。"
    elif new_rows_mode:
        round_hyp = "有新数据才训练，新样本加重；只上线在本阶段新验证样本上有把握更好、且老样本不明显变差的模型。"
    else:
        round_hyp = "只上线在公开验证集上有把握更好的模型；没把握就保留父模型，父模型不如静态基线时回滚。"
    finish_cfg = {"candidates": sorted(pool), "choice": final, "rule_decision": choice,
                  "adopt_probability": ADOPT_PROBABILITY, "resamples": RESAMPLES, "epochs": EPOCHS,
                  "new_data_weight": (list(C_NEW_WEIGHTS) if (new_rows_mode and c_mode)
                                      else ((b_stage_plan["tiers"] if b_stage_plan else list(NEW_WEIGHTS))
                                            if new_rows_mode else 1 + NEW_DATA_COPIES)),
                  "data": data, "judged_on": judged_on}
    if c_reg_mode:
        from harness.c_reg_adapter import C_ADAPT_WEIGHTS, C_MAE_GUARD, C_NASA_GUARD as C_REG_NASA_GUARD, C_OLD_RMSE_GUARD
        finish_cfg["new_data_weight"] = list(C_ADAPT_WEIGHTS)
        finish_cfg["c_reg_guards"] = {
            "mae_guard": C_MAE_GUARD,
            "nasa_guard": C_REG_NASA_GUARD,
            "old_rmse_guard": C_OLD_RMSE_GUARD,
        }
    elif c_mode:
        finish_cfg["nasa_guard"] = C_NASA_GUARD
        if judge_on_new:
            finish_cfg["mae_guard_new"] = C_MAE_GUARD_NEW
    if gas_drift_mode:
        finish_cfg["a_model_review"] = verdict["record"]
    rnd.finish(
        selected_artifact_id=selected,
        hypothesis=clip_utf8(round_hyp),
        change_summary=clip_utf8(change),
        reason=clip_utf8(reason),
        configuration=finish_cfg,
        seed=SEED,
        history_ids=[item["id"] for item in history],
        model_call_ids=list(rnd.call_ids),
    )
    log(f"round done in {time.time() - started:.1f}s: {final}")


# ---------------------------------------------------------------- prediction
_MODEL = {}


def _load(model_dir):
    if "model" not in _MODEL:
        from baselines.model import Model
        path = os.environ.get("CONTEST_ARTIFACT_PATH") or str(Path(model_dir) / "checkpoint.npz")
        model = Model.load(path)
        _MODEL.update(model=model, paths=list(model.meta["paths"]))
    return _MODEL["model"], _MODEL["paths"]


def predict(sample, model_dir):
    import numpy as np
    from baselines.data import flatten
    model, paths = _load(model_dir)
    gas = model.meta.get("profile") == "A"
    cmapss = model.meta.get("profile") == "C"
    names, values = flatten(sample.inputs, gas=gas, cmapss=cmapss)
    if (gas or cmapss) and names == paths:
        x = np.asarray([values], dtype=np.float64)
    else:
        lookup = dict(zip(names, values))
        x = np.array([[lookup[p] for p in paths]], dtype=np.float64)
    out = model.predict(x)
    if model.meta["task"] == "classification":
        probs = [float(v) for v in out[0]]
        top = max(range(len(probs)), key=lambda i: probs[i])
        if sum(1 for p in probs if p == probs[top]) > 1:            # the SDK needs one unique highest score
            probs = [p * 0.999999 if i != top and p == probs[top] else p for i, p in enumerate(probs)]
        return [{"label": label, "score": min(1.0, max(0.0, p))} for label, p in zip(model.meta["classes"], probs)]
    value = float(out[0])
    return {"value": value if math.isfinite(value) and value > 0 else 0.0}
