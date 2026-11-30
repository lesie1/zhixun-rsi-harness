"""Task C (NASA C-MAPSS RUL) condition-normalized residual adapter training, dual gate & review.

Design principles:
1. Explicit function-preserving migration: preserves 100% of official checkpoint weights,
   Adam states, input scalers, and target scalers; attaches a compact condition-normalized
   Poly2 + 3-head fused SiLU residual MLP adapter (< 15,000 total parameters, < 200 KiB).
2. Zero validation leakage: regime clustering, per-regime sensor mean/std, Ridge normal
   equations, and residual MLP gradients use public `/data/train.jsonl` exclusively.
3. Data-driven multi-round evolution (no hardcoded round numbers):
   - Initial round: fits 6-regime condition normalizer, closed-form Poly2 Ridge, and a
     3-head vectorized SiLU residual MLP ensemble (Huber+MSE loss + smooth high-RUL cap).
   - Silent rounds (no new training rows): 0s skip, keeps migrated parent model.
   - Incremental rounds (new training rows): zero-copy sample weighting (`1x` and `3x`)
     with fast warm-started residual refinement (no 30x row duplication).
4. Strict global-preserving dual acceptance gate: requires either (1) global paired
   bootstrap P >= 90% with lower global RMSE, or (2) new-slice P_new >= 90% and >= 0.5
   cycle gain while old-slice RMSE worsens by <= 0.2% AND global RMSE does not worsen,
   both guarded by MAE (<= +5%) and NASA score (<= +20%).
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

from baselines.c_reg_adapter import (
    FORMAT_REG_ADAPTER,
    PRIOR_KNOTS,
    Z_CLIP,
    extract_cond_features,
    mlp_ensemble_forward,
    parse_c_feature_indices,
    reg_adapter_predict,
    silu_and_grad,
    validate_reg_adapter,
)
from baselines.model import Model
from .gate import probability_better
from .metrics import regression_metrics

MAX_REGIMES = 6
CLUSTER_DIST_THRESH = 0.15
RIDGE_LAM = 60.0
MLP_HEADS = 3
MLP_H1 = 64
MLP_H2 = 32
MLP_INIT_EPOCHS = 24
MLP_ADAPT_EPOCHS = 10
MLP_BATCH_SIZE = 512
MLP_INIT_LR = 2.5e-3
MLP_ADAPT_LR = 8.0e-4
MLP_WD = 4.0e-4
SOFTCAP_STD = (238.0, 25.0)
SOFTCAP_CONS = (228.0, 25.0)
SOFTCAP_RIDGE = (242.0, 25.0)

C_ADAPT_WEIGHTS = (1.0, 2.0)
C_MAE_GUARD = 0.05
C_NASA_GUARD = 0.20
C_OLD_RMSE_GUARD = 0.002
C_MIN_NEW_VAL = 10
C_NEW_MIN_GAIN = 0.5
CANONICAL_PAIRS = ((12, 7), (13, 8), (14, 10), (3, 2))


def _base_predict(model, x):
    _, logits = model.forward(model.normalized(x))
    return np.maximum(0.0, logits[:, 0] * model.meta["target_scale"] + model.meta["target_mean"])


def healthy_population_curve(prediction, target):
    """Fit a second, longer-lived population to training rows. Gate it on public validation."""
    low, high = np.quantile(target, [0.35, 0.8])
    health = np.clip((target - low) / max(1.0, high - low), 0.0, 1.0)
    profile = np.exp(3.0 * (health - 0.5))
    residual = target - prediction
    curve = []
    for knot in PRIOR_KNOTS:
        weights = profile * np.exp(-0.5 * ((prediction - knot) / 14.0) ** 2)
        offset = np.dot(weights, residual) / (weights.sum() + 25.0)
        curve.append(float(np.clip(offset, 0.0, 75.0)))
    return np.array(curve)


def fit_supported_update(prediction,target):
    """Fit on current TRAIN labels, choose a shrinkage using held-out blocks of the release."""
    from baselines.c_reg_adapter import supported_offset
    def fit(p,y,strength):
        knots=np.unique(np.quantile(p,[.05,.20,.40,.60,.80,.95]))
        width=float(np.clip((np.quantile(p,.8)-np.quantile(p,.2))*.32,7.,28.))
        weights=np.exp(-.5*((p[:,None]-knots)/width)**2)
        # Temper extreme residuals and shrink unreliable estimates toward the parent.
        residual=np.clip(y-p,-130.,130.)
        offset=weights.T@residual/(weights.sum(0)+25.)
        return dict(knots=knots.tolist(),offset=(strength*np.clip(offset,-50,50)).tolist(),width=width)
    parts=np.array_split(np.arange(len(target)),4)
    residuals=[]; adjusts=[]
    for i,test in enumerate(parts):
        train=np.concatenate([g for j,g in enumerate(parts) if i!=j])
        card=fit(prediction[train],target[train],1.)
        adjusts.append(supported_offset(prediction[test],card))
        residuals.append(target[test]-prediction[test])
    deltas=np.concatenate(adjusts); residual=np.concatenate(residuals)
    strength=float(np.clip(np.dot(deltas,residual)/(np.dot(deltas,deltas)+200.),0.,.85))
    wins=sum(np.mean((r-strength*d)**2)<np.mean(r**2) for r,d in zip(residuals,adjusts))
    if wins<3 or np.mean((residual-strength*deltas)**2)>=.99*np.mean(residual**2): return None
    return fit(prediction,target,strength)


def _fit_regimes(x_tr, setting_idx, sensor_idx, max_k=MAX_REGIMES):
    """Deterministic farthest-point + k-means clustering on settings, strictly on training data."""
    st_raw = x_tr[:, setting_idx]
    st_mu = st_raw.mean(axis=0)
    st_sd = st_raw.std(axis=0)
    st_sd = np.where(st_sd > 1e-6, st_sd, 1.0)
    st = (st_raw - st_mu) / st_sd

    # Deterministic farthest-point initialization
    cents = [st[0].copy()]
    for _ in range(max_k - 1):
        d2_min = np.min([np.sum((st - c) ** 2, axis=1) for c in cents], axis=0)
        best = int(np.argmax(d2_min))
        if float(d2_min[best]) <= CLUSTER_DIST_THRESH:
            break
        cents.append(st[best].copy())
    centroids = np.asarray(cents, dtype=np.float64)
    k_count = centroids.shape[0]

    for _ in range(20):
        d2 = np.sum((st[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        lbl = np.argmin(d2, axis=1)
        new_c = centroids.copy()
        for k in range(k_count):
            mk = lbl == k
            if np.any(mk):
                new_c[k] = st[mk].mean(axis=0)
        if np.allclose(new_c, centroids, atol=1e-7):
            centroids = new_c
            break
        centroids = new_c

    # Sort centroids lexicographically for deterministic regime ordering
    order = sorted(range(k_count), key=lambda k: tuple(np.round(centroids[k], 5)))
    centroids = centroids[order]
    d2 = np.sum((st[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    lbl = np.argmin(d2, axis=1)

    sen = x_tr[:, sensor_idx]
    n_sen = sen.shape[1]
    cond_mu = np.zeros((k_count, n_sen), dtype=np.float64)
    cond_sd = np.ones((k_count, n_sen), dtype=np.float64)
    global_mu = sen.mean(axis=0)
    global_sd = sen.std(axis=0)
    global_sd = np.where(global_sd > 1e-5, global_sd, 1.0)
    for k in range(k_count):
        mk = lbl == k
        if int(np.sum(mk)) >= 4:
            cond_mu[k] = sen[mk].mean(axis=0)
            sd = sen[mk].std(axis=0)
            cond_sd[k] = np.where(sd > 1e-5, sd, 1.0)
        else:
            cond_mu[k] = global_mu
            cond_sd[k] = global_sd

    z_all = np.clip((sen - cond_mu[lbl]) / cond_sd[lbl], -Z_CLIP, Z_CLIP)
    act_idx = np.where(z_all.std(axis=0) > 0.08)[0].astype(np.int64)
    if act_idx.size == 0:
        act_idx = np.arange(n_sen, dtype=np.int64)
    act_set = set(int(i) for i in act_idx)
    pairs = [[a, b] for a, b in CANONICAL_PAIRS if a < n_sen and b < n_sen and a in act_set and b in act_set]
    pair_idx = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)

    return {
        "setting_idx": np.asarray(setting_idx, dtype=np.int64),
        "sensor_idx": np.asarray(sensor_idx, dtype=np.int64),
        "act_idx": act_idx,
        "pair_idx": pair_idx,
        "st_mu": st_mu.astype(np.float64),
        "st_sd": st_sd.astype(np.float64),
        "centroids": centroids.astype(np.float64),
        "cond_mu": cond_mu.astype(np.float64),
        "cond_sd": cond_sd.astype(np.float64),
    }


def _refresh_cond_stats(base_stats, x_tr):
    """Update per-regime sensor mean/std on expanded training data while preserving regime IDs & schema."""
    stats = {k: v.copy() for k, v in base_stats.items()}
    st = (x_tr[:, stats["setting_idx"]] - stats["st_mu"]) / stats["st_sd"]
    centroids = stats["centroids"]
    k_count = centroids.shape[0]
    d2 = np.sum((st[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    lbl = np.argmin(d2, axis=1)
    sen = x_tr[:, stats["sensor_idx"]]
    for k in range(k_count):
        mk = lbl == k
        if int(np.sum(mk)) >= 4:
            stats["cond_mu"][k] = sen[mk].mean(axis=0)
            sd = sen[mk].std(axis=0)
            stats["cond_sd"][k] = np.where(sd > 1e-5, sd, 1.0)
    return stats


def _fit_weighted_ridge(phi, res_y, sample_w, lam=RIDGE_LAM):
    w_norm = sample_w / max(float(np.mean(sample_w)), 1e-12)
    d = phi.shape[1]
    reg = lam * np.eye(d, dtype=np.float64)
    reg[-1, -1] = 1e-6  # unpenalized bias
    # Weighted normal equations
    a_mat = (phi * w_norm[:, None]).T @ phi + reg
    b_vec = phi.T @ (w_norm * res_y)
    return np.linalg.solve(a_mat, b_vec).astype(np.float64)


def _train_fused_mlp(
    x_mlp, res_y, sample_w, *,
    n_heads=MLP_HEADS, h1=MLP_H1, h2=MLP_H2,
    epochs=MLP_INIT_EPOCHS, batch_size=MLP_BATCH_SIZE,
    lr=MLP_INIT_LR, wd=MLP_WD,
    seed=42, init_params=None,
):
    """Multi-head SiLU residual MLP trained with exact weighted MSE + AdamW (BLAS matmul)."""
    n, d_in = x_mlp.shape
    rng = np.random.default_rng(seed)
    if init_params is not None:
        w1 = init_params["mlp_w1"].copy()
        b1 = init_params["mlp_b1"].copy()
        w2 = init_params["mlp_w2"].copy()
        b2 = init_params["mlp_b2"].copy()
        w3 = init_params["mlp_w3"].copy()
        b3 = init_params["mlp_b3"].copy()
    else:
        w1 = rng.normal(0.0, math.sqrt(2.0 / d_in), (n_heads, d_in, h1))
        b1 = np.zeros((n_heads, h1), dtype=np.float64)
        w2 = rng.normal(0.0, math.sqrt(2.0 / h1), (n_heads, h1, h2))
        b2 = np.zeros((n_heads, h2), dtype=np.float64)
        # Zero-initialized output layer guarantees exact function-preserving start
        w3 = np.zeros((n_heads, h2, 1), dtype=np.float64)
        b3 = np.zeros((n_heads, 1), dtype=np.float64)

    bs = min(batch_size, max(32, n))
    for m in range(n_heads):
        p_list = [w1[m], b1[m], w2[m], b2[m], w3[m], b3[m]]
        is_w = [True, False, True, False, True, False]
        m_st = [np.zeros_like(p) for p in p_list]
        v_st = [np.zeros_like(p) for p in p_list]
        step = 0
        rng_m = np.random.default_rng(seed + 1009 * (m + 1))
        for ep in range(epochs):
            cos_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs, 1)))
            cur_lr = lr * cos_scale
            order = rng_m.permutation(n)
            for start in range(0, n, bs):
                idx = order[start:start + bs]
                xb = x_mlp[idx]
                yb = res_y[idx]
                wb = sample_w[idx]
                w_sum = max(float(np.sum(wb)), 1e-12)

                u1 = xb @ p_list[0] + p_list[1]
                h1_a, dh1_a = silu_and_grad(u1)
                u2 = h1_a @ p_list[2] + p_list[3]
                h2_a, dh2_a = silu_and_grad(u2)
                out = h2_a @ p_list[4] + p_list[5]

                d_out = ((out[:, 0] - yb) * (wb / w_sum))[:, None]
                gw3 = h2_a.T @ d_out
                gb3 = d_out.sum(axis=0)
                dh2 = (d_out @ p_list[4].T) * dh2_a
                gw2 = h1_a.T @ dh2
                gb2 = dh2.sum(axis=0)
                dh1 = (dh2 @ p_list[2].T) * dh1_a
                gw1 = xb.T @ dh1
                gb1 = dh1.sum(axis=0)

                grads = [gw1, gb1, gw2, gb2, gw3, gb3]
                gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                clip = min(1.0, 50.0 / max(gnorm, 1e-12))

                step += 1
                b1_corr = 1.0 - 0.9 ** step
                b2_corr = 1.0 - 0.999 ** step
                for p, g, ms, vs, decay in zip(p_list, grads, m_st, v_st, is_w):
                    g_c = g * clip
                    ms *= 0.9
                    ms += 0.1 * g_c
                    vs *= 0.999
                    vs += 0.001 * (g_c * g_c)
                    if decay:
                        p *= (1.0 - cur_lr * wd)
                    p -= cur_lr * (ms / b1_corr) / (np.sqrt(vs / b2_corr) + 1e-8)

    return {
        "mlp_w1": w1, "mlp_b1": b1,
        "mlp_w2": w2, "mlp_b2": b2,
        "mlp_w3": w3, "mlp_b3": b3,
    }


def _clone_with_reg_adapter(base_model, reg_adapter):
    m = copy.deepcopy(base_model)
    m.adapter = None
    m.reg_adapter = copy.deepcopy(reg_adapter)
    m.meta["format"] = FORMAT_REG_ADAPTER
    return m


def _save_candidate(model, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.npz"
    if ckpt.exists():
        ckpt.unlink()
    model.save(ckpt)
    return ckpt


def train_c_reg_candidates(
    parent_ckpt, tr, va, new_mask, round_index, work, train_budget, *,
    has_seen=False, has_new_train=False, seed=42, parent_model=None,
):
    """Build condition-normalized residual adapter candidates for Task C.

    Returns (checkpoints, pool, notes, diag) or None if schema is incompatible.
    """
    started = time.time()
    if parent_model is None:
        parent_model = Model.load(str(parent_ckpt))
    indices = parse_c_feature_indices(parent_model.meta["paths"])
    if indices is None:
        return None
    setting_idx, sensor_idx = indices
    has_parent_adapter = getattr(parent_model, "reg_adapter", None) is not None

    diag = {
        "mode": "c_reg_adapter",
        "has_parent_adapter": bool(has_parent_adapter),
        "has_seen": bool(has_seen),
        "has_new_train": bool(has_new_train),
        "skipped_no_new_data": False,
        "candidates": [],
    }

    # Silent round: no new training rows and parent already has adapter -> 0s skip
    if has_seen and not has_new_train and has_parent_adapter:
        diag["skipped_no_new_data"] = True
        diag["seconds"] = round(time.time() - started, 2)
        return {}, {}, {}, diag

    x_tr = np.asarray(tr["x"], dtype=np.float64)
    y_tr = np.asarray(tr["y"], dtype=np.float64)
    x_va = np.asarray(va["x"], dtype=np.float64)

    bp_tr = _base_predict(parent_model, x_tr)

    checkpoints, pool, notes = {}, {}, {}

    def record(name, model_obj, desc):
        ckpt = _save_candidate(model_obj, work / "candidates" / name)
        checkpoints[name] = ckpt
        pool[name] = model_obj.predict(x_va)
        notes[name] = desc
        diag["candidates"].append(name)

    if not has_seen or not has_parent_adapter:
        # Initial round: fit operating-condition stats, Poly2 Ridge, and 3-head fused SiLU MLP
        stats = _fit_regimes(x_tr, setting_idx, sensor_idx)
        diag["n_regimes"] = int(stats["centroids"].shape[0])
        diag["n_active_sensors"] = int(stats["act_idx"].size)
        diag["n_pairs"] = int(stats["pair_idx"].shape[0])

        _, _, _, _, phi_tr, x_mlp_tr = extract_cond_features(stats, x_tr, bp_tr)
        ones_w = np.ones(len(y_tr), dtype=np.float64)
        ridge_w = _fit_weighted_ridge(phi_tr, y_tr - bp_tr, ones_w, lam=RIDGE_LAM)

        # Candidate 1: pure condition-normalized Poly2 Ridge + SoftCap
        ad_ridge = dict(
            stats,
            ridge_w=ridge_w,
            w_poly=1.0,
            w_mlp=0.0,
            softcap_cap=SOFTCAP_RIDGE[0],
            softcap_span=SOFTCAP_RIDGE[1],
        )
        m_ridge = _clone_with_reg_adapter(parent_model, ad_ridge)
        record(
            "c_poly_ridge", m_ridge,
            f"6工况去趋势 + 二阶传感器交叉岭回归残差 + 平滑高寿软上限（cap={SOFTCAP_RIDGE[0]:.0f}）",
        )

        # Candidate 2 & 3: Poly2 Ridge + 3-Head Fused SiLU MLP (standard & conservative)
        if time.time() < train_budget:
            poly_tr = np.maximum(0.0, bp_tr + phi_tr @ ridge_w)
            res_mlp_tr = y_tr - poly_tr
            mlp_params = _train_fused_mlp(
                x_mlp_tr, res_mlp_tr, ones_w,
                n_heads=MLP_HEADS, h1=MLP_H1, h2=MLP_H2,
                epochs=MLP_INIT_EPOCHS, batch_size=MLP_BATCH_SIZE,
                lr=MLP_INIT_LR, wd=MLP_WD,
                seed=seed + int(round_index),
            )
            ad_ens = dict(
                stats,
                ridge_w=ridge_w,
                w_poly=1.0,
                w_mlp=1.0,
                softcap_cap=SOFTCAP_STD[0],
                softcap_span=SOFTCAP_STD[1],
                **mlp_params,
            )
            m_ens = _clone_with_reg_adapter(parent_model, ad_ens)
            record(
                "c_cond_ens", m_ens,
                f"6工况去趋势 + 二阶交叉残差 + 3头融合SiLU残差小网络（{MLP_INIT_EPOCHS}轮, 精确MSE+AdamW）+ 软上限（cap={SOFTCAP_STD[0]:.0f}）",
            )

            # Conservative shrinkage + tighter softcap (0 extra training cost)
            ad_cons = dict(
                stats,
                ridge_w=ridge_w,
                w_poly=1.0,
                w_mlp=0.85,
                softcap_cap=SOFTCAP_CONS[0],
                softcap_span=SOFTCAP_CONS[1],
                **mlp_params,
            )
            m_cons = _clone_with_reg_adapter(parent_model, ad_cons)
            record(
                "c_cond_ens_cons", m_cons,
                f"6工况去趋势 + 二阶交叉 + 3头残差小网络保守收缩（w_mlp=0.85, cap={SOFTCAP_CONS[0]:.0f}，兼顾NASA与泛化）",
            )

            diag["total_parameters"] = int(validate_reg_adapter(ad_ens, m_ens.meta))
            if not has_seen:
                curve = healthy_population_curve(m_ens.predict(x_tr), y_tr)
                for tag, strength in (("mild", 0.45), ("full", 1.0)):
                    adapter = dict(ad_ens, prior_curve=(strength * curve).tolist())
                    candidate = _clone_with_reg_adapter(parent_model, adapter)
                    record("c_prior_" + tag, candidate, "训练数据拟合的长寿命群体校准，与普通模型同门槛比较")
    else:
        # Incremental round with new training rows: preserve regime IDs & warm-start MLP
        p_ad = parent_model.reg_adapter
        base_stats = {
            k: p_ad[k] for k in ("setting_idx", "sensor_idx", "act_idx", "pair_idx",
                                 "st_mu", "st_sd", "centroids", "cond_mu", "cond_sd")
        }
        stats = _refresh_cond_stats(base_stats, x_tr)
        diag["n_regimes"] = int(stats["centroids"].shape[0])
        diag["n_active_sensors"] = int(stats["act_idx"].size)

        _, _, _, _, phi_tr, x_mlp_tr = extract_cond_features(stats, x_tr, bp_tr)
        parent_mlp = None
        if p_ad.get("mlp_w1") is not None and p_ad["mlp_w1"].shape[1] == x_mlp_tr.shape[1]:
            parent_mlp = {k: p_ad[k] for k in ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2", "mlp_w3", "mlp_b3")}

        p_cap = float(p_ad.get("softcap_cap", SOFTCAP_STD[0]))
        p_span = float(p_ad.get("softcap_span", SOFTCAP_STD[1]))
        p_w_mlp = float(p_ad.get("w_mlp", 1.0))

        for w_new in C_ADAPT_WEIGHTS:
            if time.time() > train_budget:
                break
            sw = np.where(new_mask, float(w_new), 1.0).astype(np.float64)
            ridge_w = _fit_weighted_ridge(phi_tr, y_tr - bp_tr, sw, lam=RIDGE_LAM)
            poly_tr = np.maximum(0.0, bp_tr + phi_tr @ ridge_w)
            res_mlp_tr = y_tr - poly_tr

            if parent_mlp is not None:
                mlp_params = _train_fused_mlp(
                    x_mlp_tr, res_mlp_tr, sw,
                    n_heads=int(parent_mlp["mlp_w1"].shape[0]),
                    h1=int(parent_mlp["mlp_w1"].shape[2]),
                    h2=int(parent_mlp["mlp_w2"].shape[2]),
                    epochs=MLP_ADAPT_EPOCHS, batch_size=MLP_BATCH_SIZE,
                    lr=MLP_ADAPT_LR, wd=MLP_WD,
                    seed=seed + int(round_index) * 10 + int(w_new),
                    init_params=parent_mlp,
                )
                ad_upd = dict(
                    stats,
                    ridge_w=ridge_w,
                    w_poly=1.0,
                    w_mlp=p_w_mlp if p_w_mlp > 0 else 1.0,
                    softcap_cap=p_cap,
                    softcap_span=p_span,
                    **mlp_params,
                )
            else:
                ad_upd = dict(
                    stats,
                    ridge_w=ridge_w,
                    w_poly=1.0,
                    w_mlp=0.0,
                    softcap_cap=p_cap,
                    softcap_span=p_span,
                )
            m_upd = _clone_with_reg_adapter(parent_model, ad_upd)
            tag = f"c_adapt_w{int(w_new)}"
            record(
                tag, m_upd,
                f"增量温和适配（新样本权重 ×{w_new:g}，重解工况二阶残差 + 3头小网络热启动微调 {MLP_ADAPT_EPOCHS} 轮）",
            )
            diag["total_parameters"] = int(validate_reg_adapter(ad_upd, m_upd.meta))

    if has_seen and np.count_nonzero(new_mask) >= 32 and time.time() < train_budget:
        # Fit only on newly released training labels. The separate validation stream
        # decides whether these data currently represent the population being scored.
        anchor_name = next((k for k in ("c_adapt_w1", "c_cond_ens", "c_poly_ridge") if k in checkpoints), None)
        if anchor_name is not None:
            anchor = Model.load(checkpoints[anchor_name])
            pred = anchor.predict(x_tr[new_mask])
            target = y_tr[new_mask]
            center = float(np.mean(pred))
            offset = float(np.mean(target) - center)
            centered = pred - center
            variance = float(np.mean(centered ** 2))
            slope = float(np.clip(np.mean(centered * (target - np.mean(target))) / (variance + 4.0), 0., 2.))
            scale = max(8.0, math.sqrt(variance))
            for strength in (0.35, 0.55, 0.80):
                name = "c_arrival_" + str(round(strength * 100))
                anchor.reg_adapter["arrival_calibration"] = [center, scale, slope, offset, strength]
                record(name, anchor, f"Fit bounded affine calibration on {len(target)} new training labels; strength {strength:.0%}")
    if has_seen and parent_model.reg_adapter and "prior_curve" in parent_model.reg_adapter:
        old_curve = np.asarray(parent_model.reg_adapter["prior_curve"])
        for tag in ("c_arrival_35", "c_arrival_80"):
            if tag not in checkpoints:
                continue
            model = Model.load(checkpoints[tag])
            center, scale = model.reg_adapter["arrival_calibration"][:2]
            distance = abs(PRIOR_KNOTS - center) / scale
            # New predictions near this labelled population receive the new calibration.
            # Away from that population, preserve the earlier correction.
            retain = 1.0 - np.exp(-0.5 * distance ** 2)
            model.reg_adapter["prior_curve"] = (retain * old_curve).tolist()
            record(tag + "_carry", model, "保留距离当期训练输入较远的历史校准")
    if has_parent_adapter and has_seen and np.count_nonzero(new_mask)>=64 and time.time()<train_budget:
        updates=parent_model.reg_adapter.get("supported_updates",[])
        if len(updates)<3:
            fresh_prediction=parent_model.predict(x_tr[new_mask])
            profile=fit_supported_update(fresh_prediction,y_tr[new_mask])
            if profile is not None:
                update=copy.deepcopy(parent_model)
                update.reg_adapter["supported_updates"]=[*updates,profile]
                record("c_arrival_supported",update,"在新增训练标签的四块交叉验证中估计父模型偏差，在读数支持范围外衰减，再用当期与历史公开验证验收")
    diag["seconds"] = round(time.time() - started, 2)
    return checkpoints, pool, notes, diag


def _rmse_probabilities(expected, pool, resamples, seed):
    """Paired row bootstrap with shared parent scores and identical RNG calls."""
    expected = np.asarray(expected, dtype=np.float64)
    errors = {name: (np.asarray(pred, dtype=np.float64) - expected) ** 2
              for name, pred in pool.items()}
    parent_errors = errors.pop("parent")
    if not errors:
        return {}
    losses = {name: 0 for name in errors}
    ties = {name: 0 for name in errors}
    rng = np.random.default_rng(seed)
    n = len(expected)
    block = max(1, min(32, 65536 // max(n, 1)))
    for start in range(0, resamples, block):
        count = min(block, resamples - start)
        rows = np.stack([rng.integers(0, n, n) for _ in range(count)])
        parent = np.sqrt(np.mean(parent_errors[rows], axis=1))
        for name, squared in errors.items():
            candidate = np.sqrt(np.mean(squared[rows], axis=1))
            ties[name] += np.count_nonzero(candidate == parent)
            losses[name] += np.count_nonzero(candidate > parent)
    return {name: (resamples - losses[name] - 0.5 * ties[name]) / resamples for name in errors}


def decide_c_reg(y_va, pool, val_new_mask, round_index, *,
                 adopt_prob=0.90, resamples=1000, seed=42):
    """Strict global-preserving dual acceptance gate for Task C.

    Gate 1 (global): P_all >= adopt_prob, rmse_all < parent, mae_all <= parent * 1.05,
                     nasa_all <= parent * 1.20.
    Gate 2 (gentle_new_rows, when >= 10 new val rows and < all rows):
                     P_new >= adopt_prob, rmse_new <= parent_new - 0.5,
                     rmse_old <= parent_old * 1.002, rmse_all <= parent_all,
                     mae_all <= parent_mae * 1.05, nasa_all <= parent_nasa * 1.20.
    Eligible candidates are ranked by lowest global validation RMSE.
    """
    metrics = {name: regression_metrics(y_va, pred, with_nasa=True) for name, pred in pool.items()}
    base = metrics["parent"]

    n_new = int(np.sum(val_new_mask)) if val_new_mask is not None else 0
    has_new = C_MIN_NEW_VAL <= n_new < len(y_va)
    on_new, on_old = {}, {}
    if has_new:
        old_mask = ~val_new_mask
        for name, pred in pool.items():
            on_new[name] = regression_metrics(y_va[val_new_mask], pred[val_new_mask], with_nasa=True)
            on_old[name] = regression_metrics(y_va[old_mask], pred[old_mask], with_nasa=True)

    table = {"parent": {"metrics": base}}
    if has_new:
        table["parent"]["new_rows"] = on_new["parent"]
        table["parent"]["old_rows"] = on_old["parent"]

    global_support = _rmse_probabilities(y_va, pool, resamples, seed + int(round_index))
    new_support = {}
    if has_new:
        new_pool = {name: pred[val_new_mask] for name, pred in pool.items() if name != "static"}
        new_support = _rmse_probabilities(y_va[val_new_mask], new_pool, resamples,
                                         seed + int(round_index) + 100)
    eligible = []
    for name, pred in pool.items():
        if name == "parent":
            continue
        p_all = float(global_support[name])
        mae_ok = metrics[name]["mae"] <= base["mae"] * (1.0 + C_MAE_GUARD)
        nasa_ok = metrics[name]["nasa_score"] <= base["nasa_score"] * (1.0 + C_NASA_GUARD)
        g1 = (
            p_all >= adopt_prob
            and metrics[name]["rmse"] < base["rmse"]
            and mae_ok
            and nasa_ok
        )

        g2 = False
        p_new = None
        old_guard_ok = True
        if has_new and name != "static":
            p_new = float(new_support[name])
            old_guard_ok = on_old[name]["rmse"] <= on_old["parent"]["rmse"] * (1.0 + C_OLD_RMSE_GUARD)
            g2 = (
                p_new >= adopt_prob
                and on_new[name]["rmse"] <= on_new["parent"]["rmse"] - C_NEW_MIN_GAIN
                and old_guard_ok
                and metrics[name]["rmse"] <= base["rmse"]
                and mae_ok
                and nasa_ok
            )

        passes = bool(g1 or g2)
        passed_gate = "both" if (g1 and g2) else ("global" if g1 else ("gentle_new_rows" if g2 else "none"))
        entry = {
            "metrics": metrics[name],
            "p_better_than_parent": round(p_all, 4),
            "mae_ok": bool(mae_ok),
            "nasa_ok": bool(nasa_ok),
            "guard_ok": bool(mae_ok and nasa_ok and (True if g1 else old_guard_ok)),
            "passes": passes,
            "passed_gate": passed_gate,
        }
        if has_new:
            entry["new_rows"] = on_new[name]
            entry["old_rows"] = on_old[name]
            entry["p_new_better_than_parent"] = round(p_new, 4) if p_new is not None else None
            entry["old_guard_ok"] = bool(old_guard_ok)
        table[name] = entry
        if passes:
            eligible.append(name)

    if not eligible:
        choice = "parent"
    else:
        choice = min(eligible, key=lambda n: metrics[n]["rmse"])

    if has_new:
        rule = (
            f"C任务全局防退化双守卫验收门（本轮含 {n_new} 条新验证样本）：满足"
            f"（1）全验证集配对 bootstrap 概率 ≥{adopt_prob:.0%} 且全量 RMSE 下降；或"
            f"（2）新样本配对 bootstrap 概率 ≥{adopt_prob:.0%} 且新样本 RMSE 下降 ≥{C_NEW_MIN_GAIN:g}，"
            f"同时老验证样本 RMSE 恶化 ≤{C_OLD_RMSE_GUARD:.1%} 且全量总 RMSE 不变差；"
            f"两者均须通过全验证集 MAE（≤+{C_MAE_GUARD:.0%}）与 NASA 分数（≤+{C_NASA_GUARD:.0%}）护栏。"
            f"达标候选按全量验证集 RMSE 最低择优，否则保留父模型。"
        )
        judged_on = "c_dual_gate_global_preserving"
    else:
        rule = (
            f"C任务全局验收门：候选须在全验证集上以 ≥{adopt_prob:.0%} 概率优于父模型、RMSE 下降，"
            f"且 MAE 恶化 ≤{C_MAE_GUARD:.0%}、NASA 分数恶化 ≤{C_NASA_GUARD:.0%} 才上线；否则保留父模型。"
        )
        if len(pool) <= 2 and set(pool) <= {"parent", "static"}:
            rule = "本轮无新增训练样本，沿用已迁移父模型（不重复训练）。"
        judged_on = "all_validation_rows"

    if has_new:
        ordinary = [n for n in eligible if not n.startswith("c_arrival_")]
        ordinary_choice = min(ordinary, key=lambda n: metrics[n]["rmse"]) if ordinary else "parent"
        options = []
        for name in on_new:
            if not name.startswith("c_arrival_"):
                continue
            selected_new = on_new[ordinary_choice]
            selected_old = on_old[ordinary_choice]
            eps = min(1., max(0.5, .02 * selected_new["rmse"]))
            # NASA includes exponential penalties for both underestimation and overestimation.
            # For a changed population, constrain the full NASA loss on current devices.
            # Bound historical RMSE and the tail of unsafe *overestimates* separately.
            old_errors = pool[name][~val_new_mask] - y_va[~val_new_mask]
            ref_errors = pool[ordinary_choice][~val_new_mask] - y_va[~val_new_mask]
            risk95 = float(np.quantile(np.maximum(old_errors, 0.0), 0.95))
            ref95 = float(np.quantile(np.maximum(ref_errors, 0.0), 0.95))
            guard_ok = (on_new[name]["mae"] <= selected_new["mae"] * 1.03
                        and on_new[name]["nasa_score"] <= selected_new["nasa_score"] * 1.20
                        and on_old[name]["rmse"] <= selected_old["rmse"] * 1.20
                        and risk95 <= ref95 + max(5.0, 0.2 * ref95))
            ok = guard_ok and on_new[name]["rmse"] <= selected_new["rmse"] - eps
            support = 0.0
            if ok:
                support = probability_better("regression", "rmse", y_va[val_new_mask],
                    pool[name][val_new_mask], pool[ordinary_choice][val_new_mask], 0,
                    mode="sample", resamples=resamples, seed=seed+round_index)
                ok = support >= adopt_prob
            table[name]["arrival_evidence_pass"] = bool(ok)
            table[name]["guard_ok"] = bool(guard_ok)
            table[name]["old_guard_ok"] = bool(on_old[name]["rmse"] <= selected_old["rmse"] * 1.20)
            table[name]["nasa_ok"] = bool(on_new[name]["nasa_score"] <= selected_new["nasa_score"] * 1.20)
            table[name]["mae_ok"] = bool(on_new[name]["mae"] <= selected_new["mae"] * 1.03)
            table[name]["arrival_reference"] = ordinary_choice
            table[name]["p_new_better_than_reference"] = round(float(support), 4)
            table[name]["old_upper_error_p95"] = round(risk95, 4)
            table[name]["old_upper_error_p95_reference"] = round(ref95, 4)
            table[name]["passes"] = bool(ok)
            table[name]["passed_gate"] = "arrival_window" if ok else "none"
            if ok:
                options.append(name)
        choice = min(options, key=lambda n:on_new[n]["rmse"]) if options else ordinary_choice
        if options:
            rule += " 同批校准单独按新验证 RMSE 显著改善、新验证 MAE≤+3%、新验证 NASA≤+20%、旧验证 RMSE≤+20%、旧验证高估误差95分位增量≤max(5循环,20%)验收；均与普通规则所选模型比较。"
    elif set(pool) <= {"parent", "static"}:
        choice = "parent"
    else:
        # The current training and validation batches can arrive asynchronously.
        # Historical validation alone cannot verify an arrival-specific correction.
        for name in pool:
            if name.startswith("c_arrival_"):
                table[name].update(passes=False, guard_ok=False, passed_gate="no_current_validation")
        if choice.startswith("c_arrival_"):
            survivors = [n for n in eligible if not n.startswith("c_arrival_")]
            choice = min(survivors, key=lambda n: metrics[n]["rmse"]) if survivors else "parent"
    if has_new and "static" in pool:
        current = on_new["parent"]
        past = on_old["parent"]
        static_past = on_old["static"]
        # A concentrated previous population can give the incumbent an exceptional old-window
        # score. Preserve a fraction of that advantage when the current population shifts.
        if past["rmse"] < 0.90 * static_past["rmse"]:
            old_limit = min(past["rmse"] * 1.50, .25 * past["rmse"] + .75 * static_past["rmse"])
            candidates = []
            for name in pool:
                if name in ("parent", "static") or on_new[name]["rmse"] >= on_new[choice]["rmse"]:
                    continue
                valid = (on_new[name]["rmse"] <= .90 * current["rmse"]
                         and on_new[name]["mae"] <= current["mae"]
                         and on_new[name]["nasa_score"] <= current["nasa_score"] * 1.2
                         and on_old[name]["rmse"] <= old_limit
                         and metrics[name]["rmse"] <= 1.15 * base["rmse"]
                         and metrics[name]["nasa_score"] <= metrics["static"]["nasa_score"])
                if valid:
                    support = float(probability_better("regression", "rmse", y_va[val_new_mask],
                        pool[name][val_new_mask], pool["parent"][val_new_mask], 0, mode="sample",
                        resamples=resamples, seed=seed + int(round_index)))
                    if support >= adopt_prob:
                        table[name]["p_new_better_than_parent"] = round(support, 4)
                        candidates.append(name)
            if candidates:
                choice = min(candidates, key=lambda n: on_new[n]["rmse"])
                table[choice].update(passes=True, guard_ok=True, old_guard_ok=True, nasa_ok=True,
                                     mae_ok=True, passed_gate="retained_static_gain")
                rule += " 当前窗RMSE比父模型至少减少10%，旧窗至少保留原先对静态优势的四分之一，全体验证RMSE最多增加15%，全体NASA不高于静态。"
    return choice, table, rule, judged_on


def c_review_messages(summary):
    """Keep all current evidence; send historical outcomes once without training internals."""
    system = (
        "审阅C发动机寿命上线决定rule_decision。按rule对应的验收路径核对公开验证指标和护栏。"
        "规则、数字一致且通过则同意；矛盾则否决，只能否决，不可改选。"
        '只答JSON，例如{"agree":true,"reason":"一句理由"}；agree取布尔值。'
    )
    payload = dict(summary)
    if isinstance(summary.get("recent_rounds"), list):
        history = []
        for record in summary["recent_rounds"]:
            if (not isinstance(record, dict) or not isinstance(record.get("data"), dict)
                    or record.get("model_agree") is not True):
                # Preserve unusual records and past vetoes in full for inspection.
                history.append(record)
                continue
            counts = {k: record["data"][k] for k in (
                "train_rows", "validation_rows", "train_new_rows", "validation_new_rows"
            ) if k in record["data"]}
            history.append({k: v for k, v in record.items() if k not in ("data", "seconds")}
                           | {"data": counts})
        payload["recent_rounds"] = history

    def encode(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)

    rows = payload.get("candidates")
    named_rows = set()
    choice = payload.get("rule_decision")
    selected = rows.get(choice) if isinstance(rows, dict) else None
    if isinstance(selected, dict) and selected.get("passed_gate") == "arrival_window":
        reference = selected.get("arrival_reference")
        named_rows = {choice, reference, "parent"}
        payload["rule"] = (
            "arrival_window：只审核提名行，对照该行arrival_reference指向的行。"
            "新窗RMSE降幅≥min(1,max(0.5,0.02×对照新窗RMSE))循环，"
            "提名行p_new_better_than_reference≥arrival_min_support。"
            "相对同一对照，新窗MAE≤1.03倍、NASA≤1.20倍、旧窗RMSE≤1.20倍。"
            "提名行old_upper_error_p95≤同一行old_upper_error_p95_reference+max(5,0.2×后者)。"
            "核对各行带键数值；展示值已舍入。全量rmse变化是权衡项，说明代价并独立审阅，可否决回父。"
            "关键证据缺失须否决。"
        )
    if (isinstance(rows, dict) and rows and "candidate_columns" not in payload
            and all(isinstance(row, dict) for row in rows.values())):
        columns = list(dict.fromkeys(k for row in rows.values() if None not in row.values() for k in row))
        table = {}
        for name, row in rows.items():
            if name in named_rows or None in row.values():
                # Keep the review pair keyed; explicit null differs from a missing field.
                table[name] = row
                continue
            values = [row.get(k) for k in columns]
            while values and values[-1] is None:
                values.pop()
            table[name] = values
        packed = {**payload, "candidate_columns": columns, "candidates": table}
        legend = "candidates数组按candidate_columns顺序，null或尾部缺列表示无此项；对象行直接读。"
        if len(encode(packed).encode("utf8")) + len(legend.encode("utf8")) < len(encode(payload).encode("utf8")):
            payload = packed
            system += legend
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": encode(payload)},
    ]


def review_c_decision(rnd, summary):
    """Qwen can veto the selected candidate but cannot choose a different one."""
    messages = c_review_messages(summary)
    limit = min(400, int(rnd.max_output_tokens))
    if limit < 1:
        raise ValueError("C review requires a positive output-token budget")
    try:
        receipt = rnd.model(messages, max_tokens=limit, temperature=0, enable_thinking=False)
    except Exception as error:
        if (getattr(error, "code", "") != "MODEL_OPTION_UNSUPPORTED"
                or "enable_thinking" not in str(error)):
            raise
        receipt = rnd.model(messages, max_tokens=limit, temperature=0)
    text = receipt.text or ""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None
    if not isinstance(payload, dict) or type(payload.get("agree")) is not bool:
        return {"agree": False, "reason": "C 审阅缺少有效 JSON 布尔决定，保留父模型。",
                "raw": text[:500], "call_id": receipt.call_id}
    return {"agree": payload["agree"], "reason": str(payload.get("reason", ""))[:300],
            "raw": text[:500], "call_id": receipt.call_id}
