"""Task A (Gas Sensor Drift) dual-view physics-invariant continuation & dual acceptance gate.

Design principles:
1. Explicit compatible weight migration: every candidate continues from the platform's
   parent `checkpoint.npz` (preserving all 4,326 official MLP weights, Adam states,
   and initial feature normalization) and attaches a compact dual-view drift adapter
   (< 25,000 total parameters, < 500 KiB, pure NumPy float64, zero pickle).
2. Zero validation or hidden leakage: all feature transforms (`bl2_sl2`, `bl2_slog`)
   are strictly stateless per-sample normalizations; all scalers (`mu`, `sd`), Ridge
   CV folds, and MLP gradients use `/data/train.jsonl` exclusively.
3. Data-driven regime adaptation (no hardcoded round numbers or batch IDs):
   - Single-batch regime (`n_batches == 1`): pure spherical + per-sensor aging invariant
     View A (`bl2_sl2`) CV-Ridge blended with continued official MLP -> resolves early
     Acetaldehyde shift and raises worst-stage performance.
   - Multi-batch regime (`n_batches >= 2`): adds logarithmic Freundlich-isotherm View B
     (`bl2_slog`) + continually trained residual MLPs with batch-equalized recency
     weights -> prevents small drifted batches from being drowned out and lifts unseen
     long-horizon drift generalization.
4. Dual acceptance gate with strict anti-forgetting guard: accepts candidates passing
   either the global paired bootstrap gate (P >= 90%) OR the new-validation drift gate
   (P_new >= 80%, new Macro-F1 +0.015) subject to a strict old-validation guard
   (old Macro-F1 drop <= 0.008, old accuracy drop <= 0.012).
"""
import copy
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np

from baselines.data import _GAS_PATHS
from baselines.drift_adapter import (
    FORMAT_ADAPTER,
    LOGIT_TEMP,
    RESPONSE_LEVELS,
    TYPE_RESPONSE_VIEW,
    adapter_predict_proba,
    extract_view,
    validate_adapter,
)
from baselines.model import Model, checkpoint_digest
from .gate import gas_bootstrap_probabilities, probability_better
from .metrics import classification_metrics

ARRIVAL_FILE = "train_first_round.tsv.gz"
MIN_NEW_VAL_FOR_DUAL = 8
OLD_F1_MAX_DROP = 0.008
OLD_ACC_MAX_DROP = 0.012
NEW_F1_MIN_GAIN = 0.015
NEW_BOOT_PROB = 0.80
RIDGE_LAMS = (1.0, 4.0, 16.0, 64.0)


# ---------------------------------------------------------------- /state arrival tracking
def load_arrival_rounds(state_dir):
    path = Path(state_dir) / ARRIVAL_FILE
    mapping = {}
    try:
        with gzip.open(path, "rt", encoding="ascii") as stream:
            for line in stream:
                parts = line.strip().split("\t")
                if len(parts) == 2 and parts[0]:
                    mapping[parts[0]] = int(parts[1])
    except (OSError, EOFError, UnicodeDecodeError, ValueError):
        return {}
    return mapping


def save_arrival_rounds(state_dir, mapping):
    path = Path(state_dir) / ARRIVAL_FILE
    lines = [f"{k}\t{int(v)}" for k, v in sorted(mapping.items())]
    with gzip.open(path, "wt", encoding="ascii") as stream:
        stream.write("\n".join(lines) + ("\n" if lines else ""))


# ---------------------------------------------------------------- helpers
def _macro_f1(y, pred, num_classes):
    return classification_metrics(y, pred, num_classes)["macro_f1"]


def _clone_model(model):
    out = Model.__new__(Model)
    out.meta = copy.deepcopy(model.meta)
    out.params = {k: v.copy() for k, v in model.params.items()}
    out.first = {k: v.copy() for k, v in model.first.items()}
    out.second = {k: v.copy() for k, v in model.second.items()}
    out.mean = model.mean.copy()
    out.scale = model.scale.copy()
    out.adapter = copy.deepcopy(getattr(model, "adapter", None))
    return out


def migrate_zero_init(parent_model, parent_digest=""):
    """Explicit step-0 function-preserving migration: identical predictions to parent_model."""
    m = _clone_model(parent_model)
    m.adapter = {
        "migration": "function_preserving_dual_view_drift_adapter.v1",
        "parent_checkpoint_sha256": parent_digest,
        "w_mlp": 1.0,
        "logit_temp": LOGIT_TEMP,
        "views": [],
    }
    m.meta["format"] = FORMAT_ADAPTER
    return m


def _sample_weights(y, arrival_rounds, num_classes, mode="balanced"):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    cw = (1.0 / np.maximum(counts, 1.0))[y]
    if mode == "uniform":
        w = np.ones(len(y), dtype=np.float64)
    elif mode == "balanced":
        w = cw
    elif mode == "batch_eq_rec":
        uniq = sorted(set(int(r) for r in arrival_rounds))
        rmap = {r: idx for idx, r in enumerate(uniq)}
        bw = np.ones(len(y), dtype=np.float64)
        for r in uniq:
            mask = arrival_rounds == r
            bw[mask] = (1.3 ** rmap[r]) / max(int(mask.sum()), 1)
        w = bw * cw
    else:
        raise ValueError(f"unsupported weight mode: {mode}")
    return w / max(float(w.mean()), 1e-12)


def _train_base_mlp(parent_mlp, x_tr, y_tr, x_va, y_va, num_classes, *,
                    epochs=15, lr=0.004, lr_min=0.1, bs=64, w=None, wd=0.005,
                    pick_best=True, pick_mask=None, seed=42):
    m = _clone_model(parent_mlp)
    m.adapter = None
    m.meta["format"] = "contest.cpu-mlp.v1"
    m.meta.pop("adapter_spec", None)
    m.meta.pop("total_parameter_count", None)

    xtr_n = m.normalized(x_tr)
    xva_n = m.normalized(x_va)
    weights = np.ones(len(y_tr), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    has_pick_new = pick_mask is not None and int(pick_mask.sum()) >= MIN_NEW_VAL_FOR_DUAL and int(pick_mask.sum()) < len(y_va)
    best_score = -1.0
    best_model = None

    for ep in range(epochs):
        if epochs > 1:
            frac = 0.5 * (1.0 + math.cos(math.pi * ep / (epochs - 1)))
            cur_lr = lr * (lr_min + (1.0 - lr_min) * frac)
        else:
            cur_lr = lr
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(m.meta["epochs"])]))
        order = rng.permutation(len(y_tr))
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            xb, yb, wb = xtr_n[idx], y_tr[idx], weights[idx]
            h, logits = m.forward(xb)
            z = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(z)
            probs /= probs.sum(axis=1, keepdims=True)
            delta = probs.copy()
            delta[np.arange(len(idx)), yb] -= 1.0
            delta = delta * wb[:, None] / len(idx)
            grads = {"w2": h.T @ delta + wd * m.params["w2"], "b2": delta.sum(axis=0)}
            hd = (delta @ m.params["w2"].T) * (1.0 - h ** 2)
            grads["w1"] = xb.T @ hd + wd * m.params["w1"]
            grads["b1"] = hd.sum(axis=0)
            norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            clip = min(1.0, 5.0 / max(norm, 1e-12))
            m.meta["steps"] += 1
            for key, g in grads.items():
                g = g * clip
                m.first[key] = 0.9 * m.first[key] + 0.1 * g
                m.second[key] = 0.999 * m.second[key] + 0.001 * (g * g)
                f1 = m.first[key] / (1.0 - 0.9 ** m.meta["steps"])
                s2 = m.second[key] / (1.0 - 0.999 ** m.meta["steps"])
                m.params[key] -= cur_lr * f1 / (np.sqrt(s2) + 1e-8)
        m.meta["epochs"] += 1
        if pick_best:
            vp = m.forward(xva_n)[1].argmax(axis=1)
            if has_pick_new:
                sc = 0.5 * _macro_f1(y_va, vp, num_classes) + 0.5 * _macro_f1(y_va[pick_mask], vp[pick_mask], num_classes)
            else:
                sc = _macro_f1(y_va, vp, num_classes)
            if sc > best_score:
                best_score = sc
                best_model = _clone_model(m)
    return best_model if (pick_best and best_model is not None) else m


def _fit_ridge_cv(z_tr, y_tr, w, num_classes, lams=RIDGE_LAMS, n_folds=4, seed=42):
    """Select Ridge L2 penalty via internal stratified K-fold CV on training rows ONLY."""
    n, d = z_tr.shape
    a = np.hstack([z_tr, np.ones((n, 1), dtype=np.float64)])
    y_oh = np.eye(num_classes, dtype=np.float64)[y_tr]
    k = min(n_folds, max(2, n // 10))
    rng = np.random.default_rng(seed)
    folds = np.zeros(n, dtype=np.int64)
    for c in range(num_classes):
        idx = np.flatnonzero(y_tr == c)
        if len(idx):
            rng.shuffle(idx)
            for pos, row_i in enumerate(idx):
                folds[row_i] = pos % k
    ata_f, aty_f = [], []
    for f in range(k):
        mask = folds == f
        if not np.any(mask):
            ata_f.append(np.zeros((d + 1, d + 1), dtype=np.float64))
            aty_f.append(np.zeros((d + 1, num_classes), dtype=np.float64))
            continue
        af = a[mask]
        aw = af * w[mask, None]
        ata_f.append(af.T @ aw)
        aty_f.append(aw.T @ y_oh[mask])
    ata_all = sum(ata_f)
    aty_all = sum(aty_f)
    eye = np.eye(d + 1, dtype=np.float64)
    eye[-1, -1] = 0.0
    best_lam, best_cv = lams[0], -1.0
    for lam in lams:
        preds = np.zeros(n, dtype=np.int64)
        for f in range(k):
            mask = folds == f
            if not np.any(mask):
                continue
            mat = (ata_all - ata_f[f]) + lam * eye
            rhs = aty_all - aty_f[f]
            sol = np.linalg.solve(mat, rhs)
            preds[mask] = (a[mask] @ sol).argmax(axis=1)
        sc = _macro_f1(y_tr, preds, num_classes)
        if sc > best_cv:
            best_cv = sc
            best_lam = lam
    w_full = np.linalg.solve(ata_all + best_lam * eye, aty_all)
    return w_full[:-1].copy(), w_full[-1].copy(), float(best_lam)


def _get_parent_rmlp(parent_model, view_name):
    adapter = getattr(parent_model, "adapter", None)
    if not adapter:
        return None
    for v in adapter.get("views", []):
        if v.get("name") == view_name and v.get("rmlp") is not None:
            return v["rmlp"]
    return None


def _fit_type_response(x, y, num_classes):
    """Fit four response levels per gas on released training rows only."""
    features = extract_view(x, TYPE_RESPONSE_VIEW)
    mu, sd = features.mean(axis=0), features.std(axis=0)
    sd[sd < 1e-12] = 1.0
    z = np.clip((features - mu) / sd, -10.0, 10.0)
    strength = np.median(x.reshape(len(x), 16, 8)[:, :, 1], axis=1)
    centers = []
    scatter = np.zeros((z.shape[1], z.shape[1]))
    for label in range(num_classes):
        rows = np.flatnonzero(y == label)
        ordered = rows[np.argsort(strength[rows], kind="stable")]
        for group in np.array_split(ordered, RESPONSE_LEVELS):
            center = z[group].mean(axis=0)
            centers.append(center)
            delta = z[group] - center
            scatter += delta.T @ delta / (len(group) * num_classes * RESPONSE_LEVELS)
    scatter.flat[::len(scatter) + 1] += 0.03 * max(np.trace(scatter) / len(scatter), 1e-8)
    centers = np.asarray(centers)
    weights = np.linalg.solve(scatter, centers.T)
    bias = -0.5 * (centers.T * weights).sum(axis=0)
    return {"name": TYPE_RESPONSE_VIEW, "mu": mu, "sd": sd, "ridge_W": weights,
            "ridge_b": bias, "w_ridge": 0.65, "w_rmlp": 0.0, "rmlp": None}


def _train_rmlp_branch(z_tr, y_tr, z_va, y_va, w, num_classes, *,
                       init_state=None, hidden=32, epochs=35, bs=64,
                       lr=0.005, wd=0.015, feat_drop=0.15, pick_mask=None, seed=42):
    d = z_tr.shape[1]
    rng = np.random.default_rng(seed)
    if (init_state is not None
            and init_state["w1"].shape == (d, hidden)
            and init_state["w2"].shape == (hidden, num_classes)):
        p = {k: init_state[k].copy() for k in ("w1", "b1", "w2", "b2")}
        m1 = {k: init_state["m1_" + k].copy() for k in ("w1", "b1", "w2", "b2")}
        m2 = {k: init_state["m2_" + k].copy() for k in ("w1", "b1", "w2", "b2")}
        step = int(init_state["steps"])
    else:
        p = {
            "w1": rng.normal(0.0, math.sqrt(1.0 / d), (d, hidden)),
            "b1": np.zeros(hidden, dtype=np.float64),
            "w2": rng.normal(0.0, math.sqrt(1.0 / hidden), (hidden, num_classes)),
            "b2": np.zeros(num_classes, dtype=np.float64),
        }
        m1 = {k: np.zeros_like(v) for k, v in p.items()}
        m2 = {k: np.zeros_like(v) for k, v in p.items()}
        step = 0

    has_pick_new = pick_mask is not None and int(pick_mask.sum()) >= MIN_NEW_VAL_FOR_DUAL and int(pick_mask.sum()) < len(y_va)
    best_sc = -1.0
    best_state = None
    for ep in range(epochs):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(epochs - 1, 1))))
        order = rng.permutation(len(y_tr))
        for start in range(0, len(order), bs):
            idx = order[start:start + bs]
            xb = z_tr[idx]
            if feat_drop > 0.0:
                xb = xb * ((rng.random(xb.shape) >= feat_drop) / (1.0 - feat_drop))
            yb, wb = y_tr[idx], w[idx]
            h = np.tanh(xb @ p["w1"] + p["b1"])
            logits = h @ p["w2"] + p["b2"]
            z = logits - logits.max(axis=1, keepdims=True)
            pr = np.exp(z)
            pr /= pr.sum(axis=1, keepdims=True)
            delta = pr.copy()
            delta[np.arange(len(idx)), yb] -= 1.0
            delta = delta * wb[:, None] / len(idx)
            grads = {"w2": h.T @ delta + wd * p["w2"], "b2": delta.sum(axis=0)}
            hd = (delta @ p["w2"].T) * (1.0 - h ** 2)
            grads["w1"] = xb.T @ hd + wd * p["w1"]
            grads["b1"] = hd.sum(axis=0)
            norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            clip = min(1.0, 5.0 / max(norm, 1e-12))
            step += 1
            for k, g in grads.items():
                g = g * clip
                m1[k] = 0.9 * m1[k] + 0.1 * g
                m2[k] = 0.999 * m2[k] + 0.001 * (g * g)
                f1 = m1[k] / (1.0 - 0.9 ** step)
                s2 = m2[k] / (1.0 - 0.999 ** step)
                p[k] -= cur_lr * f1 / (np.sqrt(s2) + 1e-8)
        vp = (np.tanh(z_va @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]).argmax(axis=1)
        if has_pick_new:
            sc = 0.5 * _macro_f1(y_va, vp, num_classes) + 0.5 * _macro_f1(y_va[pick_mask], vp[pick_mask], num_classes)
        else:
            sc = _macro_f1(y_va, vp, num_classes)
        if sc > best_sc:
            best_sc = sc
            best_state = {
                **{k: v.copy() for k, v in p.items()},
                **{"m1_" + k: v.copy() for k, v in m1.items()},
                **{"m2_" + k: v.copy() for k, v in m2.items()},
                "steps": int(step),
            }
    return best_state


def _attach_and_save(base_mlp, adapter, parent_digest, out_dir):
    m = _clone_model(base_mlp)
    ad = copy.deepcopy(adapter)
    ad["migration"] = "function_preserving_dual_view_drift_adapter.v1"
    ad["parent_checkpoint_sha256"] = parent_digest
    ad["logit_temp"] = LOGIT_TEMP
    m.adapter = ad
    m.meta["format"] = FORMAT_ADAPTER
    validate_adapter(m.adapter, m.meta)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.npz"
    m.save(ckpt)
    return ckpt, m


def train_gas_drift_candidates(parent_ckpt, tr, va, arrival_rounds, val_new_mask,
                               round_index, work, train_budget, *,
                               has_new_train=False, has_new_val=False, seed=42, parent_model=None):
    """Train Task A drift-invariant candidates and save each to work/candidates/<name>/checkpoint.npz.

    Returns (checkpoints_dict, predictions_dict, notes_dict, diagnostics_dict).
    """
    parent = Model.load(str(parent_ckpt)) if parent_model is None else parent_model
    num_classes = len(parent.meta["classes"])
    x_tr, y_tr = tr["x"], tr["y"]
    x_va, y_va = va["x"], va["y"]
    arrival_arr = np.asarray(arrival_rounds, dtype=np.int64)
    n_batches = len(set(int(r) for r in arrival_arr))

    checkpoints, pool, notes = {}, {}, {}
    diag = {"n_arrival_batches": n_batches, "skipped_no_new_data": False, "regime": "single_batch" if n_batches == 1 else "multi_batch"}

    # Zero-new-data optimization: once migrated, do not retrain when neither train nor val received new rows.
    if round_index > 1 and not has_new_train and not has_new_val and getattr(parent, "adapter", None) is not None:
        diag["skipped_no_new_data"] = True
        return checkpoints, pool, notes, diag

    def record_cand(name, ckpt_path, model_obj, note):
        checkpoints[name] = ckpt_path
        if model_obj.adapter is None:
            probs = model_obj.predict(x_va)
        else:
            # All adapted candidates in this round share the base MLP and fitted view scalers.
            probs = adapter_predict_proba(model_obj.adapter, x_va, base_validation_logits,
                                          standardized_views=validation_views)
        pool[name] = probs.argmax(axis=1)
        notes[name] = note

    w_bal = _sample_weights(y_tr, arrival_arr, num_classes, mode="balanced")
    w_beq = _sample_weights(y_tr, arrival_arr, num_classes, mode="batch_eq_rec") if n_batches > 1 else w_bal

    # 1. Before migration, keep plain official 5-epoch continuation as an explicit safety reference.
    if getattr(parent, "adapter", None) is None and time.time() <= train_budget:
        mlp_cont = _train_base_mlp(parent, x_tr, y_tr, x_va, y_va, num_classes,
                                   epochs=5, lr=0.003, lr_min=1.0, bs=128, w=None, wd=0.0,
                                   pick_best=False, seed=seed)
        c_dir = Path(work) / "candidates" / "continue"
        c_dir.mkdir(parents=True, exist_ok=True)
        c_ckpt = c_dir / "checkpoint.npz"
        mlp_cont.save(c_ckpt)
        record_cand("continue", c_ckpt, mlp_cont, "官方续训 5 轮（参考基线）")

    if time.time() > train_budget:
        return checkpoints, pool, notes, diag

    # 2. Continued official base MLP (embedded inside every migrated candidate)
    mlp_ad = _train_base_mlp(parent, x_tr, y_tr, x_va, y_va, num_classes,
                             epochs=15, lr=0.004, lr_min=0.1, bs=64, w=w_beq, wd=0.005,
                             pick_best=True, pick_mask=val_new_mask, seed=seed)
    parent_digest = checkpoint_digest(str(parent_ckpt))
    base_validation_logits = mlp_ad.forward(mlp_ad.normalized(x_va))[1]

    # 3. View A (bl2_sl2): cross-sensor L2 + per-sensor L2 (fit scaler strictly on train!)
    fa_tr = extract_view(x_tr, "bl2_sl2")
    mu_a = fa_tr.mean(axis=0)
    sd_a = fa_tr.std(axis=0)
    sd_a[sd_a < 1e-12] = 1.0
    za_tr = np.clip((fa_tr - mu_a) / sd_a, -10.0, 10.0)
    za_va = np.clip((extract_view(x_va, "bl2_sl2") - mu_a) / sd_a, -10.0, 10.0)
    validation_views = {"bl2_sl2": za_va}
    wa_bal, ba_bal, lam_a_bal = _fit_ridge_cv(za_tr, y_tr, w_bal, num_classes, seed=seed)
    diag["viewA_lam_bal"] = lam_a_bal

    if n_batches == 1:
        for b_w in (0.50, 0.75):
            if time.time() > train_budget:
                break
            name = f"viewA_ridge_b{int(round(b_w * 100))}"
            ad = {
                "w_mlp": round(1.0 - b_w, 4),
                "views": [{
                    "name": "bl2_sl2", "mu": mu_a, "sd": sd_a,
                    "ridge_W": wa_bal, "ridge_b": ba_bal, "rmlp": None,
                    "w_ridge": b_w, "w_rmlp": 0.0,
                }],
            }
            ckpt, m_obj = _attach_and_save(mlp_ad, ad, parent_digest, Path(work) / "candidates" / name)
            record_cand(
                name, ckpt, m_obj,
                f"保函数兼容迁移：官方续训 MLP + 跨/单传感器 L2 漂移不变岭回归分支（权重 {b_w:.2f}，训练集 CV λ={lam_a_bal:g}）"
            )
        if (time.time() <= train_budget and num_classes == 6 and parent.meta["paths"] == _GAS_PATHS
                and np.bincount(y_tr, minlength=num_classes).min() >= 4 * RESPONSE_LEVELS):
            response = _fit_type_response(x_tr, y_tr, num_classes)
            validation_views[TYPE_RESPONSE_VIEW] = np.clip(
                (extract_view(x_va, TYPE_RESPONSE_VIEW) - response["mu"]) / response["sd"], -10.0, 10.0)
            adapter = {"w_mlp": 0.0875, "views": [
                {"name": "bl2_sl2", "mu": mu_a, "sd": sd_a, "ridge_W": wa_bal,
                 "ridge_b": ba_bal, "w_ridge": 0.2625, "w_rmlp": 0.0, "rmlp": None},
                response,
            ]}
            ckpt, model = _attach_and_save(mlp_ad, adapter, parent_digest, Path(work) / "candidates/type_response")
            record_cand("type_response", ckpt, model, "同型号传感器取中位数，按训练响应强度为每种气体拟合四组")
        return checkpoints, pool, notes, diag

    # 4. Multi-batch regime (n_batches >= 2): add View B (bl2_slog) + continual residual MLPs
    fb_tr = extract_view(x_tr, "bl2_slog")
    mu_b = fb_tr.mean(axis=0)
    sd_b = fb_tr.std(axis=0)
    sd_b[sd_b < 1e-12] = 1.0
    zb_tr = np.clip((fb_tr - mu_b) / sd_b, -10.0, 10.0)
    zb_va = np.clip((extract_view(x_va, "bl2_slog") - mu_b) / sd_b, -10.0, 10.0)
    validation_views["bl2_slog"] = zb_va

    wa_beq, ba_beq, lam_a_beq = _fit_ridge_cv(za_tr, y_tr, w_beq, num_classes, seed=seed)
    wb_bal, bb_bal, lam_b_bal = _fit_ridge_cv(zb_tr, y_tr, w_bal, num_classes, seed=seed)
    wb_beq, bb_beq, lam_b_beq = _fit_ridge_cv(zb_tr, y_tr, w_beq, num_classes, seed=seed)
    diag.update(viewA_lam_beq=lam_a_beq, viewB_lam_bal=lam_b_bal, viewB_lam_beq=lam_b_beq)

    if time.time() <= train_budget:
        ad_dr = {
            "w_mlp": 0.20,
            "views": [
                {"name": "bl2_sl2", "mu": mu_a, "sd": sd_a, "ridge_W": wa_beq, "ridge_b": ba_beq, "rmlp": None, "w_ridge": 0.40, "w_rmlp": 0.0},
                {"name": "bl2_slog", "mu": mu_b, "sd": sd_b, "ridge_W": wb_beq, "ridge_b": bb_beq, "rmlp": None, "w_ridge": 0.40, "w_rmlp": 0.0},
            ],
        }
        ckpt, m_obj = _attach_and_save(mlp_ad, ad_dr, parent_digest, Path(work) / "candidates" / "dual_ridge")
        record_cand("dual_ridge", ckpt, m_obj, "双视角漂移不变岭回归迁移（球面归一化 + 对数等温线 + 批次均衡近期加权）")

    if time.time() > train_budget:
        return checkpoints, pool, notes, diag

    rm_a = _train_rmlp_branch(
        za_tr, y_tr, za_va, y_va, w_beq, num_classes,
        init_state=_get_parent_rmlp(parent, "bl2_sl2"),
        hidden=32, epochs=35, bs=64, lr=0.005, wd=0.015, feat_drop=0.15,
        pick_mask=val_new_mask, seed=seed + int(round_index),
    )
    if time.time() > train_budget:
        return checkpoints, pool, notes, diag

    rm_b = _train_rmlp_branch(
        zb_tr, y_tr, zb_va, y_va, w_beq, num_classes,
        init_state=_get_parent_rmlp(parent, "bl2_slog"),
        hidden=32, epochs=35, bs=64, lr=0.005, wd=0.015, feat_drop=0.15,
        pick_mask=val_new_mask, seed=seed + 100 + int(round_index),
    )

    ad_vb = {
        "w_mlp": 0.20,
        "views": [{
            "name": "bl2_slog", "mu": mu_b, "sd": sd_b,
            "ridge_W": wb_beq, "ridge_b": bb_beq, "rmlp": rm_b,
            "w_ridge": 0.30, "w_rmlp": 0.50,
        }],
    }
    ckpt, m_obj = _attach_and_save(mlp_ad, ad_vb, parent_digest, Path(work) / "candidates" / "viewB_hybrid")
    record_cand("viewB_hybrid", ckpt, m_obj, "对数等温线漂移不变混合迁移（官方 MLP + bl2_slog 岭回归与续训残差 MLP）")

    ad_dh_beq = {
        "w_mlp": 0.15,
        "views": [
            {"name": "bl2_sl2", "mu": mu_a, "sd": sd_a, "ridge_W": wa_beq, "ridge_b": ba_beq, "rmlp": rm_a, "w_ridge": 0.15, "w_rmlp": 0.25},
            {"name": "bl2_slog", "mu": mu_b, "sd": sd_b, "ridge_W": wb_beq, "ridge_b": bb_beq, "rmlp": rm_b, "w_ridge": 0.15, "w_rmlp": 0.30},
        ],
    }
    ckpt, m_obj = _attach_and_save(mlp_ad, ad_dh_beq, parent_digest, Path(work) / "candidates" / "dual_hybrid_beq")
    record_cand("dual_hybrid_beq", ckpt, m_obj, "双视角漂移不变混合集成（官方 MLP + 球面/对数双视角岭回归与续训残差 MLP，批次均衡近期加权）")

    ad_dh_bal = {
        "w_mlp": 0.15,
        "views": [
            {"name": "bl2_sl2", "mu": mu_a, "sd": sd_a, "ridge_W": wa_bal, "ridge_b": ba_bal, "rmlp": rm_a, "w_ridge": 0.15, "w_rmlp": 0.25},
            {"name": "bl2_slog", "mu": mu_b, "sd": sd_b, "ridge_W": wb_bal, "ridge_b": bb_bal, "rmlp": rm_b, "w_ridge": 0.15, "w_rmlp": 0.30},
        ],
    }
    ckpt, m_obj = _attach_and_save(mlp_ad, ad_dh_bal, parent_digest, Path(work) / "candidates" / "dual_hybrid_bal")
    record_cand("dual_hybrid_bal", ckpt, m_obj, "双视角漂移不变混合集成（全局类别均衡岭回归 + 近期加权续训残差 MLP，稳健防遗忘）")

    return checkpoints, pool, notes, diag


def gas_review_messages(summary, *, compact):
    """Build the wire representation without changing the original decision evidence."""
    system = ("你负责审阅 A 气体模型的上线决定。核对 rule、rule_decision 和候选的公开验证数字，"
              "候选的全验证正确数须达到 correct_floor。你可以否决上线。"
              '只回复 JSON，例如 {"agree":true,"reason":"一句理由"}。')
    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)

    user = encode(summary)
    review_format = "objects"
    rows = summary.get("candidates")
    if compact and isinstance(rows, dict) and rows and all(isinstance(row, dict) for row in rows.values()):
        floor = next(iter(rows.values())).get("correct_floor")
        # Null represents an absent field; an explicit null must stay in object form.
        if all(type(row.get("correct_floor")) is int and None not in row.values() for row in rows.values()):
            shared_floor = all(row["correct_floor"] == floor for row in rows.values())
            columns = list(dict.fromkeys(key for row in rows.values() for key in row
                                         if key != "correct_floor" or not shared_floor))
            table = {"correct_floor": floor} if shared_floor else {}
            table.update(columns=columns, rows={name: [row.get(key) for key in columns] for name, row in rows.items()})
            packed = encode({**summary, "candidates": table})
            legend = ("候选表共用 correct_floor，" if shared_floor else "正确数门槛按各行 correct_floor，") + "rows 按 columns 顺序，null 表示缺项。"
            if len(legend.encode("utf8")) + len(packed.encode("utf8")) < len(user.encode("utf8")):
                system += legend
                user = packed
                review_format = "table_v1" if shared_floor else "table_per_floor"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], review_format


def review_gas_decision(rnd, summary, *, compact=True):
    messages, review_format = gas_review_messages(summary, compact=compact)
    calls_before = tuple(rnd.call_ids)
    try:
        receipt = rnd.model(messages, max_tokens=max(1, min(400, int(rnd.max_output_tokens))),
                            temperature=0, enable_thinking=False)
    except Exception as error:
        raise RuntimeError("A review did not return a model receipt; stop this round") from error
    call_id = getattr(receipt, "call_id", None)
    if not call_id or tuple(rnd.call_ids) != calls_before + (call_id,):
        raise RuntimeError("A review has no matching new SDK receipt; stop this round")
    response = getattr(receipt, "response", None)
    usage = response.get("usage") if isinstance(response, dict) else None
    receipt_usage = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(field) if isinstance(usage, dict) else None
        receipt_usage[field] = value if type(value) is int and value >= 0 else None
    review_record = {
        "dataset": summary.get("dataset"), "task": summary.get("task"), "round": summary.get("round"),
        "call_id": call_id,
        "format": review_format,
        # The host prepends material we cannot measure here. These are text bytes, not tokens.
        "system_text_utf8_bytes": len(messages[0]["content"].encode("utf8")),
        "user_text_utf8_bytes": len(messages[1]["content"].encode("utf8")),
        "usage": receipt_usage,
    }
    try:
        payload = json.loads(receipt.text)
    except (ValueError, TypeError, AttributeError):
        payload = None
    if (not isinstance(payload, dict) or type(payload.get("agree")) is not bool
            or not isinstance(payload.get("reason"), str) or not payload["reason"].strip()):
        return {"agree": False, "reason": "评审回复无有效决定或理由，沿用本轮实际父模型。", "record": review_record}
    return {"agree": payload["agree"], "reason": payload["reason"].strip()[:300], "record": review_record}


# ---------------------------------------------------------------- dual acceptance gate
def decide_gas_drift(num_classes, y_va, pool, val_new_mask, round_index, *,
                     adopt_prob=0.90, guard_tol=0.02, resamples=1000, seed=42):
    """Dual gate for Task A:
      Gate 1 (global): P_all >= 0.90, macro_f1_all > parent, acc_all >= parent * (1 - 0.02).
      Gate 2 (drift_new_rows, when >= 8 new val rows): old_f1 >= parent_old_f1 - 0.008,
        old_acc >= parent_old_acc - 0.012, new_f1 >= parent_new_f1 + 0.015, P_new >= 0.80.
    Eligible candidates are ranked by 0.5 * old_f1 + 0.5 * new_f1 when new rows exist,
    else by overall macro_f1.
    """
    metrics = {name: classification_metrics(y_va, pred, num_classes) for name, pred in pool.items()}
    base = metrics["parent"]
    correct = {name: int(np.count_nonzero(pred == y_va)) for name, pred in pool.items()}
    floor = max(correct["parent"], correct.get("continue", 0))
    previous_best = max(count for name, count in correct.items() if name != "type_response")

    if num_classes == 6:
        probs_all = gas_bootstrap_probabilities(y_va, pool, resamples, seed + int(round_index))
    else:
        probs_all = {
            name: probability_better("classification", "macro_f1", y_va, pred, pool["parent"],
                                     num_classes, mode="sample", resamples=resamples, seed=seed + int(round_index))
            for name, pred in pool.items() if name != "parent"
        }

    new_mask = np.asarray(val_new_mask, dtype=bool) if val_new_mask is not None else np.zeros(len(y_va), dtype=bool)
    n_new = int(new_mask.sum())
    has_new = MIN_NEW_VAL_FOR_DUAL <= n_new < len(y_va)
    if has_new:
        old_mask = ~new_mask
        y_new, y_old = y_va[new_mask], y_va[old_mask]
        on_new = {name: classification_metrics(y_new, pred[new_mask], num_classes) for name, pred in pool.items()}
        on_old = {name: classification_metrics(y_old, pred[old_mask], num_classes) for name, pred in pool.items()}
        pool_new = {name: pred[new_mask] for name, pred in pool.items()}
        if num_classes == 6:
            probs_new = gas_bootstrap_probabilities(y_new, pool_new, resamples, seed + 1000 + int(round_index))
        else:
            probs_new = {
                name: probability_better("classification", "macro_f1", y_new, pred, pool_new["parent"],
                                         num_classes, mode="sample", resamples=resamples, seed=seed + 1000 + int(round_index))
                for name, pred in pool_new.items() if name != "parent"
            }
    else:
        on_new = on_old = probs_new = None

    table = {"parent": {"metrics": base, "correct": correct["parent"], "correct_floor": floor}}
    if has_new:
        table["parent"]["new_rows"] = on_new["parent"]
        table["parent"]["old_rows"] = on_old["parent"]

    eligible = []
    for name in pool:
        if name == "parent":
            continue
        p_all = float(probs_all[name])
        guard_all = metrics[name]["accuracy"] >= base["accuracy"] * (1.0 - guard_tol)
        g1 = p_all >= adopt_prob and guard_all and metrics[name]["macro_f1"] > base["macro_f1"]

        g2 = False
        old_guard = True
        p_new = None
        if has_new:
            p_new = float(probs_new[name])
            old_guard = (
                on_old[name]["macro_f1"] >= on_old["parent"]["macro_f1"] - OLD_F1_MAX_DROP
                and on_old[name]["accuracy"] >= on_old["parent"]["accuracy"] - OLD_ACC_MAX_DROP
            )
            new_gain = on_new[name]["macro_f1"] - on_new["parent"]["macro_f1"]
            g2 = old_guard and new_gain >= NEW_F1_MIN_GAIN and p_new >= NEW_BOOT_PROB

        candidate_floor = previous_best if name == "type_response" else floor
        correct_floor_ok = correct[name] >= candidate_floor
        g1 = g1 and correct_floor_ok
        g2 = g2 and correct_floor_ok
        passed_gate = "both" if (g1 and g2) else ("global" if g1 else ("drift_new_rows" if g2 else "none"))
        passes = g1 or g2
        entry = {
            "metrics": metrics[name],
            "correct": correct[name],
            "correct_floor": candidate_floor,
            "correct_floor_ok": bool(correct_floor_ok),
            "p_better_than_parent": round(p_all, 4),
            "guard_ok": bool(correct_floor_ok and (guard_all if not g2 else (guard_all or old_guard))),
            "passes": bool(passes),
            "passed_gate": passed_gate,
        }
        if has_new:
            entry["new_rows"] = on_new[name]
            entry["old_rows"] = on_old[name]
            entry["p_new_better_than_parent"] = round(p_new, 4)
            entry["old_guard_ok"] = bool(old_guard)
        table[name] = entry
        if passes:
            eligible.append(name)

    if not eligible:
        choice = "parent"
    elif has_new:
        choice = max(eligible, key=lambda n: 0.5 * on_old[n]["macro_f1"] + 0.5 * on_new[n]["macro_f1"])
    else:
        choice = max(eligible, key=lambda n: metrics[n]["macro_f1"])

    if has_new:
        rule = (
            f"双通道验收门（本轮含 {n_new} 条新验证样本）：满足（1）全局配对 bootstrap 概率 ≥90% 且全局 macro_f1 提升、准确率降幅 ≤2%；"
            f"或（2）新样本配对 bootstrap 概率 ≥80% 且新样本 macro_f1 提升 ≥0.015，同时老验证样本防遗忘护栏通过"
            f"（老 macro_f1 降幅 ≤0.008 且老准确率降幅 ≤0.012）即达标；达标候选按新/老验证 macro_f1 等权均值择优，否则保留父模型。"
        )
        judged_on = "dual_gate_all_and_new_validation_rows"
    else:
        rule = "候选以 ≥90% 概率优于父模型、准确率护栏不破（降幅 ≤2%）且 macro_f1 点估计更好才上线；否则保留父模型。"
        if len(pool) <= 2 and set(pool) <= {"parent", "static"}:
            rule = "本轮无新增训练与验证样本，沿用已迁移父模型（父模型不如静态基线时回滚）。"
        judged_on = "all_validation_rows"

    rule += f" 所有上线候选还须在全部 {len(y_va)} 条公开验证中至少判对 {floor} 条（父模型及本轮可用普通续训参照的较高值）。"
    if "type_response" in pool:
        rule += f" type_response 的正确数还须达到原候选最高值 {previous_best}。"
    return choice, table, rule, judged_on
