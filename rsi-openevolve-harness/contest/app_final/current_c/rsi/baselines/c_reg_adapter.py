"""Stateless condition-normalized residual adapter for CPU regression checkpoints (Task C).

Explicit, function-preserving weight migration from an official `contest.cpu-mlp.v1`
regression checkpoint: every official MLP weight, Adam state, input scaler, and target
scaler stays intact, while a lightweight auxiliary residual branch operates on stateless
per-sample operating-condition-normalized features:
  1. Nearest-centroid operating-regime assignment from `settings` (3 features -> K regimes).
  2. Per-regime sensor z-scoring (`cond_mu`, `cond_sd`) fit strictly on public training data.
  3. Degree-2 sensor interaction Ridge residual (`dy1`) + optional multi-head fused SiLU
     residual MLP ensemble (`dy2`) + smooth high-RUL `tanh` soft cap.

All tensors are stored as pure NumPy arrays inside `checkpoint.npz` (`allow_pickle=False`),
with `total_parameter_count < 100,000` and zero validation leakage.
"""
import json
import math
from functools import lru_cache
import numpy as np

FORMAT_REG_ADAPTER = "contest.cpu-mlp-reg-adapter.v1"
MAX_TOTAL_PARAMETERS = 99999
MAX_REGIMES = 12
MAX_HEADS = 8
Z_CLIP = 8.0
PRIOR_KNOTS = np.arange(0.0, 321.0, 20.0)


def parse_c_feature_indices(paths):
    """Dynamically resolve (setting_idx, sensor_idx) from checkpoint feature paths.

    Returns (setting_idx, sensor_idx) as lists of ints, or None if the schema does not
    contain both `settings` and `sensors` arrays.
    """
    settings = []
    sensors = []
    for col, raw in enumerate(paths):
        try:
            parts = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if (
            isinstance(parts, list)
            and len(parts) == 2
            and isinstance(parts[0], list)
            and isinstance(parts[1], list)
            and len(parts[0]) == 2
            and len(parts[1]) == 2
            and parts[0][0] == "key"
            and parts[1][0] == "index"
            and isinstance(parts[1][1], int)
        ):
            key, idx = parts[0][1], parts[1][1]
            if key == "settings":
                settings.append((idx, col))
            elif key == "sensors":
                sensors.append((idx, col))
    if not settings or not sensors:
        return None
    settings.sort(key=lambda t: t[0])
    sensors.sort(key=lambda t: t[0])
    return [c for _, c in settings], [c for _, c in sensors]


def silu(u):
    u_c = np.clip(u, -20.0, 20.0)
    return u_c / (1.0 + np.exp(-u_c))


def silu_and_grad(u):
    u_c = np.clip(u, -20.0, 20.0)
    sig = 1.0 / (1.0 + np.exp(-u_c))
    h = u_c * sig
    dh = sig * (1.0 + u_c * (1.0 - sig))
    return h, dh


def poly2_dim(n_act, n_regimes):
    return n_act + (n_act * (n_act + 1)) // 2 + n_act + n_regimes + 3


def mlp_input_dim(n_act, n_pairs, n_regimes):
    return n_act + n_pairs + n_regimes + 1


@lru_cache(maxsize=16)
def _sensor_product_indices(n_act):
    """The upper triangle depends only on the number of active sensor columns."""
    left, right = np.triu_indices(n_act)
    left.setflags(write=False)
    right.setflags(write=False)
    return left, right


def extract_cond_features(reg_adapter, x, bp):
    """Stateless per-sample feature extraction for the C regression residual adapter.

    Returns (z_act, diffs, oh, bp_norm, phi_poly, x_mlp).
    """
    x = np.asarray(x, dtype=np.float64)
    bp = np.asarray(bp, dtype=np.float64).ravel()
    n = x.shape[0]
    setting_idx = reg_adapter["setting_idx"]
    sensor_idx = reg_adapter["sensor_idx"]
    st_mu = reg_adapter["st_mu"]
    st_sd = reg_adapter["st_sd"]
    centroids = reg_adapter["centroids"]
    cond_mu = reg_adapter["cond_mu"]
    cond_sd = reg_adapter["cond_sd"]
    act_idx = reg_adapter["act_idx"]
    pair_idx = reg_adapter["pair_idx"]
    k_count = centroids.shape[0]

    st = (x[:, setting_idx] - st_mu) / st_sd
    # Nearest operating-condition centroid
    d2 = np.sum((st[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    lbl = np.argmin(d2, axis=1)

    sen = x[:, sensor_idx]
    z_all = np.clip((sen - cond_mu[lbl]) / cond_sd[lbl], -Z_CLIP, Z_CLIP)
    z_act = z_all[:, act_idx]

    oh = np.zeros((n, k_count), dtype=np.float64)
    oh[np.arange(n), lbl] = 1.0
    bp_norm = ((bp - 100.0) / 60.0)[:, None]

    n_act = z_act.shape[1]
    iu, ju = _sensor_product_indices(n_act)
    poly = z_act[:, iu] * z_act[:, ju]
    phi_poly = np.hstack([z_act, poly, z_act * bp_norm, oh, bp_norm, bp_norm * bp_norm, np.ones((n, 1))])

    if pair_idx.shape[0] > 0:
        diffs = np.clip(z_all[:, pair_idx[:, 0]] - z_all[:, pair_idx[:, 1]], -Z_CLIP, Z_CLIP)
        x_mlp = np.hstack([z_act, diffs, oh, bp_norm])
    else:
        diffs = np.zeros((n, 0), dtype=np.float64)
        x_mlp = np.hstack([z_act, oh, bp_norm])
    return z_act, diffs, oh, bp_norm, phi_poly, x_mlp


def mlp_ensemble_forward(reg_adapter, x_mlp):
    """Vectorized multi-head SiLU MLP forward pass using BLAS matmul. Returns (N,) mean residual."""
    w1 = reg_adapter["mlp_w1"]   # (M, D_in, H1)
    b1 = reg_adapter["mlp_b1"]   # (M, H1)
    w2 = reg_adapter["mlp_w2"]   # (M, H1, H2)
    b2 = reg_adapter["mlp_b2"]   # (M, H2)
    w3 = reg_adapter["mlp_w3"]   # (M, H2, 1)
    b3 = reg_adapter["mlp_b3"]   # (M, 1)

    m_heads = w1.shape[0]
    acc = np.zeros(x_mlp.shape[0], dtype=np.float64)
    for m in range(m_heads):
        h1 = silu(x_mlp @ w1[m] + b1[m])
        h2 = silu(h1 @ w2[m] + b2[m])
        acc += (h2 @ w3[m] + b3[m])[:, 0]
    return acc / float(m_heads)


def apply_softcap(pred, cap, span):
    pred = np.maximum(0.0, pred)
    if cap > 0.0 and span > 0.0:
        excess = np.maximum(0.0, pred - cap)
        return np.where(pred <= cap, pred, cap + span * np.tanh(excess / span))
    return pred


def supported_offset(prediction, profile):
    knots=np.asarray(profile["knots"])
    values=np.asarray(profile["offset"])
    width=profile["width"]
    distance=np.maximum(0.,np.maximum(knots[0]-prediction,prediction-knots[-1]))
    return np.interp(prediction,knots,values)*np.exp(-.5*(distance/width)**2)


def reg_adapter_predict(reg_adapter, x, base_logits, meta):
    """Stateless prediction combining official base MLP with condition-normalized residual adapter."""
    bp = np.maximum(0.0, base_logits[:, 0] * meta["target_scale"] + meta["target_mean"])
    _, _, _, _, phi_poly, x_mlp = extract_cond_features(reg_adapter, x, bp)
    dy = np.zeros_like(bp)
    w_poly = float(reg_adapter.get("w_poly", 0.0))
    if w_poly != 0.0 and reg_adapter.get("ridge_w") is not None:
        dy = dy + w_poly * (phi_poly @ reg_adapter["ridge_w"])
    w_mlp = float(reg_adapter.get("w_mlp", 0.0))
    if w_mlp != 0.0 and reg_adapter.get("mlp_w1") is not None:
        dy = dy + w_mlp * mlp_ensemble_forward(reg_adapter, x_mlp)
    raw = np.maximum(0.0, bp + dy)
    cap = float(reg_adapter.get("softcap_cap", 0.0))
    span = float(reg_adapter.get("softcap_span", 25.0))
    prediction = apply_softcap(raw, cap, span)
    if "prior_curve" in reg_adapter:
        prediction = np.maximum(0.0, prediction + np.interp(prediction, PRIOR_KNOTS, reg_adapter["prior_curve"]))
    if "arrival_calibration" in reg_adapter:
        center, scale, slope, offset, strength = reg_adapter["arrival_calibration"]
        z = np.abs(prediction - center) / scale
        near = np.exp(-0.5 * np.maximum(0.0, z - 1.0) ** 2)
        correction = offset + (slope - 1.0) * (prediction - center)
        prediction = np.maximum(0.0, prediction + strength * near * correction)
    for profile in reg_adapter.get("supported_updates",[]):
        prediction=np.maximum(0.,prediction+supported_offset(prediction,profile))
    return prediction


def reg_adapter_param_count(reg_adapter):
    total = len(reg_adapter.get("prior_curve", [])) + len(reg_adapter.get("arrival_calibration", []))
    updates=reg_adapter.get("supported_updates",[])
    if not isinstance(updates,list) or len(updates)>3:
        raise ValueError("invalid C calibration history")
    for profile in updates:
        if set(profile)!={"knots","offset","width"}:
            raise ValueError("invalid C calibration fields")
        knots=np.asarray(profile["knots"],dtype=float); off=np.asarray(profile["offset"],dtype=float)
        width=profile["width"]
        if (knots.ndim!=1 or not 1<=len(knots)<=8 or off.shape!=knots.shape or
                not np.isfinite(knots).all() or not np.all(np.diff(knots)>0) or not np.isfinite(off).all() or
                np.max(abs(off))>50.001 or not isinstance(width,(float,int)) or not 4.<=width<=35.):
            raise ValueError("invalid C calibration support")
        total+=2*len(knots)+1
    for key in ("st_mu", "st_sd", "centroids", "cond_mu", "cond_sd", "ridge_w",
                "mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2", "mlp_w3", "mlp_b3"):
        arr = reg_adapter.get(key)
        if arr is not None:
            total += int(arr.size)
    return total


def validate_reg_adapter(reg_adapter, meta):
    if "arrival_calibration" in reg_adapter:
        cal = reg_adapter["arrival_calibration"]
        if (not isinstance(cal, list) or len(cal) != 5
                or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in cal)
                or cal[1] <= 0 or not 0 <= cal[2] <= 2 or not 0 <= cal[4] <= 1):
            raise ValueError("invalid arrival calibration")
    if not isinstance(reg_adapter, dict):
        raise ValueError("invalid reg_adapter container")
    if meta.get("task") != "regression":
        raise ValueError("regression adapter is only supported for regression")
    if "prior_curve" in reg_adapter:
        curve = np.asarray(reg_adapter["prior_curve"], dtype=np.float64)
        if curve.shape != PRIOR_KNOTS.shape or not np.isfinite(curve).all() or np.any(np.abs(curve) > 75.):
            raise ValueError("Invalid prior correction")
    input_dim = len(meta["paths"])

    for key in ("setting_idx", "sensor_idx", "act_idx"):
        arr = reg_adapter.get(key)
        if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.size == 0 or arr.dtype != np.dtype("int64"):
            raise ValueError(f"invalid reg_adapter {key}")
    setting_idx = reg_adapter["setting_idx"]
    sensor_idx = reg_adapter["sensor_idx"]
    act_idx = reg_adapter["act_idx"]
    pair_idx = reg_adapter.get("pair_idx")
    if not isinstance(pair_idx, np.ndarray) or pair_idx.ndim != 2 or pair_idx.shape[1] != 2 or pair_idx.dtype != np.dtype("int64"):
        raise ValueError("invalid reg_adapter pair_idx")

    if np.any(setting_idx < 0) or np.any(setting_idx >= input_dim):
        raise ValueError("setting_idx out of bounds")
    if np.any(sensor_idx < 0) or np.any(sensor_idx >= input_dim):
        raise ValueError("sensor_idx out of bounds")
    n_set = int(setting_idx.size)
    n_sen = int(sensor_idx.size)
    n_act = int(act_idx.size)
    n_pairs = int(pair_idx.shape[0])
    if np.any(act_idx < 0) or np.any(act_idx >= n_sen):
        raise ValueError("act_idx out of bounds")
    if n_pairs > 0 and (np.any(pair_idx < 0) or np.any(pair_idx >= n_sen)):
        raise ValueError("pair_idx out of bounds")

    st_mu = reg_adapter.get("st_mu")
    st_sd = reg_adapter.get("st_sd")
    centroids = reg_adapter.get("centroids")
    cond_mu = reg_adapter.get("cond_mu")
    cond_sd = reg_adapter.get("cond_sd")
    for name, arr in (("st_mu", st_mu), ("st_sd", st_sd), ("centroids", centroids),
                      ("cond_mu", cond_mu), ("cond_sd", cond_sd)):
        if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype("float64") or not np.all(np.isfinite(arr)):
            raise ValueError(f"invalid reg_adapter {name}")
    if st_mu.shape != (n_set,) or st_sd.shape != (n_set,) or np.any(st_sd <= 0):
        raise ValueError("invalid reg_adapter setting scaler")
    if centroids.ndim != 2 or not (1 <= centroids.shape[0] <= MAX_REGIMES) or centroids.shape[1] != n_set:
        raise ValueError("invalid reg_adapter centroids")
    k_count = int(centroids.shape[0])
    if cond_mu.shape != (k_count, n_sen) or cond_sd.shape != (k_count, n_sen) or np.any(cond_sd <= 0):
        raise ValueError("invalid reg_adapter condition stats")

    for name in ("w_poly", "w_mlp", "softcap_cap", "softcap_span"):
        val = reg_adapter.get(name)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"invalid reg_adapter scalar {name}")
    if float(reg_adapter["softcap_cap"]) < 0.0 or float(reg_adapter["softcap_span"]) <= 0.0:
        raise ValueError("invalid reg_adapter softcap parameters")

    ridge_w = reg_adapter.get("ridge_w")
    if ridge_w is not None:
        exp_p = poly2_dim(n_act, k_count)
        if (not isinstance(ridge_w, np.ndarray) or ridge_w.dtype != np.dtype("float64")
                or ridge_w.shape != (exp_p,) or not np.all(np.isfinite(ridge_w))):
            raise ValueError("invalid reg_adapter ridge_w")

    has_mlp = reg_adapter.get("mlp_w1") is not None
    if has_mlp:
        d_in = mlp_input_dim(n_act, n_pairs, k_count)
        w1 = reg_adapter.get("mlp_w1")
        b1 = reg_adapter.get("mlp_b1")
        w2 = reg_adapter.get("mlp_w2")
        b2 = reg_adapter.get("mlp_b2")
        w3 = reg_adapter.get("mlp_w3")
        b3 = reg_adapter.get("mlp_b3")
        for name, arr in (("mlp_w1", w1), ("mlp_b1", b1), ("mlp_w2", w2),
                          ("mlp_b2", b2), ("mlp_w3", w3), ("mlp_b3", b3)):
            if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype("float64") or not np.all(np.isfinite(arr)):
                raise ValueError(f"invalid reg_adapter {name}")
        if w1.ndim != 3 or not (1 <= w1.shape[0] <= MAX_HEADS) or w1.shape[1] != d_in or w1.shape[2] < 1:
            raise ValueError("invalid reg_adapter mlp_w1 shape")
        m_heads, _, h1 = w1.shape
        if w2.ndim != 3 or w2.shape[0] != m_heads or w2.shape[1] != h1 or w2.shape[2] < 1:
            raise ValueError("invalid reg_adapter mlp_w2 shape")
        h2 = w2.shape[2]
        if (b1.shape != (m_heads, h1) or b2.shape != (m_heads, h2)
                or w3.shape != (m_heads, h2, 1) or b3.shape != (m_heads, 1)):
            raise ValueError("invalid reg_adapter mlp tensor shapes")

    total = int(meta["parameter_count"]) + reg_adapter_param_count(reg_adapter)
    if total > MAX_TOTAL_PARAMETERS:
        raise ValueError(f"total parameters {total} exceeds limit {MAX_TOTAL_PARAMETERS}")
    return total


def expected_reg_adapter_array_names(spec):
    names = {
        "reg_setting_idx", "reg_sensor_idx", "reg_act_idx", "reg_pair_idx",
        "reg_st_mu", "reg_st_sd", "reg_centroids", "reg_cond_mu", "reg_cond_sd",
    }
    if spec.get("has_ridge"):
        names.add("reg_ridge_w")
    if spec.get("has_mlp"):
        names.update({"reg_mlp_w1", "reg_mlp_b1", "reg_mlp_w2", "reg_mlp_b2", "reg_mlp_w3", "reg_mlp_b3"})
    return names


def reg_adapter_to_arrays_and_spec(reg_adapter):
    arrays = {
        "reg_setting_idx": np.asarray(reg_adapter["setting_idx"], dtype=np.int64),
        "reg_sensor_idx": np.asarray(reg_adapter["sensor_idx"], dtype=np.int64),
        "reg_act_idx": np.asarray(reg_adapter["act_idx"], dtype=np.int64),
        "reg_pair_idx": np.asarray(reg_adapter["pair_idx"], dtype=np.int64),
        "reg_st_mu": np.asarray(reg_adapter["st_mu"], dtype=np.float64),
        "reg_st_sd": np.asarray(reg_adapter["st_sd"], dtype=np.float64),
        "reg_centroids": np.asarray(reg_adapter["centroids"], dtype=np.float64),
        "reg_cond_mu": np.asarray(reg_adapter["cond_mu"], dtype=np.float64),
        "reg_cond_sd": np.asarray(reg_adapter["cond_sd"], dtype=np.float64),
    }
    has_ridge = reg_adapter.get("ridge_w") is not None
    if has_ridge:
        arrays["reg_ridge_w"] = np.asarray(reg_adapter["ridge_w"], dtype=np.float64)
    has_mlp = reg_adapter.get("mlp_w1") is not None
    if has_mlp:
        for key in ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2", "mlp_w3", "mlp_b3"):
            arrays["reg_" + key] = np.asarray(reg_adapter[key], dtype=np.float64)
    spec = {
        "version": 1,
        "has_ridge": bool(has_ridge),
        "has_mlp": bool(has_mlp),
        "w_poly": float(reg_adapter.get("w_poly", 1.0 if has_ridge else 0.0)),
        "w_mlp": float(reg_adapter.get("w_mlp", 1.0 if has_mlp else 0.0)),
        "softcap_cap": float(reg_adapter.get("softcap_cap", 0.0)),
        "softcap_span": float(reg_adapter.get("softcap_span", 25.0)),
    }
    if "arrival_calibration" in reg_adapter:
        spec["arrival_calibration"] = list(reg_adapter["arrival_calibration"])
    if "prior_curve" in reg_adapter:
        spec["prior_curve"] = list(reg_adapter["prior_curve"])
    if "supported_updates" in reg_adapter:
        spec["supported_updates"]=reg_adapter["supported_updates"]
    return arrays, spec


def reg_adapter_from_arrays_and_spec(arrays, spec):
    reg_adapter = {
        "setting_idx": arrays["reg_setting_idx"].astype(np.int64, copy=True),
        "sensor_idx": arrays["reg_sensor_idx"].astype(np.int64, copy=True),
        "act_idx": arrays["reg_act_idx"].astype(np.int64, copy=True),
        "pair_idx": arrays["reg_pair_idx"].astype(np.int64, copy=True),
        "st_mu": arrays["reg_st_mu"].astype(np.float64, copy=True),
        "st_sd": arrays["reg_st_sd"].astype(np.float64, copy=True),
        "centroids": arrays["reg_centroids"].astype(np.float64, copy=True),
        "cond_mu": arrays["reg_cond_mu"].astype(np.float64, copy=True),
        "cond_sd": arrays["reg_cond_sd"].astype(np.float64, copy=True),
        "ridge_w": arrays["reg_ridge_w"].astype(np.float64, copy=True) if spec.get("has_ridge") else None,
        "w_poly": float(spec.get("w_poly", 1.0 if spec.get("has_ridge") else 0.0)),
        "w_mlp": float(spec.get("w_mlp", 1.0 if spec.get("has_mlp") else 0.0)),
        "softcap_cap": float(spec.get("softcap_cap", 0.0)),
        "softcap_span": float(spec.get("softcap_span", 25.0)),
    }
    if spec.get("has_mlp"):
        for key in ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2", "mlp_w3", "mlp_b3"):
            reg_adapter[key] = arrays["reg_" + key].astype(np.float64, copy=True)
    else:
        for key in ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2", "mlp_w3", "mlp_b3"):
            reg_adapter[key] = None
    if "arrival_calibration" in spec:
        reg_adapter["arrival_calibration"] = list(spec["arrival_calibration"])
    if "prior_curve" in spec:
        reg_adapter["prior_curve"] = spec["prior_curve"]
    if "supported_updates" in spec:
        reg_adapter["supported_updates"]=spec["supported_updates"]
    return reg_adapter
