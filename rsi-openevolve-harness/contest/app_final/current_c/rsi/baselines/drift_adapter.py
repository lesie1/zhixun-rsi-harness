"""Stateless physics-invariant drift adapter for CPU classification checkpoints.

Explicit, function-preserving weight migration from an official `contest.cpu-mlp.v1`
checkpoint: every official MLP weight, Adam state, and normalization vector stays
intact, while an auxiliary multi-view branch operates on stateless per-sample
drift-invariant features:
  - `bl2_sl2`: cross-sensor L2 normalization (cancels global gain & concentration)
               + per-sensor L2 normalization (cancels individual sensor aging).
  - `bl2_slog`: cross-sensor L2 normalization + signed-log cross-sensor z-scoring
                (linearizes Freundlich power-law MOX sensor drift over long horizons).
  - `type_median_response`: median of four same-type sensors, together with the
                difference from the mean across types on this single reading.

All statistics (`mu`, `sd`) and weights are fit strictly on public training data.
At inference, feature extraction is a pure deterministic function of each single row.
"""
import math
import numpy as np

FORMAT_ADAPTER = "contest.cpu-mlp-drift-adapter.v1"
TYPE_RESPONSE_VIEW = "type_median_response"
RESPONSE_LEVELS = 4
SUPPORTED_VIEWS = ("bl2_sl2", "bl2_slog", TYPE_RESPONSE_VIEW)
MAX_TOTAL_PARAMETERS = 99999
LOGIT_TEMP = 1.5


def extract_view(x, view_name):
    """Pure stateless per-sample physics-invariant transform. Input x: (N, D) float64."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("invalid feature matrix for drift view")
    n, d = x.shape
    if view_name not in SUPPORTED_VIEWS:
        raise ValueError(f"unsupported drift view: {view_name}")
    if view_name == TYPE_RESPONSE_VIEW:
        if d != 128:
            raise ValueError("sensor type response requires 16 sensors with 8 features each")
        # Each half of the array contains four types, with two adjacent replicas per type.
        readings = np.arcsinh(x).reshape(n, 2, 4, 2, 8)
        replicas = readings.transpose(0, 2, 1, 3, 4).reshape(n, 4, 4, 8)
        middle = np.median(replicas, axis=2)
        return np.concatenate((middle, middle - middle.mean(axis=1, keepdims=True)), axis=2).reshape(n, 64)
    if d != 128:
        nrm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
        q = np.sign(x) * np.log1p(np.abs(x))
        qn = (q - q.mean(axis=1, keepdims=True)) / (q.std(axis=1, keepdims=True) + 1e-8)
        return np.hstack([x / nrm, qn])
    s = x.reshape(n, 16, 8)
    f_bl2 = (s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-8)).reshape(n, 128)
    if view_name == "bl2_sl2":
        f_sl2 = (s / (np.linalg.norm(s, axis=2, keepdims=True) + 1e-8)).reshape(n, 128)
        return np.hstack([f_bl2, f_sl2])
    q = np.sign(s) * np.log1p(np.abs(s))
    f_slog = ((q - q.mean(axis=1, keepdims=True)) / (q.std(axis=1, keepdims=True) + 1e-8)).reshape(n, 128)
    return np.hstack([f_bl2, f_slog])


def view_dim(input_dim, view_name):
    if view_name not in SUPPORTED_VIEWS:
        raise ValueError(f"unsupported drift view: {view_name}")
    if view_name == TYPE_RESPONSE_VIEW:
        if input_dim != 128:
            raise ValueError("sensor type response requires 128 inputs")
        return 64
    return 256 if input_dim == 128 else 2 * input_dim


def zscore_logits(logits):
    mu = logits.mean(axis=1, keepdims=True)
    sd = logits.std(axis=1, keepdims=True) + 1e-8
    return (logits - mu) / sd


def adapter_param_count(adapter):
    total = 0
    for view in adapter.get("views", []):
        if view.get("ridge_W") is not None:
            total += int(view["ridge_W"].size + view["ridge_b"].size)
        rmlp = view.get("rmlp")
        if rmlp is not None:
            for key in ("w1", "b1", "w2", "b2"):
                total += int(rmlp[key].size)
    return total


def validate_adapter(adapter, meta):
    if not isinstance(adapter, dict):
        raise ValueError("invalid adapter container")
    if meta.get("task") != "classification":
        raise ValueError("drift adapter is only supported for classification")
    num_classes = len(meta["classes"])
    input_dim = len(meta["paths"])
    w_mlp = adapter.get("w_mlp")
    if isinstance(w_mlp, bool) or not isinstance(w_mlp, (int, float)) or not math.isfinite(w_mlp) or w_mlp < 0:
        raise ValueError("invalid adapter w_mlp")
    views = adapter.get("views")
    if not isinstance(views, list):
        raise ValueError("invalid adapter views")
    weight_sum = float(w_mlp)
    for view in views:
        if not isinstance(view, dict):
            raise ValueError("invalid adapter view entry")
        name = view.get("name")
        if name not in SUPPORTED_VIEWS:
            raise ValueError(f"unsupported adapter view: {name}")
        dim = view_dim(input_dim, name)
        for stat_name in ("mu", "sd"):
            arr = view.get(stat_name)
            if not isinstance(arr, np.ndarray) or arr.dtype != np.dtype("float64") or arr.shape != (dim,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"invalid adapter {stat_name}")
        if np.any(view["sd"] <= 0):
            raise ValueError("adapter sd must be strictly positive")
        w_ridge = float(view.get("w_ridge", 0.0))
        w_rmlp = float(view.get("w_rmlp", 0.0))
        if not math.isfinite(w_ridge) or w_ridge < 0 or not math.isfinite(w_rmlp) or w_rmlp < 0:
            raise ValueError("invalid adapter blend weights")
        weight_sum += w_ridge + w_rmlp
        if view.get("ridge_W") is not None:
            rw, rb = view["ridge_W"], view.get("ridge_b")
            outputs = num_classes * RESPONSE_LEVELS if name == TYPE_RESPONSE_VIEW else num_classes
            if (not isinstance(rw, np.ndarray) or rw.dtype != np.dtype("float64") or rw.shape != (dim, outputs)
                    or not np.all(np.isfinite(rw))):
                raise ValueError("invalid adapter ridge_W")
            if (not isinstance(rb, np.ndarray) or rb.dtype != np.dtype("float64") or rb.shape != (outputs,)
                    or not np.all(np.isfinite(rb))):
                raise ValueError("invalid adapter ridge_b")
        elif w_ridge > 0:
            raise ValueError("adapter w_ridge > 0 without ridge weights")
        rmlp = view.get("rmlp")
        if rmlp is not None:
            if not isinstance(rmlp, dict):
                raise ValueError("invalid adapter rmlp")
            w1 = rmlp.get("w1")
            if not isinstance(w1, np.ndarray) or w1.ndim != 2 or w1.shape[0] != dim or not 1 <= w1.shape[1] <= 128:
                raise ValueError("invalid adapter rmlp w1")
            h = w1.shape[1]
            shapes = {"w1": (dim, h), "b1": (h,), "w2": (h, num_classes), "b2": (num_classes,)}
            for prefix in ("", "m1_", "m2_"):
                for k, sh in shapes.items():
                    arr = rmlp.get(prefix + k)
                    if (not isinstance(arr, np.ndarray) or arr.dtype != np.dtype("float64")
                            or arr.shape != sh or not np.all(np.isfinite(arr))):
                        raise ValueError(f"invalid adapter rmlp tensor {prefix}{k}")
                    if prefix == "m2_" and np.any(arr < 0):
                        raise ValueError(f"invalid adapter rmlp Adam second moment {prefix}{k}")
            steps = rmlp.get("steps")
            if type(steps) is not int or steps < 0:
                raise ValueError("invalid adapter rmlp steps")
        elif w_rmlp > 0:
            raise ValueError("adapter w_rmlp > 0 without rmlp weights")
    if weight_sum <= 0:
        raise ValueError("adapter total blend weight must be positive")
    total_params = int(meta["parameter_count"]) + adapter_param_count(adapter)
    if total_params > MAX_TOTAL_PARAMETERS:
        raise ValueError(f"total parameters {total_params} exceed limit {MAX_TOTAL_PARAMETERS}")
    return total_params


def adapter_to_arrays_and_spec(adapter):
    """Flatten adapter into deterministic .npy array map + pure-JSON spec (no pickle)."""
    arrays = {}
    views_spec = []
    for idx, view in enumerate(adapter["views"]):
        prefix = f"adapter_v{idx}_"
        arrays[prefix + "mu"] = np.asarray(view["mu"], dtype=np.float64)
        arrays[prefix + "sd"] = np.asarray(view["sd"], dtype=np.float64)
        has_ridge = view.get("ridge_W") is not None
        if has_ridge:
            arrays[prefix + "ridge_W"] = np.asarray(view["ridge_W"], dtype=np.float64)
            arrays[prefix + "ridge_b"] = np.asarray(view["ridge_b"], dtype=np.float64)
        rmlp = view.get("rmlp")
        has_rmlp = rmlp is not None
        rmlp_steps = 0
        rmlp_hidden = 0
        if has_rmlp:
            rmlp_steps = int(rmlp["steps"])
            rmlp_hidden = int(rmlp["w1"].shape[1])
            for pfx in ("", "m1_", "m2_"):
                for k in ("w1", "b1", "w2", "b2"):
                    arrays[prefix + "rmlp_" + pfx + k] = np.asarray(rmlp[pfx + k], dtype=np.float64)
        views_spec.append({
            "name": view["name"],
            "w_ridge": float(view.get("w_ridge", 0.0)),
            "w_rmlp": float(view.get("w_rmlp", 0.0)),
            "has_ridge": has_ridge,
            "has_rmlp": has_rmlp,
            "rmlp_hidden": rmlp_hidden,
            "rmlp_steps": rmlp_steps,
        })
    spec = {
        "migration": adapter.get("migration", "function_preserving_dual_view_drift_adapter.v1"),
        "parent_checkpoint_sha256": adapter.get("parent_checkpoint_sha256", ""),
        "w_mlp": float(adapter["w_mlp"]),
        "logit_temp": float(adapter.get("logit_temp", LOGIT_TEMP)),
        "views": views_spec,
    }
    return arrays, spec


def expected_adapter_array_names(spec):
    names = set()
    for idx, v in enumerate(spec.get("views", [])):
        prefix = f"adapter_v{idx}_"
        names.add(prefix + "mu")
        names.add(prefix + "sd")
        if v.get("has_ridge"):
            names.add(prefix + "ridge_W")
            names.add(prefix + "ridge_b")
        if v.get("has_rmlp"):
            for pfx in ("", "m1_", "m2_"):
                for k in ("w1", "b1", "w2", "b2"):
                    names.add(prefix + "rmlp_" + pfx + k)
    return names


def adapter_from_arrays_and_spec(arrays, spec):
    views = []
    for idx, v in enumerate(spec["views"]):
        prefix = f"adapter_v{idx}_"
        entry = {
            "name": v["name"],
            "mu": arrays[prefix + "mu"].copy(),
            "sd": arrays[prefix + "sd"].copy(),
            "w_ridge": float(v.get("w_ridge", 0.0)),
            "w_rmlp": float(v.get("w_rmlp", 0.0)),
            "ridge_W": arrays[prefix + "ridge_W"].copy() if v.get("has_ridge") else None,
            "ridge_b": arrays[prefix + "ridge_b"].copy() if v.get("has_ridge") else None,
            "rmlp": None,
        }
        if v.get("has_rmlp"):
            rmlp = {"steps": int(v["rmlp_steps"])}
            for pfx in ("", "m1_", "m2_"):
                for k in ("w1", "b1", "w2", "b2"):
                    rmlp[pfx + k] = arrays[prefix + "rmlp_" + pfx + k].copy()
            entry["rmlp"] = rmlp
        views.append(entry)
    return {
        "migration": spec.get("migration", "function_preserving_dual_view_drift_adapter.v1"),
        "parent_checkpoint_sha256": spec.get("parent_checkpoint_sha256", ""),
        "w_mlp": float(spec["w_mlp"]),
        "logit_temp": float(spec.get("logit_temp", LOGIT_TEMP)),
        "views": views,
    }


def adapter_predict_proba(adapter, x_raw, base_logits, *, standardized_views=None):
    """Combine base logits with views, optionally prepared for these rows and scalers."""
    w_mlp = float(adapter["w_mlp"])
    has_active_view = any(
        float(v.get("w_ridge", 0.0)) > 0.0 or float(v.get("w_rmlp", 0.0)) > 0.0
        for v in adapter["views"]
    )
    if not has_active_view:
        # Exact zero-adapter function-preserving mode: identical to base official MLP!
        logits = base_logits.copy()
    else:
        out = w_mlp * zscore_logits(base_logits) if w_mlp > 0.0 else np.zeros_like(base_logits)
        for v in adapter["views"]:
            wr = float(v.get("w_ridge", 0.0))
            wm = float(v.get("w_rmlp", 0.0))
            if wr <= 0.0 and wm <= 0.0:
                continue
            if standardized_views is None:
                f = extract_view(x_raw, v["name"])
                z = np.clip((f - v["mu"]) / v["sd"], -10.0, 10.0)
            else:
                z = standardized_views[v["name"]]
            if wr > 0.0 and v.get("ridge_W") is not None:
                scores = z @ v["ridge_W"] + v["ridge_b"]
                if v["name"] == TYPE_RESPONSE_VIEW:
                    scores = scores.reshape(len(z), base_logits.shape[1], RESPONSE_LEVELS).max(axis=2)
                out = out + wr * zscore_logits(scores)
            if wm > 0.0 and v.get("rmlp") is not None:
                ms = v["rmlp"]
                hr = np.tanh(z @ ms["w1"] + ms["b1"])
                out = out + wm * zscore_logits(hr @ ms["w2"] + ms["b2"])
        logits = out * float(adapter.get("logit_temp", LOGIT_TEMP))
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)
