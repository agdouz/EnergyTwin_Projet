"""EnergyTwin v2: leakage-free temporal preprocessing, 55/15/15/15 splits,
unified A/B/C window generator, exact MAE consistency & export helpers.
"""
import os
import json
import time
import random
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
DATA_A_PATH = os.path.join(DATA_DIR, "energydata_complete.csv")
DATA_B_PATH = os.path.join(DATA_DIR, "household_power_consumption.txt")
DATA_B_CACHE = os.path.join(DATA_DIR, "household_hourly_v2.pkl")
RES_V2 = os.path.join(ROOT, "results_v2")
FIG_V2 = os.path.join(ROOT, "figures_v2")

os.makedirs(RES_V2, exist_ok=True)
os.makedirs(FIG_V2, exist_ok=True)

SEEDS_DEV = [42]
SEEDS_FINAL = [42, 7, 123]
SPLITS_DEFAULT = (0.55, 0.70, 0.85, 1.00)
NJOBS = int(os.environ.get("OMP_NUM_THREADS", "-1"))

WEATHER_A = [
    "T_out",
    "Press_mm_hg",
    "RH_out",
    "Windspeed",
    "Visibility",
    "Tdewpoint",
]

SPEC = {
    "A": dict(
        name="Appliances (10 min)",
        target="Appliances",
        unit="Wh",
        step_min=10,
        steps_per_hour=6,
        max_W=288,      # 48 h
        default_W=144,  # 24 h
        block_len=144,  # 1 day
    ),
    "B": dict(
        name="Household (1 h)",
        target="Global_active_power",
        unit="kW",
        step_min=60,
        steps_per_hour=1,
        max_W=48,       # 48 h
        default_W=24,   # 24 h
        block_len=24,   # 1 day
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras
        keras.utils.set_random_seed(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Leakage-free temporal data loaders
# ---------------------------------------------------------------------------
def load_A(weather_lag: int = 6):
    """Load Appliances (10 min) with 1 h lag on interpolated airport weather."""
    df = pd.read_csv(DATA_A_PATH, parse_dates=["date"]).set_index("date").sort_index()
    d = df.drop(columns=["rv1", "rv2"]).copy()
    if weather_lag:
        d[WEATHER_A] = d[WEATHER_A].shift(weather_lag)
        d = d.iloc[weather_lag:].copy()
    mod = d.index.hour * 60 + d.index.minute
    d["hour_sin"] = np.sin(2.0 * np.pi * mod / 1440.0)
    d["hour_cos"] = np.cos(2.0 * np.pi * mod / 1440.0)
    d["dow_sin"] = np.sin(2.0 * np.pi * d.index.dayofweek / 7.0)
    d["dow_cos"] = np.cos(2.0 * np.pi * d.index.dayofweek / 7.0)
    ok = np.ones(len(d), dtype=bool)
    return d, ok


def impute_past_only(df: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    """Strictly past-only imputation:
    - missing runs <= 3 steps: forward fill from last observed step;
    - longer missing runs: iteratively copy same hour 1 week prior (shift 168).
    """
    obs = observed.astype(bool)
    run_pos = (~obs).groupby(obs.ne(obs.shift()).cumsum()).cumsum()
    out = df.copy()
    short = (~obs) & (run_pos <= 3)
    out[short] = df.ffill()[short]
    while out.isna().any().any():
        n_before = int(out.isna().sum().sum())
        out = out.fillna(out.shift(168))
        n_after = int(out.isna().sum().sum())
        if n_after == n_before:
            break
    return out


def build_raw_hourly_B(force_rebuild: bool = False) -> pd.DataFrame:
    """Resample minute Household readings to completed-hour bins (label='right', closed='right').
    Hours with fewer than 30 valid minute readings are set to NaN.
    """
    if (not force_rebuild) and os.path.exists(DATA_B_CACHE):
        return pd.read_pickle(DATA_B_CACHE)

    raw = pd.read_csv(DATA_B_PATH, sep=";", na_values="?", low_memory=False)
    raw.index = pd.to_datetime(
        raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    raw = raw.drop(columns=["Date", "Time"]).astype("float32").sort_index()
    counts = raw["Global_active_power"].resample("1h", label="right", closed="right").count()
    hpc = raw.resample("1h", label="right", closed="right").mean()
    hpc[counts < 30] = np.nan
    hpc.to_pickle(DATA_B_CACHE)
    return hpc


def load_B(force_rebuild: bool = False):
    """Load Household (1 h) with past-only imputation and cyclic calendar features."""
    hpc = build_raw_hourly_B(force_rebuild=force_rebuild)
    observed = hpc["Global_active_power"].notna()
    f = impute_past_only(hpc, observed)

    # Drop any leading rows that still contain NaNs before the first usable history
    valid_rows = ~f.isna().any(axis=1)
    if not valid_rows.all():
        first_valid = int(np.argmax(valid_rows.to_numpy()))
        f = f.iloc[first_valid:].copy()
        observed = observed.iloc[first_valid:].copy()

    d = f.drop(columns=["Global_intensity"]).copy()
    for nm, val, per in [
        ("hour", d.index.hour, 24.0),
        ("dow", d.index.dayofweek, 7.0),
        ("doy", d.index.dayofyear, 365.25),
    ]:
        d[f"{nm}_sin"] = np.sin(2.0 * np.pi * val / per)
        d[f"{nm}_cos"] = np.cos(2.0 * np.pi * val / per)
    return d, observed.to_numpy(dtype=bool)


# ---------------------------------------------------------------------------
# Dataset builder (55/15/15/15 split, train-only scaler & q95)
# ---------------------------------------------------------------------------
def make_custom_dataset(
    key: str,
    name: str,
    frame: pd.DataFrame,
    target_col: str,
    unit: str,
    step_min: int,
    max_W: int,
    block_len: int,
    target_ok=None,
    bounds=SPLITS_DEFAULT,
    scale_mode: str = "log1p",
    verbose: bool = False,
) -> dict:
    """Create dataset dictionary with strict train-only normalization and train-only q95."""
    assert scale_mode in ("raw", "std", "log1p"), f"Unsupported scale_mode: {scale_mode}"
    assert len(bounds) == 4 and bounds == tuple(sorted(bounds)) and bounds[-1] <= 1.0

    data = frame.copy()
    n = len(data)
    ok = np.ones(n, dtype=bool) if target_ok is None else np.asarray(target_ok, dtype=bool)
    y_raw = data[target_col].to_numpy(dtype=np.float64)

    i_tr = int(bounds[0] * n)
    i_va = int(bounds[1] * n)
    i_ca = int(bounds[2] * n)
    i_te = int(bounds[3] * n)

    tr_mask = ok[:i_tr]
    assert tr_mask.any(), "Training split has no observed target values."

    if scale_mode == "raw":
        y_feat = y_raw.copy()
        y_mean = 0.0
        y_std = 1.0
        y_model = y_feat.astype(np.float32)
    elif scale_mode == "std":
        y_feat = y_raw.copy()
        tr_vals = y_feat[:i_tr][tr_mask]
        y_mean = float(tr_vals.mean())
        y_std = float(tr_vals.std()) or 1.0
        y_model = ((y_feat - y_mean) / y_std).astype(np.float32)
    else:  # log1p
        y_feat = np.log1p(np.clip(y_raw, 0.0, None))
        tr_vals = y_feat[:i_tr][tr_mask]
        y_mean = float(tr_vals.mean())
        y_std = float(tr_vals.std()) or 1.0
        y_model = ((y_feat - y_mean) / y_std).astype(np.float32)

    data["y_feat"] = y_feat
    features = [c for c in data.columns if c != target_col]
    idx_y = features.index("y_feat")

    scaler = StandardScaler().fit(data[features].iloc[:i_tr].iloc[tr_mask])
    X = scaler.transform(data[features]).astype(np.float32)
    # Guarantee exact consistency between target history channel and y_model
    X[:, idx_y] = y_model

    tr_obs_raw = y_raw[:i_tr][tr_mask]
    q95 = float(np.percentile(tr_obs_raw, 95))
    q25 = float(np.percentile(tr_obs_raw, 25))

    splits = {
        "train": (0, i_tr),
        "val": (i_tr, i_va),
        "cal": (i_va, i_ca),
        "test": (i_ca, i_te),
    }

    ds = dict(
        key=key,
        name=name,
        target=target_col,
        unit=unit,
        step_min=step_min,
        steps_per_hour=max(1, 60 // step_min),
        max_W=max_W,
        block_len=block_len,
        scale_mode=scale_mode,
        index=data.index,
        features=features,
        idx_y=idx_y,
        n=n,
        X=X,
        y_model=y_model,
        y_mean=y_mean,
        y_std=y_std,
        y_raw=y_raw,
        ok=ok,
        q95=q95,
        q25=q25,
        splits=splits,
        bounds=bounds,
        cache={},
    )
    if verbose:
        print(f"[{key}] scale={scale_mode} q95(train)={q95:.4f} {unit} | n={n}")
        for s, (a, b) in splits.items():
            obs_n = int(ok[a:b].sum())
            p_n = int((y_raw[a:b][ok[a:b]] > q95).sum())
            print(
                f"  {s:5s}: {data.index[a]} -> {data.index[b-1]} "
                f"(rows={b-a}, obs={obs_n}, peaks={p_n})"
            )
    return ds


def make_dataset_v2(
    key: str,
    frame=None,
    target_ok=None,
    bounds=SPLITS_DEFAULT,
    scale_mode: str = "log1p",
    verbose: bool = False,
) -> dict:
    sp = SPEC[key]
    if frame is None:
        frame, target_ok = load_A() if key == "A" else load_B()
    return make_custom_dataset(
        key=key,
        name=sp["name"],
        frame=frame,
        target_col=sp["target"],
        unit=sp["unit"],
        step_min=sp["step_min"],
        max_W=sp["max_W"],
        block_len=sp["block_len"],
        target_ok=target_ok,
        bounds=bounds,
        scale_mode=scale_mode,
        verbose=verbose,
    )


def to_unit(ds: dict, z) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64).ravel()
    mode = ds["scale_mode"]
    if mode == "raw":
        return np.clip(z_arr, 0.0, None)
    if mode == "std":
        return np.clip(z_arr * ds["y_std"] + ds["y_mean"], 0.0, None)
    # log1p
    val = z_arr * ds["y_std"] + ds["y_mean"]
    return np.clip(np.expm1(np.clip(val, -20.0, 20.0)), 0.0, None)


def from_unit(ds: dict, y) -> np.ndarray:
    y_arr = np.clip(np.asarray(y, dtype=np.float64), 0.0, None)
    mode = ds["scale_mode"]
    if mode == "raw":
        return y_arr
    if mode == "std":
        return (y_arr - ds["y_mean"]) / ds["y_std"]
    return (np.log1p(y_arr) - ds["y_mean"]) / ds["y_std"]


# ---------------------------------------------------------------------------
# Unified A / B / C window generator
# ---------------------------------------------------------------------------
def _compute_window_stats(y_win: np.ndarray) -> np.ndarray:
    """Compute 8 causal summary statistics from past target window y_win (N, W)."""
    w_mean = y_win.mean(axis=1)
    w_std = y_win.std(axis=1)
    w_min = y_win.min(axis=1)
    w_max = y_win.max(axis=1)
    w_span = y_win[:, -1] - y_win[:, 0]
    w_diff = (
        np.abs(np.diff(y_win, axis=1)).mean(axis=1)
        if y_win.shape[1] >= 2
        else np.zeros(len(y_win), dtype=np.float32)
    )
    w_last_d = (
        y_win[:, -1] - y_win[:, -2]
        if y_win.shape[1] >= 2
        else np.zeros(len(y_win), dtype=np.float32)
    )
    w_q90 = np.quantile(y_win, 0.90, axis=1)
    return np.stack(
        [w_mean, w_std, w_min, w_max, w_span, w_diff, w_last_d, w_q90], axis=1
    ).astype(np.float32)


STAT_NAMES = [
    "y_mean",
    "y_std",
    "y_min",
    "y_max",
    "y_last_minus_first",
    "y_mean_abs_diff",
    "y_last_delta",
    "y_q90",
]


def get_views(
    ds: dict,
    W: int,
    H: int = 1,
    feature_set: str = "B",
    max_W: int = None,
) -> dict:
    """Build identical information views for ML/MLP (X_tab) and RNNs (X_seq, X_stats).
    X_t = (x_{t-W+1}, ..., x_t), Y_t = y_{t+H} at row j = t + H.
    Target alignment requires j >= max_W - 1 + H so every W <= max_W evaluates the exact same targets.
    """
    assert feature_set in ("A", "B", "C"), f"Unknown feature_set: {feature_set}"
    if max_W is None:
        max_W = ds["max_W"]
    assert 1 <= W <= max_W, f"W={W} must be in [1, max_W={max_W}]"
    assert H >= 1

    cache_key = (W, H, feature_set, max_W)
    if cache_key in ds["cache"]:
        return ds["cache"][cache_key]

    win_all = np.lib.stride_tricks.sliding_window_view(ds["X"], W, axis=0).transpose(
        0, 2, 1
    )  # shape (n - W + 1, W, F)
    k = np.arange(ds["n"] - W - H + 1)
    j = k + W - 1 + H
    min_j = max_W - 1 + H
    idx_y = ds["idx_y"]

    out = {}
    for split_name, (a, b) in ds["splits"].items():
        m = (j >= a) & (j < b) & (j >= min_j) & ds["ok"][j]
        km = k[m]
        jm = j[m]
        tm = jm - H

        X_win = np.ascontiguousarray(win_all[km], dtype=np.float32)
        N = len(jm)
        if feature_set == "A":
            X_seq = np.ascontiguousarray(X_win[:, :, [idx_y]], dtype=np.float32)
            X_stats = None
            X_tab = X_seq.reshape(N, W)
        elif feature_set == "B":
            X_seq = X_win
            X_stats = None
            X_tab = X_win.reshape(N, W * X_win.shape[2])
        else:  # "C"
            X_seq = X_win
            X_stats = _compute_window_stats(X_win[:, :, idx_y])
            X_tab = np.hstack([X_win.reshape(N, W * X_win.shape[2]), X_stats]).astype(
                np.float32
            )

        out[split_name] = {
            "X_seq": X_seq,
            "X_stats": X_stats,
            "X_tab": X_tab,
            "y_model": ds["y_model"][jm].astype(np.float32),
            "y_raw": ds["y_raw"][jm].astype(np.float64),
            "prev_raw": ds["y_raw"][jm - 1].astype(np.float64),
            "origin_raw": ds["y_raw"][tm].astype(np.float64),
            "rows": jm,
            "origin_rows": tm,
            "timestamps": ds["index"][jm],
        }

    ds["cache"][cache_key] = out
    return out


# ---------------------------------------------------------------------------
# Metrics, exact MAE consistency assertion, statistics, and unified export
# ---------------------------------------------------------------------------
def evaluate_predictions(y_true, y_pred, q95: float, prev_y=None) -> dict:
    """Evaluate regression and peak errors with strict weighted-MAE identity check."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    assert len(yt) == len(yp) and len(yt) > 0

    peak = yt > q95
    non_peak = ~peak
    N = int(len(yt))
    N_p = int(peak.sum())
    N_n = int(non_peak.sum())

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))
    mae_n = float(np.abs(yp[non_peak] - yt[non_peak]).mean()) if N_n > 0 else np.nan
    mae_p = float(np.abs(yp[peak] - yt[peak]).mean()) if N_p > 0 else np.nan
    bias_p = float((yp[peak] - yt[peak]).mean()) if N_p > 0 else np.nan

    if N_p > 0 and N_n > 0:
        reconstructed = (N_n * mae_n + N_p * mae_p) / N
        assert np.isclose(
            mae, reconstructed, rtol=1e-9, atol=1e-10
        ), f"MAE identity violated: {mae} vs {reconstructed}"

    out = {
        "N": N,
        "N_non_peak": N_n,
        "N_peak": N_p,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAE_non_peak": mae_n,
        "MAE_peak": mae_p,
        "bias_peak": bias_p,
    }

    if prev_y is not None:
        pv = np.asarray(prev_y, dtype=np.float64).ravel()
        onset = peak & (pv <= q95)
        n_on = int(onset.sum())
        out["N_onset"] = n_on
        out["MAE_onset"] = (
            float(np.abs(yp[onset] - yt[onset]).mean()) if n_on > 0 else np.nan
        )
        out["onset_recall_raw"] = (
            float((yp[onset] > q95).mean()) if n_on > 0 else np.nan
        )
    return out


def evaluate_risk(y_true, p_risk, q95: float) -> dict:
    """Evaluate peak-exceedance probability quality: PR-AUC, ROC-AUC, Brier, ECE."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pr = np.clip(np.asarray(p_risk, dtype=np.float64).ravel(), 0.0, 1.0)
    yb = (yt > q95).astype(int)
    out = {
        "N": int(len(yb)),
        "N_peak": int(yb.sum()),
        "pos_rate": float(yb.mean()),
        "Brier": float(brier_score_loss(yb, pr)),
    }
    if yb.any() and not yb.all():
        out["PR_AUC"] = float(average_precision_score(yb, pr))
        out["ROC_AUC"] = float(roc_auc_score(yb, pr))
    else:
        out["PR_AUC"] = np.nan
        out["ROC_AUC"] = np.nan

    # 10-bin Expected Calibration Error
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (pr >= lo) & (pr <= hi if hi == 1.0 else pr < hi)
        if mask.any():
            ece += (mask.sum() / len(yb)) * abs(yb[mask].mean() - pr[mask].mean())
    out["ECE_10bin"] = float(ece)
    return out


def dm_test(loss_a, loss_b, h: int = 1):
    """Diebold-Mariano test on loss_a - loss_b with Newey-West variance and Harvey correction."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    T = len(d)
    dm = d.mean()
    L = max(h - 1, int(np.ceil(T ** (1.0 / 3.0))))
    dc = d - dm
    gamma = [np.dot(dc[k:], dc[: T - k]) / T for k in range(L + 1)]
    var = gamma[0] + 2.0 * sum(
        (1.0 - k / (L + 1.0)) * gamma[k] for k in range(1, L + 1)
    )
    if var <= 0:
        return 0.0, 1.0
    stat = dm / np.sqrt(var / T)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2.0 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)


def block_bootstrap_ci(x, block: int, n_boot: int = 1000, seed: int = 0, func=np.mean):
    """95% moving-block bootstrap CI preserving temporal autocorrelation."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(x, dtype=np.float64)
    T = len(arr)
    b = min(block, T)
    nb = int(np.ceil(T / b))
    starts = rng.integers(0, T - b + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(n_boot, -1)[:, :T]
    vals = np.array([func(arr[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def export_predictions_csv(
    path: str,
    timestamps,
    splits,
    y_true,
    y_pred,
    q95: float,
    prev_y,
    p_risk=None,
    lo=None,
    hi=None,
) -> pd.DataFrame:
    """Export unified timestamped prediction file matching Zahira's handoff schema."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    pv = np.asarray(prev_y, dtype=np.float64).ravel()
    is_peak = (yt > q95).astype(int)
    is_onset = ((yt > q95) & (pv <= q95)).astype(int)

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps).astype(str),
            "split": list(splits),
            "y_true": yt,
            "y_pred": yp,
            "p_risk": np.nan if p_risk is None else np.asarray(p_risk, dtype=np.float64).ravel(),
            "lo": np.nan if lo is None else np.asarray(lo, dtype=np.float64).ravel(),
            "hi": np.nan if hi is None else np.asarray(hi, dtype=np.float64).ravel(),
            "is_peak": is_peak,
            "is_onset": is_onset,
        }
    )
    df.to_csv(path, index=False)
    return df

