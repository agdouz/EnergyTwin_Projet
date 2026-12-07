"""EnergyTwin v2 - Exp 3 (§3 Main Contribution: PA-ACP):
Risk-Conditioned Asymmetric Conformal Prediction vs conformal baselines & ablations.

Protocol:
- 55/15/15/15 chronological split (train / val / cal / test), train-only scaler & q95.
- Reference point forecaster: best XGBoost config from exp1 (seed 42).
- Independent P95 risk classifier: XGBoost P(y_{t+1} > q95 | X_t), selected & calibrated on val.
- Leakage-free tuning: split val 50/50 into (val_cal, val_eval) to tune all PA-ACP / ACI /
  Local-yhat hyperparameters, then freeze and calibrate on untouched cal -> evaluate once on test.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core_v2 as et

BENCH_CSV = os.path.join(et.RES_V2, "exp1_fair_benchmark.csv")
RISK_CSV = os.path.join(et.RES_V2, "exp3_risk_metrics.csv")
TUNING_CSV = os.path.join(et.RES_V2, "exp3_pa_acp_val_tuning.csv")
RES_CSV = os.path.join(et.RES_V2, "exp3_pa_acp_results.csv")
FROZEN_JSON = os.path.join(et.RES_V2, "exp3_frozen_config.json")

ALPHA = 0.10
MIN_ESS = 30.0


def load_best_xgb(key: str) -> dict:
    df = pd.read_csv(BENCH_CSV)
    sub = df[(df["dataset"] == key) & (df["model"] == "XGBoost")]
    best = sub.loc[sub["val_MAE"].idxmin()]
    return {
        "window_h": int(best["window_h"]),
        "W": int(best["W"]),
        "feature_set": str(best["feature_set"]),
        "cfg": json.loads(best["best_cfg"]),
    }


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample unweighted (1 - alpha) conformal quantile."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level))


def weighted_conformal_q(scores: np.ndarray, weights: np.ndarray, alpha: float, fallback_q: float, min_ess: float = MIN_ESS):
    """Weighted empirical quantile with ESS guard and finite-sample (ESS+1)/ESS adjustment."""
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return float(fallback_q), 0.0, True
    ess = float((w_sum ** 2) / np.sum(w ** 2))
    if ess < min_ess:
        return float(fallback_q), ess, True
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    w_ord = w[order] / w_sum
    cdf = np.cumsum(w_ord)
    target = min(1.0, (1.0 - alpha) * (ess + 1.0) / ess)
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(idx, len(s_ord) - 1)
    return float(s_ord[idx]), ess, False


def train_forecaster_and_risk(key: str, ds: dict):
    """Train reference XGBoost forecaster + independent P95 risk classifier."""
    xinfo = load_best_xgb(key)
    views_reg = et.get_views(ds, W=xinfo["W"], H=1, feature_set=xinfo["feature_set"])
    X_tr, y_tr = views_reg["train"]["X_tab"], views_reg["train"]["y_model"]
    X_va, y_va = views_reg["val"]["X_tab"], views_reg["val"]["y_model"]

    reg = xgb.XGBRegressor(
        n_estimators=800,
        max_depth=xinfo["cfg"]["max_depth"],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.3,
        min_child_weight=5,
        tree_method="hist",
        early_stopping_rounds=40,
        n_jobs=et.NJOBS,
        random_state=42,
    )
    reg.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    yhat = {s: et.to_unit(ds, reg.predict(views_reg[s]["X_tab"])) for s in ("train", "val", "cal", "test")}

    # Risk classifier selection on val PR-AUC across Feature Sets (A vs C) and weighting
    y_tr_bin = (views_reg["train"]["y_raw"] > ds["q95"]).astype(int)
    y_va_bin = (views_reg["val"]["y_raw"] > ds["q95"]).astype(int)
    pos_rate = float(y_tr_bin.mean())
    spw = (1.0 - pos_rate) / max(pos_rate, 1e-6)

    best_clf, best_views_r, best_prauc, best_desc = None, None, -1.0, ""
    for fs_r in ("A", "C"):
        vr = et.get_views(ds, W=xinfo["W"], H=1, feature_set=fs_r)
        for wname, wval in [("unweighted", 1.0), ("weighted", spw)]:
            clf = xgb.XGBClassifier(
                n_estimators=800,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.3,
                min_child_weight=5,
                scale_pos_weight=wval,
                tree_method="hist",
                early_stopping_rounds=40,
                eval_metric="logloss",
                n_jobs=et.NJOBS,
                random_state=42,
            )
            clf.fit(vr["train"]["X_tab"], y_tr_bin, eval_set=[(vr["val"]["X_tab"], y_va_bin)], verbose=False)
            p_va = clf.predict_proba(vr["val"]["X_tab"])[:, 1]
            rm = et.evaluate_risk(vr["val"]["y_raw"], p_va, ds["q95"])
            if rm["PR_AUC"] > best_prauc:
                best_prauc = rm["PR_AUC"]
                best_clf = clf
                best_views_r = vr
                best_desc = f"Set {fs_r}, {wname}"

    p_raw = {s: best_clf.predict_proba(best_views_r[s]["X_tab"])[:, 1] for s in ("val", "cal", "test")}

    # Choose probability calibration method strictly inside val (fit on val_cal, evaluate on val_eval)
    n_va = len(p_raw["val"])
    mid = n_va // 2
    p_vc, y_vc = p_raw["val"][:mid], y_va_bin[:mid]
    p_ve, y_ve_raw, y_ve = p_raw["val"][mid:], best_views_r["val"]["y_raw"][mid:], y_va_bin[mid:]

    def apply_platt(p_fit, y_fit, p_apply):
        eps = 1e-6
        lf = np.log(np.clip(p_fit, eps, 1 - eps) / (1 - np.clip(p_fit, eps, 1 - eps)))[:, None]
        la = np.log(np.clip(p_apply, eps, 1 - eps) / (1 - np.clip(p_apply, eps, 1 - eps)))[:, None]
        lr = LogisticRegression(C=1.0).fit(lf, y_fit)
        return np.clip(lr.predict_proba(la)[:, 1], 0.0, 1.0)

    def apply_iso(p_fit, y_fit, p_apply):
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_fit, y_fit)
        return np.clip(iso.predict(p_apply), 0.0, 1.0)

    cal_candidates = {
        "raw": p_ve,
        "platt": apply_platt(p_vc, y_vc, p_ve),
        "isotonic": apply_iso(p_vc, y_vc, p_ve),
    }
    best_cal_method = min(
        cal_candidates.keys(),
        key=lambda k: et.evaluate_risk(y_ve_raw, cal_candidates[k], ds["q95"])["Brier"],
    )

    # Leakage-free risk probabilities:
    # - For tuning inside val: val_cal uses raw, val_eval uses calibrator fit on val_cal
    # - For final cal & test: calibrator fit on full val
    if best_cal_method == "raw":
        p_val_split = p_raw["val"]
        p_cal, p_test = p_raw["cal"], p_raw["test"]
    elif best_cal_method == "platt":
        p_val_split = np.concatenate([p_vc, cal_candidates["platt"]])
        p_cal = apply_platt(p_raw["val"], y_va_bin, p_raw["cal"])
        p_test = apply_platt(p_raw["val"], y_va_bin, p_raw["test"])
    else:
        p_val_split = np.concatenate([p_vc, cal_candidates["isotonic"]])
        p_cal = apply_iso(p_raw["val"], y_va_bin, p_raw["cal"])
        p_test = apply_iso(p_raw["val"], y_va_bin, p_raw["test"])

    p_risk = {"val": p_val_split, "cal": p_cal, "test": p_test}

    risk_rows = []
    for s in ("val", "cal", "test"):
        rm_r = et.evaluate_risk(views_reg[s]["y_raw"], p_raw[s], ds["q95"])
        rm_c = et.evaluate_risk(views_reg[s]["y_raw"], p_risk[s], ds["q95"])
        risk_rows.append({"dataset": key, "split": s, "clf": best_desc, "cal_mode": "raw", **rm_r})
        risk_rows.append({"dataset": key, "split": s, "clf": best_desc, "cal_mode": f"selected({best_cal_method})", **rm_c})

    print(f"  [{key}] Best Risk Clf: {best_desc} | Calibrator: {best_cal_method}")
    print(
        f"  [{key}] Risk cal  PR_AUC={risk_rows[3]['PR_AUC']:.4f} Brier={risk_rows[3]['Brier']:.4f} ECE={risk_rows[3]['ECE_10bin']:.4f}"
    )
    print(
        f"  [{key}] Risk test PR_AUC={risk_rows[5]['PR_AUC']:.4f} Brier={risk_rows[5]['Brier']:.4f} ECE={risk_rows[5]['ECE_10bin']:.4f}"
    )
    return views_reg, yhat, p_risk, risk_rows, best_desc, best_cal_method, xinfo


def plot_reliability(key: str, views_reg: dict, p_risk: dict, q95: float):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    for s, col in [("cal", "#2563eb"), ("test", "#dc2626")]:
        yb = (views_reg[s]["y_raw"] > q95).astype(float)
        pr = p_risk[s]
        bins = np.linspace(0.0, 1.0, 11)
        xs, ys = [], []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (pr >= b0) & (pr <= b1 if b1 == 1.0 else pr < b1)
            if m.sum() >= 5:
                xs.append(pr[m].mean())
                ys.append(yb[m].mean())
        ax.plot(xs, ys, "o-", color=col, lw=1.8, markersize=5, label=f"{s} split")
    ax.set_xlabel("Predicted peak probability $p_t$")
    ax.set_ylabel("Empirical exceedance frequency")
    ax.set_title(f"[{key}] Reliability Diagram (P95 Risk Classifier)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(et.FIG_V2, f"fig_reliability_{key}.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Conformal & PA-ACP interval predictors
# ---------------------------------------------------------------------------
def interval_split_conformal(y_cal, yh_cal, yh_te, alpha=ALPHA):
    q = conformal_q(np.abs(y_cal - yh_cal), alpha)
    return np.clip(yh_te - q, 0.0, None), yh_te + q, len(y_cal), 0.0


def interval_hour_mondrian(y_cal, yh_cal, hr_cal, yh_te, hr_te, alpha=ALPHA, min_n=20):
    res = np.abs(y_cal - yh_cal)
    q_glob = conformal_q(res, alpha)
    qh = {}
    fb = 0
    for h in range(24):
        m = hr_cal == h
        if m.sum() >= min_n:
            qh[h] = conformal_q(res[m], alpha)
        else:
            qh[h] = q_glob
            fb += 1
    qt = np.array([qh[int(h)] for h in hr_te])
    fb_rate = float(np.mean([hr_cal[hr_cal == int(h)].shape[0] < min_n for h in hr_te]))
    return np.clip(yh_te - qt, 0.0, None), yh_te + qt, len(y_cal) / 24.0, fb_rate


def interval_aci(y_cal, yh_cal, y_te, yh_te, gamma: float, alpha=ALPHA):
    cal_scores = np.sort(np.abs(y_cal - yh_cal))
    n = len(cal_scores)
    max_s = float(cal_scores[-1])

    def q_fn(a):
        if a <= 0.0:
            return max_s
        if a >= 1.0:
            return 0.0
        idx = min(n - 1, max(0, int(np.ceil((n + 1) * (1.0 - a))) - 1))
        return float(cal_scores[idx])

    a_t = alpha
    lo = np.empty(len(yh_te), dtype=np.float64)
    hi = np.empty(len(yh_te), dtype=np.float64)
    for t in range(len(yh_te)):
        q = q_fn(a_t)
        lo[t] = max(0.0, yh_te[t] - q)
        hi[t] = yh_te[t] + q
        err = float(abs(y_te[t] - yh_te[t]) > q)
        a_t = float(np.clip(a_t + gamma * (alpha - err), 0.001, 0.50))
    return lo, hi, float(n), 0.0


def interval_local_yhat(y_cal, yh_cal, yh_te, sigma_y: float, alpha=ALPHA):
    mu = float(yh_cal.mean())
    sd = float(yh_cal.std()) or 1.0
    zc = (yh_cal - mu) / sd
    zt = (yh_te - mu) / sd
    res = np.abs(y_cal - yh_cal)
    q_glob = conformal_q(res, alpha)

    lo = np.empty(len(yh_te), dtype=np.float64)
    hi = np.empty(len(yh_te), dtype=np.float64)
    ess_list = []
    fb_cnt = 0
    for t in range(len(yh_te)):
        w = np.exp(-0.5 * ((zc - zt[t]) / sigma_y) ** 2)
        q, ess, fb = weighted_conformal_q(res, w, alpha, q_glob)
        lo[t] = max(0.0, yh_te[t] - q)
        hi[t] = yh_te[t] + q
        ess_list.append(ess)
        fb_cnt += int(fb)
    return lo, hi, float(np.mean(ess_list)), fb_cnt / len(yh_te)


def interval_oracle(y_cal, yh_cal, y_te, yh_te, q95: float, alpha=ALPHA):
    s_pos = y_cal - yh_cal
    s_neg = yh_cal - y_cal
    pk_c = y_cal > q95
    pk_t = y_te > q95
    lo = np.empty(len(yh_te), dtype=np.float64)
    hi = np.empty(len(yh_te), dtype=np.float64)
    for mask_c, mask_t in [(pk_c, pk_t), (~pk_c, ~pk_t)]:
        qp = conformal_q(s_pos[mask_c], alpha / 2.0)
        qm = conformal_q(s_neg[mask_c], alpha / 2.0)
        lo[mask_t] = np.clip(yh_te[mask_t] - qm, 0.0, None)
        hi[mask_t] = yh_te[mask_t] + qp
    return lo, hi, float(pk_c.sum()), 0.0


def interval_pa_acp_groups(y_cal, yh_cal, p_cal, yh_te, p_te, n_bins: int, asym_hi: float, alpha=ALPHA, min_n=30):
    s_pos = y_cal - yh_cal
    s_neg = yh_cal - y_cal
    qp_glob = conformal_q(s_pos, alpha / 2.0)
    qm_glob = conformal_q(s_neg, alpha / 2.0)

    edges = np.quantile(p_cal, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -0.01
    edges[-1] = 1.01
    # Ensure strictly increasing edges if ties occur
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6

    cal_bin = np.digitize(p_cal, edges[1:-1], right=True)
    te_bin = np.digitize(p_te, edges[1:-1], right=True)

    lo = np.empty(len(yh_te), dtype=np.float64)
    hi = np.empty(len(yh_te), dtype=np.float64)
    fb_cnt = 0
    sizes = []
    for b in range(n_bins):
        mc = cal_bin == b
        mt = te_bin == b
        sizes.append(int(mc.sum()))
        # Highest risk bin uses asym_hi for upper bound; lower bins stay symmetric
        a_pos = asym_hi if b == n_bins - 1 else (alpha / 2.0)
        a_neg = alpha - a_pos
        if mc.sum() >= min_n:
            qp = conformal_q(s_pos[mc], a_pos)
            qm = conformal_q(s_neg[mc], a_neg)
        else:
            qp, qm = qp_glob, qm_glob
            fb_cnt += int(mt.sum())
        lo[mt] = np.clip(yh_te[mt] - qm, 0.0, None)
        hi[mt] = yh_te[mt] + qp
    return lo, hi, float(np.mean(sizes)), fb_cnt / len(yh_te)


def interval_pa_acp_continuous(
    y_cal,
    yh_cal,
    p_cal,
    yh_te,
    p_te,
    sigma: float,
    alpha_pos_min: float,
    eta: float = 0.0,
    alpha: float = ALPHA,
    rank_space: bool = False,
):
    """Continuous Risk-Conditioned Asymmetric Conformal Prediction (PA-ACP).
    If rank_space=True, computes Gaussian kernel weights in empirical-CDF rank space u in [0, 1].
    """
    s_pos = y_cal - yh_cal
    s_neg = yh_cal - y_cal
    n_cal = len(y_cal)
    qp_glob = conformal_q(s_pos, alpha / 2.0)
    qm_glob = conformal_q(s_neg, alpha / 2.0)

    p_lo = float(np.quantile(p_cal, 0.50))
    p_hi = float(np.quantile(p_cal, 0.95))
    denom = max(p_hi - p_lo, 1e-4)

    if rank_space:
        p_sorted = np.sort(p_cal)
        k_cal = np.searchsorted(p_sorted, p_cal, side="right") / max(n_cal, 1)
        k_te = np.searchsorted(p_sorted, p_te, side="right") / max(n_cal, 1)
    else:
        k_cal = p_cal
        k_te = p_te

    # Recency weight term: calibration indices near end of cal are most recent
    age_norm = (n_cal - 1 - np.arange(n_cal, dtype=np.float64)) / max(n_cal, 1)
    rec_factor = np.exp(-eta * age_norm) if eta > 0.0 else 1.0

    lo = np.empty(len(yh_te), dtype=np.float64)
    hi = np.empty(len(yh_te), dtype=np.float64)
    ess_list = []
    fb_cnt = 0

    for t in range(len(yh_te)):
        r_t = float(np.clip((p_te[t] - p_lo) / denom, 0.0, 1.0))
        a_pos = (alpha / 2.0) - ((alpha / 2.0) - alpha_pos_min) * r_t
        a_neg = alpha - a_pos

        w = np.exp(-0.5 * ((k_cal - k_te[t]) / sigma) ** 2) * rec_factor
        qp, ess_p, fb_p = weighted_conformal_q(s_pos, w, a_pos, qp_glob)
        qm, _, fb_m = weighted_conformal_q(s_neg, w, a_neg, qm_glob)

        lo[t] = max(0.0, yh_te[t] - qm)
        hi[t] = yh_te[t] + qp
        # Guard against degenerate inverted interval if extreme negative residual shift occurs
        if lo[t] > hi[t]:
            mid = 0.5 * (lo[t] + hi[t])
            lo[t], hi[t] = max(0.0, mid), mid
        ess_list.append(ess_p)
        fb_cnt += int(fb_p or fb_m)

    return lo, hi, float(np.mean(ess_list)), fb_cnt / len(yh_te)


def evaluate_intervals(yt, lo, hi, q95: float, prev_y, block_len: int, ess_mean: float, fb_rate: float, with_ci: bool = True):
    yt = np.asarray(yt, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    pv = np.asarray(prev_y, dtype=np.float64)

    cov = ((yt >= lo) & (yt <= hi)).astype(float)
    width = hi - lo
    winkler = width + (2.0 / ALPHA) * ((lo - yt) * (yt < lo) + (yt - hi) * (yt > hi))
    upper_viol = (yt > hi).astype(float)

    pk = yt > q95
    npk = ~pk
    on = pk & (pv <= q95)

    out = {
        "N_all": int(len(yt)),
        "N_peak": int(pk.sum()),
        "N_onset": int(on.sum()),
        "cov_all": float(cov.mean()),
        "cov_non_peak": float(cov[npk].mean()) if npk.any() else np.nan,
        "cov_peak": float(cov[pk].mean()) if pk.any() else np.nan,
        "cov_onset": float(cov[on].mean()) if on.any() else np.nan,
        "width_all": float(width.mean()),
        "width_non_peak": float(width[npk].mean()) if npk.any() else np.nan,
        "width_peak": float(width[pk].mean()) if pk.any() else np.nan,
        "winkler_all": float(winkler.mean()),
        "winkler_peak": float(winkler[pk].mean()) if pk.any() else np.nan,
        "upper_viol_all": float(upper_viol.mean()),
        "upper_viol_peak": float(upper_viol[pk].mean()) if pk.any() else np.nan,
        "mean_ESS": float(ess_mean),
        "fallback_rate": float(fb_rate),
    }
    if with_ci:
        ci_all = et.block_bootstrap_ci(cov, block=block_len, n_boot=800, seed=42)
        # For peak coverage CI, use standard bootstrap over peak indicators
        rng = np.random.default_rng(42)
        pk_cov = cov[pk]
        boot_pk = [pk_cov[rng.integers(0, len(pk_cov), size=len(pk_cov))].mean() for _ in range(800)]
        out["cov_all_ci95_lo"] = ci_all[0]
        out["cov_all_ci95_hi"] = ci_all[1]
        out["cov_peak_ci95_lo"] = float(np.percentile(boot_pk, 2.5))
        out["cov_peak_ci95_hi"] = float(np.percentile(boot_pk, 97.5))
    return out


def match_split_conformal_width(y_cal, yh_cal, yh_te, target_width: float):
    """Binary search alpha_eq on cal so Split Conformal matches PA-ACP's exact mean width on test."""
    res = np.abs(y_cal - yh_cal)
    lo_a, hi_a = 0.0005, 0.50
    for _ in range(30):
        mid_a = 0.5 * (lo_a + hi_a)
        q = conformal_q(res, mid_a)
        w = float((yh_te + q - np.clip(yh_te - q, 0.0, None)).mean())
        if w > target_width:
            lo_a = mid_a
        else:
            hi_a = mid_a
    q = conformal_q(res, 0.5 * (lo_a + hi_a))
    return np.clip(yh_te - q, 0.0, None), yh_te + q


def run_dataset(key: str):
    print(f"\n{'='*72}\nRUNNING PA-ACP & BASELINES ON DATASET {key}\n{'='*72}")
    ds = et.make_dataset_v2(key, scale_mode="log1p", verbose=False)
    views_reg, yhat, p_risk, risk_rows, risk_desc, cal_mode, xinfo = train_forecaster_and_risk(key, ds)
    plot_reliability(key, views_reg, p_risk, ds["q95"])

    # Train CQR quantile model once on train (early-stopped on val)
    mq = xgb.XGBRegressor(
        n_estimators=800,
        max_depth=xinfo["cfg"]["max_depth"],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.3,
        min_child_weight=5,
        tree_method="hist",
        early_stopping_rounds=40,
        objective="reg:quantileerror",
        quantile_alpha=np.array([ALPHA / 2.0, 0.5, 1.0 - ALPHA / 2.0]),
        n_jobs=et.NJOBS,
        random_state=42,
    )
    mq.fit(views_reg["train"]["X_tab"], views_reg["train"]["y_model"], eval_set=[(views_reg["val"]["X_tab"], views_reg["val"]["y_model"])], verbose=False)
    cqr_raw = {}
    for s in ("val", "cal", "test"):
        qpred = mq.predict(views_reg[s]["X_tab"])
        cqr_raw[s] = (et.to_unit(ds, qpred[:, 0]), et.to_unit(ds, qpred[:, 2]))

    # -------------------------------------------------------------------
    # Step A: Leakage-free tuning inside val (val_cal -> val_eval)
    # -------------------------------------------------------------------
    y_v = views_reg["val"]["y_raw"]
    yh_v = yhat["val"]
    pv_v = views_reg["val"]["prev_raw"]
    pr_v = p_risk["val"]
    mid = len(y_v) // 2

    y_vc, yh_vc, pr_vc = y_v[:mid], yh_v[:mid], pr_v[:mid]
    y_ve, yh_ve, pv_ve, pr_ve = y_v[mid:], yh_v[mid:], pv_v[mid:], pr_v[mid:]

    tuning_rows = []

    def score_val(mname, cfg_dict, lo_ve, hi_ve, ess, fb):
        m = evaluate_intervals(y_ve, lo_ve, hi_ve, ds["q95"], pv_ve, ds["block_len"], ess, fb, with_ci=False)
        tuning_rows.append({"dataset": key, "family": mname, "cfg": json.dumps(cfg_dict, sort_keys=True), **m})
        return m

    # Tune ACI gamma
    best_aci_gamma, best_aci_score = 0.005, -1e9
    for g in (0.005, 0.02):
        lo_v, hi_v, ess, fb = interval_aci(y_vc, yh_vc, y_ve, yh_ve, g)
        m = score_val("ACI", {"gamma": g}, lo_v, hi_v, ess, fb)
        sc = m["cov_peak"] - 2.0 * max(0.0, 0.89 - m["cov_all"]) - 0.01 * m["winkler_all"]
        if sc > best_aci_score:
            best_aci_score, best_aci_gamma = sc, g

    # Tune Local-yhat sigma
    best_ly_sig, best_ly_score = 0.5, -1e9
    for sy in (0.25, 0.5, 1.0):
        lo_v, hi_v, ess, fb = interval_local_yhat(y_vc, yh_vc, yh_ve, sy)
        m = score_val("Local-yhat", {"sigma_y": sy}, lo_v, hi_v, ess, fb)
        sc = m["cov_peak"] - 3.0 * max(0.0, 0.89 - m["cov_all"]) - 0.001 * m["width_all"]
        if sc > best_ly_score:
            best_ly_score, best_ly_sig = sc, sy

    # Tune PA-ACP Risk Groups
    best_grp_cfg, best_grp_score = {"n_bins": 2, "asym_hi": 0.02}, -1e9
    for nb in (2, 3):
        for ah in (0.01, 0.02, 0.05):
            lo_v, hi_v, ess, fb = interval_pa_acp_groups(y_vc, yh_vc, pr_vc, yh_ve, pr_ve, nb, ah)
            m = score_val("PA-ACP-Groups", {"n_bins": nb, "asym_hi": ah}, lo_v, hi_v, ess, fb)
            penalty = 4.0 * max(0.0, 0.89 - m["cov_all"])
            sc = m["cov_peak"] - penalty - 1e-4 * m["width_all"]
            if sc > best_grp_score:
                best_grp_score, best_grp_cfg = sc, {"n_bins": nb, "asym_hi": ah}

    # Tune PA-ACP Continuous Symmetric (sigma)
    best_sym_sig, best_sym_score = 0.05, -1e9
    for sig in (0.01, 0.02, 0.05, 0.10, 0.20):
        lo_v, hi_v, ess, fb = interval_pa_acp_continuous(y_vc, yh_vc, pr_vc, yh_ve, pr_ve, sig, alpha_pos_min=0.05)
        m = score_val("PA-ACP-Cont-Sym", {"sigma": sig}, lo_v, hi_v, ess, fb)
        sc = m["cov_peak"] - 4.0 * max(0.0, 0.89 - m["cov_all"]) - 1e-4 * m["width_all"]
        if sc > best_sym_score:
            best_sym_score, best_sym_sig = sc, sig

    # Tune PA-ACP Continuous + Asymmetric in raw p-space (sigma, alpha_pos_min)
    best_full_cfg, best_full_score = {"sigma": 0.05, "alpha_pos_min": 0.02}, -1e9
    for sig in (0.01, 0.02, 0.05, 0.10, 0.20):
        for apm in (0.01, 0.02, 0.03):
            lo_v, hi_v, ess, fb = interval_pa_acp_continuous(y_vc, yh_vc, pr_vc, yh_ve, pr_ve, sig, alpha_pos_min=apm)
            m = score_val("PA-ACP-Full", {"sigma": sig, "alpha_pos_min": apm}, lo_v, hi_v, ess, fb)
            feasible_bonus = 1.0 if m["cov_all"] >= 0.895 else -4.0 * (0.895 - m["cov_all"])
            sc = feasible_bonus + m["cov_peak"] - 1e-4 * m["width_all"]
            if sc > best_full_score:
                best_full_score, best_full_cfg = sc, {"sigma": sig, "alpha_pos_min": apm}

    # Tune PA-ACP Continuous Rank + Asymmetric (sigma_u, alpha_pos_min)
    best_rank_cfg, best_rank_score = {"sigma_u": 0.10, "alpha_pos_min": 0.02}, -1e9
    for sig_u in (0.05, 0.10, 0.15, 0.25):
        for apm in (0.01, 0.02, 0.03):
            lo_v, hi_v, ess, fb = interval_pa_acp_continuous(
                y_vc, yh_vc, pr_vc, yh_ve, pr_ve, sig_u, alpha_pos_min=apm, rank_space=True
            )
            m = score_val("PA-ACP-Rank", {"sigma_u": sig_u, "alpha_pos_min": apm}, lo_v, hi_v, ess, fb)
            feasible_bonus = 1.0 if m["cov_all"] >= 0.895 else -4.0 * (0.895 - m["cov_all"])
            sc = feasible_bonus + m["cov_peak"] - 1e-4 * m["width_all"]
            if sc > best_rank_score:
                best_rank_score, best_rank_cfg = sc, {"sigma_u": sig_u, "alpha_pos_min": apm}

    # Tune PA-ACP (+ Recency)
    best_eta, best_rec_score = 0.5, -1e9
    for eta in (0.5, 1.0, 2.0):
        lo_v, hi_v, ess, fb = interval_pa_acp_continuous(
            y_vc, yh_vc, pr_vc, yh_ve, pr_ve, best_full_cfg["sigma"], best_full_cfg["alpha_pos_min"], eta=eta
        )
        m = score_val("PA-ACP-Recency", {**best_full_cfg, "eta": eta}, lo_v, hi_v, ess, fb)
        feasible_bonus = 1.0 if m["cov_all"] >= 0.895 else -4.0 * (0.895 - m["cov_all"])
        sc = feasible_bonus + m["cov_peak"] - 1e-4 * m["width_all"]
        if sc > best_rec_score:
            best_rec_score, best_eta = sc, eta

    print(
        f"  [{key}] Frozen val_eval choices -> ACI gamma={best_aci_gamma}, Local-yhat sig={best_ly_sig}, "
        f"Groups={best_grp_cfg}, ContSym sig={best_sym_sig}, Full PA-ACP={best_full_cfg}, "
        f"Rank PA-ACP={best_rank_cfg}, Recency eta={best_eta}"
    )

    # -------------------------------------------------------------------
    # Step B: Calibrate on full untouched cal, evaluate ONCE on test
    # -------------------------------------------------------------------
    y_cal, yh_cal, pr_cal = views_reg["cal"]["y_raw"], yhat["cal"], p_risk["cal"]
    y_te, yh_te, pv_te, pr_te = views_reg["test"]["y_raw"], yhat["test"], views_reg["test"]["prev_raw"], p_risk["test"]
    hr_cal = pd.to_datetime(views_reg["cal"]["timestamps"]).hour.to_numpy()
    hr_te = pd.to_datetime(views_reg["test"]["timestamps"]).hour.to_numpy()

    methods = {}
    methods["Split Conformal"] = interval_split_conformal(y_cal, yh_cal, yh_te)
    methods["Hour-Conditional (Mondrian)"] = interval_hour_mondrian(y_cal, yh_cal, hr_cal, yh_te, hr_te)

    # CQR
    e_cqr = np.maximum(cqr_raw["cal"][0] - y_cal, y_cal - cqr_raw["cal"][1])
    q_cqr = conformal_q(e_cqr, ALPHA)
    methods["CQR"] = (np.clip(cqr_raw["test"][0] - q_cqr, 0.0, None), cqr_raw["test"][1] + q_cqr, len(y_cal), 0.0)

    methods[f"ACI (gamma={best_aci_gamma})"] = interval_aci(y_cal, yh_cal, y_te, yh_te, best_aci_gamma)
    methods["Local-yhat Conformal"] = interval_local_yhat(y_cal, yh_cal, yh_te, best_ly_sig)
    methods["PA-ACP (Risk Groups)"] = interval_pa_acp_groups(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, best_grp_cfg["n_bins"], best_grp_cfg["asym_hi"]
    )
    methods["PA-ACP (Continuous, Symmetric)"] = interval_pa_acp_continuous(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, best_sym_sig, alpha_pos_min=0.05
    )
    lo_pa, hi_pa, ess_pa, fb_pa = interval_pa_acp_continuous(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, best_full_cfg["sigma"], best_full_cfg["alpha_pos_min"]
    )
    methods["PA-ACP (Full: Cont + Asym)"] = (lo_pa, hi_pa, ess_pa, fb_pa)
    lo_rk, hi_rk, ess_rk, fb_rk = interval_pa_acp_continuous(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, best_rank_cfg["sigma_u"], best_rank_cfg["alpha_pos_min"], rank_space=True
    )
    methods["PA-ACP (Rank + Asym)"] = (lo_rk, hi_rk, ess_rk, fb_rk)
    methods["PA-ACP (+ Recency)"] = interval_pa_acp_continuous(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, best_full_cfg["sigma"], best_full_cfg["alpha_pos_min"], eta=best_eta
    )

    # Use Rank PA-ACP for equal-width comparison if it scored higher on val_eval, else Full PA-ACP
    use_rank_main = best_rank_score > best_full_score
    lo_main, hi_main = (lo_rk, hi_rk) if use_rank_main else (lo_pa, hi_pa)
    target_w = float((hi_main - lo_main).mean())
    lo_eq, hi_eq = match_split_conformal_width(y_cal, yh_cal, yh_te, target_w)
    methods["Split Conformal (Equal Width)"] = (lo_eq, hi_eq, len(y_cal), 0.0)

    # Oracle upper bound diagnostic
    methods["Oracle (Non-deployable Diagnostic)"] = interval_oracle(y_cal, yh_cal, y_te, yh_te, ds["q95"])

    res_rows = []
    for mname, (lo, hi, ess, fb) in methods.items():
        m = evaluate_intervals(y_te, lo, hi, ds["q95"], pv_te, ds["block_len"], ess, fb, with_ci=True)
        res_rows.append({"dataset": key, "method": mname, **m})
        print(
            f"  [{key}] {mname:36s} cov_all={m['cov_all']:.3f} cov_peak={m['cov_peak']:.3f} "
            f"cov_onset={m['cov_onset']:.3f} width={m['width_all']:.2f} winkler={m['winkler_all']:.2f} "
            f"up_viol_pk={m['upper_viol_peak']:.3f} ESS={m['mean_ESS']:.1f} fb={m['fallback_rate']:.2f}"
        )

    # Export winning Continuous PA-ACP timestamped predictions (val, cal, test) in shared Zahira schema
    lo_va_all = np.full(len(y_v), np.nan)
    hi_va_all = np.full(len(y_v), np.nan)
    if use_rank_main:
        lo_ve, hi_ve, _, _ = interval_pa_acp_continuous(
            y_vc, yh_vc, pr_vc, yh_ve, pr_ve, best_rank_cfg["sigma_u"], best_rank_cfg["alpha_pos_min"], rank_space=True
        )
    else:
        lo_ve, hi_ve, _, _ = interval_pa_acp_continuous(
            y_vc, yh_vc, pr_vc, yh_ve, pr_ve, best_full_cfg["sigma"], best_full_cfg["alpha_pos_min"]
        )
    lo_va_all[mid:], hi_va_all[mid:] = lo_ve, hi_ve

    lo_cal_na = np.full(len(y_cal), np.nan)
    hi_cal_na = np.full(len(y_cal), np.nan)

    out_preds_csv = os.path.join(et.RES_V2, f"exp3_pa_acp_{key}_preds.csv")
    et.export_predictions_csv(
        out_preds_csv,
        timestamps=np.concatenate([views_reg[s]["timestamps"].to_numpy() for s in ("val", "cal", "test")]),
        splits=(["val"] * len(y_v)) + (["cal"] * len(y_cal)) + (["test"] * len(y_te)),
        y_true=np.concatenate([y_v, y_cal, y_te]),
        y_pred=np.concatenate([yh_v, yh_cal, yh_te]),
        q95=ds["q95"],
        prev_y=np.concatenate([pv_v, views_reg["cal"]["prev_raw"], pv_te]),
        p_risk=np.concatenate([pr_v, pr_cal, pr_te]),
        lo=np.concatenate([lo_va_all, lo_cal_na, lo_main]),
        hi=np.concatenate([hi_va_all, hi_cal_na, hi_main]),
    )
    print(f"  [SAVED] {out_preds_csv}")

    # Plot 3-day test episode comparison: Split Conformal vs PA-ACP
    lo_sp, hi_sp, _, _ = methods["Split Conformal"]
    pk_idx = np.where(y_te > ds["q95"])[0]
    span = 3 * (1440 // ds["step_min"])
    start_idx = max(0, int(pk_idx[0]) - span // 4) if len(pk_idx) > 0 else 0
    sl = slice(start_idx, min(len(y_te), start_idx + span))
    ts_sl = pd.to_datetime(views_reg["test"]["timestamps"])[sl]

    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(ts_sl, lo_sp[sl], hi_sp[sl], color="#94a3b8", alpha=0.35, label="Split Conformal (90%)")
    ax.fill_between(ts_sl, lo_main[sl], hi_main[sl], color="#16a34a", alpha=0.30, label="PA-ACP (90%)")
    ax.plot(ts_sl, y_te[sl], color="#111827", lw=1.2, label="Actual")
    ax.plot(ts_sl, yh_te[sl], color="#2563eb", lw=1.0, ls="--", label="XGBoost forecast")
    ax.axhline(ds["q95"], color="#dc2626", ls=":", lw=1.0, label="Train $q_{95}$ threshold")
    ax.set_ylabel(ds["unit"])
    ax.set_title(f"[{key}] 90% Prediction Intervals Around Test Peak Episode")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(et.FIG_V2, f"fig_pa_acp_intervals_{key}.pdf"))
    plt.close(fig)

    frozen_cfg = {
        "xinfo": xinfo,
        "risk_clf_desc": risk_desc,
        "cal_mode": cal_mode,
        "aci_gamma": best_aci_gamma,
        "local_yhat_sigma": best_ly_sig,
        "pa_acp_groups": best_grp_cfg,
        "pa_acp_cont_sym_sigma": best_sym_sig,
        "pa_acp_full": best_full_cfg,
        "pa_acp_rank": best_rank_cfg,
        "pa_acp_recency_eta": best_eta,
        "main_continuous_variant": "rank" if use_rank_main else "full",
    }
    return risk_rows, tuning_rows, res_rows, frozen_cfg


def plot_tradeoff(res_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    highlight = {
        "Split Conformal": ("#64748b", "o"),
        "Hour-Conditional (Mondrian)": ("#0284c7", "s"),
        "CQR": ("#d97706", "^"),
        "Local-yhat Conformal": ("#7c3aed", "v"),
        "PA-ACP (Risk Groups)": ("#0d9488", "D"),
        "PA-ACP (Continuous, Symmetric)": ("#22c55e", "P"),
        "PA-ACP (Full: Cont + Asym)": ("#15803d", "*"),
        "PA-ACP (Rank + Asym)": ("#065f46", "H"),
        "Split Conformal (Equal Width)": ("#94a3b8", "X"),
    }
    for ax, key in zip(axes, ("A", "B")):
        sub = res_df[res_df["dataset"] == key]
        for _, r in sub.iterrows():
            m = r["method"]
            if m in highlight:
                col, mk = highlight[m]
                ms = 135 if mk == "*" else 68
                ax.scatter(r["width_all"], r["cov_peak"], color=col, marker=mk, s=ms, label=m, zorder=4)
            elif m.startswith("ACI"):
                ax.scatter(r["width_all"], r["cov_peak"], color="#e11d48", marker="p", s=68, label="ACI", zorder=4)
        ax.axhline(0.90, color="#dc2626", ls="--", lw=1.0, label="0.90 target")
        ax.set_xlabel("Mean Interval Width")
        ax.set_ylabel("Peak Coverage ($y > q_{95}$)")
        ax.set_title(f"Dataset {key}: Peak Coverage vs. Mean Width")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=7.5, frameon=True)
    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.savefig(os.path.join(et.FIG_V2, "fig_pa_acp_tradeoff.pdf"))
    plt.close(fig)


def main():
    all_risk, all_tune, all_res = [], [], []
    frozen_all = {}
    for key in ("A", "B"):
        rk, tn, rs, fcfg = run_dataset(key)
        all_risk.extend(rk)
        all_tune.extend(tn)
        all_res.extend(rs)
        frozen_all[key] = fcfg

    pd.DataFrame(all_risk).to_csv(RISK_CSV, index=False)
    pd.DataFrame(all_tune).to_csv(TUNING_CSV, index=False)
    res_df = pd.DataFrame(all_res)
    res_df.to_csv(RES_CSV, index=False)
    with open(FROZEN_JSON, "w") as f:
        json.dump(frozen_all, f, indent=2)
    plot_tradeoff(res_df)
    print(f"\n[DONE] Saved {RISK_CSV}, {TUNING_CSV}, {RES_CSV}, {FROZEN_JSON} and figures in {et.FIG_V2}")


if __name__ == "__main__":
    main()

