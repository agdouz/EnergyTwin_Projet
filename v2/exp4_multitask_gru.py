"""EnergyTwin v2 - Exp 4 (§4 Supporting Contribution: Multi-Task GRU):
Shared GRU encoder with Huber regression head + weighted-BCE peak classification head:
  L_total = L_forecast_norm + lambda * L_peak_norm.
Compares on test:
  (i) Independent XGBoost forecaster + Independent XGBoost risk classifier
  (ii) Multi-Task GRU (point MAE, peak MAE, onset recall, risk PR-AUC, ROC-AUC, Brier, ECE)
  (iii) Frozen PA-ACP (Risk Groups & winning Continuous/Rank from exp3_frozen_config.json) fed by:
        - XGBoost forecast + Independent XGBoost risk
        - XGBoost forecast + Multi-Task GRU risk
        - Multi-Task GRU forecast + Multi-Task GRU risk
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import keras
from keras import layers
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core_v2 as et
import exp3_pa_acp as e3

BENCH_CSV = os.path.join(et.RES_V2, "exp1_fair_benchmark.csv")
FROZEN_JSON = os.path.join(et.RES_V2, "exp3_frozen_config.json")
LAMBDA_CSV = os.path.join(et.RES_V2, "exp4_multitask_lambda_val.csv")
COMP_CSV = os.path.join(et.RES_V2, "exp4_multitask_comparison.csv")
PA_COMP_CSV = os.path.join(et.RES_V2, "exp4_pa_acp_risk_comparison.csv")


def load_best_gru_cfg(key: str) -> dict:
    df = pd.read_csv(BENCH_CSV)
    sub = df[(df["dataset"] == key) & (df["model"] == "GRU")]
    min_val = float(sub["val_MAE"].min())
    sub12 = sub[(sub["window_h"] == 12) & (sub["val_MAE"] <= min_val + 0.005)]
    best = sub12.loc[sub12["val_MAE"].idxmin()] if not sub12.empty else sub.loc[sub["val_MAE"].idxmin()]
    return {
        "window_h": int(best["window_h"]),
        "W": int(best["W"]),
        "feature_set": str(best["feature_set"]),
        "cfg": json.loads(best["best_cfg"]),
    }


def _gru_inputs(view: dict):
    if view["X_stats"] is not None:
        return [view["X_seq"], view["X_stats"]]
    return view["X_seq"]


def build_multitask_gru(view_tr: dict, units: int, pos_weight: float, reg_scale: float, cls_scale: float, lam: float, lr: float = 1e-3):
    W, F = view_tr["X_seq"].shape[1], view_tr["X_seq"].shape[2]
    inp_seq = keras.Input((W, F), name="seq")
    h = layers.GRU(units)(inp_seq)
    if view_tr["X_stats"] is not None:
        inp_st = keras.Input((view_tr["X_stats"].shape[1],), name="stats")
        st_b = layers.Dense(16, activation="relu")(inp_st)
        feat = layers.Concatenate()([h, st_b])
        inputs = [inp_seq, inp_st]
    else:
        feat = h
        inputs = inp_seq

    shared = layers.Dropout(0.2)(feat)
    shared = layers.Dense(32, activation="relu")(shared)

    forecast_out = layers.Dense(1, name="forecast")(shared)
    peak_logit = layers.Dense(1, name="peak")(shared)

    model = keras.Model(inputs, {"forecast": forecast_out, "peak": peak_logit}, name="MultiTaskGRU")

    huber_base = keras.losses.Huber(delta=1.0)

    def reg_loss(y_true, y_pred):
        return huber_base(y_true, y_pred) / reg_scale

    def cls_loss(y_true, y_pred_logit):
        yt = keras.ops.reshape(keras.ops.cast(y_true, "float32"), (-1,))
        lg = keras.ops.reshape(y_pred_logit, (-1,))
        bce = keras.ops.maximum(lg, 0.0) - lg * yt + keras.ops.log1p(keras.ops.exp(-keras.ops.abs(lg)))
        w = 1.0 + (pos_weight - 1.0) * yt
        return keras.ops.mean(w * bce) / cls_scale

    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss={"forecast": reg_loss, "peak": cls_loss},
        loss_weights={"forecast": 1.0, "peak": lam},
    )
    return model


def fit_single_task_huber_gru(ginfo: dict, ds: dict, views: dict, seed: int = 42):
    et.set_seed(seed)
    W, F = views["train"]["X_seq"].shape[1], views["train"]["X_seq"].shape[2]
    inp_seq = keras.Input((W, F), name="seq")
    h = layers.GRU(ginfo["cfg"]["units"])(inp_seq)
    if views["train"]["X_stats"] is not None:
        inp_st = keras.Input((views["train"]["X_stats"].shape[1],), name="stats")
        st_b = layers.Dense(16, activation="relu")(inp_st)
        feat = layers.Concatenate()([h, st_b])
        inputs = [inp_seq, inp_st]
    else:
        feat = h
        inputs = inp_seq
    x = layers.Dropout(0.2)(feat)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(1)(x)
    m = keras.Model(inputs, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=1.0))
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    m.fit(
        _gru_inputs(views["train"]),
        views["train"]["y_model"],
        validation_data=(_gru_inputs(views["val"]), views["val"]["y_model"]),
        epochs=25,
        batch_size=256,
        callbacks=cbs,
        verbose=0,
    )
    pred_val = et.to_unit(ds, m.predict(_gru_inputs(views["val"]), batch_size=1024, verbose=0).ravel())
    val_mae = float(np.mean(np.abs(pred_val - views["val"]["y_raw"])))
    # Estimate Huber train loss scale
    tr_pred = m.predict(_gru_inputs(views["train"]), batch_size=1024, verbose=0).ravel()
    e = views["train"]["y_model"] - tr_pred
    ae = np.abs(e)
    reg_scale = float(np.mean(np.where(ae <= 1.0, 0.5 * e ** 2, ae - 0.5)))
    keras.backend.clear_session()
    return val_mae, max(reg_scale, 1e-4)


def fit_and_eval_multitask(ginfo: dict, ds: dict, views: dict, lam: float, reg_scale: float, seed: int):
    et.set_seed(seed)
    y_tr_bin = (views["train"]["y_raw"] > ds["q95"]).astype(np.float32)
    y_va_bin = (views["val"]["y_raw"] > ds["q95"]).astype(np.float32)
    r = float(y_tr_bin.mean())
    pos_weight = min(10.0, (1.0 - r) / max(r, 1e-6))
    # Approximate constant-logit weighted BCE scale for balanced normalization
    p0 = r
    logit0 = float(np.log(p0 / max(1.0 - p0, 1e-6)))
    bce0 = max(logit0, 0.0) - logit0 * y_tr_bin + np.log1p(np.exp(-abs(logit0)))
    cls_scale = max(float(np.mean((1.0 + (pos_weight - 1.0) * y_tr_bin) * bce0)), 1e-4)

    t0 = time.perf_counter()
    m = build_multitask_gru(views["train"], ginfo["cfg"]["units"], pos_weight, reg_scale, cls_scale, lam)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    m.fit(
        _gru_inputs(views["train"]),
        {"forecast": views["train"]["y_model"], "peak": y_tr_bin},
        validation_data=(_gru_inputs(views["val"]), {"forecast": views["val"]["y_model"], "peak": y_va_bin}),
        epochs=25,
        batch_size=256,
        callbacks=cbs,
        verbose=0,
    )
    train_s = time.perf_counter() - t0

    preds_reg, probs_raw = {}, {}
    for s in ("val", "cal", "test"):
        out = m.predict(_gru_inputs(views[s]), batch_size=1024, verbose=0)
        preds_reg[s] = et.to_unit(ds, out["forecast"].ravel())
        logits = out["peak"].ravel().astype(np.float64)
        probs_raw[s] = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    keras.backend.clear_session()
    return preds_reg, probs_raw, train_s


def recalibrate_inside_val(probs_raw: dict, y_va_raw: np.ndarray, q95: float):
    """Select calibrator inside val (val_cal -> val_eval), then refit on full val for cal & test."""
    y_va_bin = (y_va_raw > q95).astype(int)
    mid = len(y_va_bin) // 2
    p_vc, y_vc = probs_raw["val"][:mid], y_va_bin[:mid]
    p_ve, y_ve_raw = probs_raw["val"][mid:], y_va_raw[mid:]

    def apply_platt(pf, yf, pa):
        eps = 1e-6
        lf = np.log(np.clip(pf, eps, 1 - eps) / (1 - np.clip(pf, eps, 1 - eps)))[:, None]
        la = np.log(np.clip(pa, eps, 1 - eps) / (1 - np.clip(pa, eps, 1 - eps)))[:, None]
        lr = LogisticRegression(C=1.0).fit(lf, yf)
        return np.clip(lr.predict_proba(la)[:, 1], 0.0, 1.0)

    def apply_iso(pf, yf, pa):
        iso = IsotonicRegression(out_of_bounds="clip").fit(pf, yf)
        return np.clip(iso.predict(pa), 0.0, 1.0)

    cands = {
        "raw": p_ve,
        "platt": apply_platt(p_vc, y_vc, p_ve),
        "isotonic": apply_iso(p_vc, y_vc, p_ve),
    }
    best_cal = min(cands.keys(), key=lambda k: et.evaluate_risk(y_ve_raw, cands[k], q95)["Brier"])

    if best_cal == "raw":
        return {"val": probs_raw["val"], "cal": probs_raw["cal"], "test": probs_raw["test"]}, best_cal
    if best_cal == "platt":
        return {
            "val": np.concatenate([p_vc, cands["platt"]]),
            "cal": apply_platt(probs_raw["val"], y_va_bin, probs_raw["cal"]),
            "test": apply_platt(probs_raw["val"], y_va_bin, probs_raw["test"]),
        }, best_cal
    return {
        "val": np.concatenate([p_vc, cands["isotonic"]]),
        "cal": apply_iso(probs_raw["val"], y_va_bin, probs_raw["cal"]),
        "test": apply_iso(probs_raw["val"], y_va_bin, probs_raw["test"]),
    }, best_cal


def main():
    frozen_all = json.load(open(FROZEN_JSON))
    lam_rows, comp_rows, pa_rows = [], [], []

    for key in ("A", "B"):
        print(f"\n{'='*72}\nMULTI-TASK GRU & RISK COMPARISON ON DATASET {key}\n{'='*72}")
        ds = et.make_dataset_v2(key, scale_mode="std", verbose=False)
        ginfo = load_best_gru_cfg(key)
        views = et.get_views(ds, W=ginfo["W"], H=1, feature_set=ginfo["feature_set"])

        st_val_mae, reg_scale = fit_single_task_huber_gru(ginfo, ds, views, seed=42)
        print(f"  [{key}] Single-task Huber GRU val_MAE={st_val_mae:.4f}, reg_scale={reg_scale:.4f}")

        # Tune lambda on val (seed 42)
        cand_lams = [0.25, 0.5, 1.0, 2.0]
        lam_scores = []
        for lam in cand_lams:
            pr_reg, pr_prob, ts = fit_and_eval_multitask(ginfo, ds, views, lam, reg_scale, seed=42)
            mv = et.evaluate_predictions(views["val"]["y_raw"], pr_reg["val"], ds["q95"], views["val"]["prev_raw"])
            rv = et.evaluate_risk(views["val"]["y_raw"], pr_prob["val"], ds["q95"])
            mt = et.evaluate_predictions(views["test"]["y_raw"], pr_reg["test"], ds["q95"], views["test"]["prev_raw"])
            rt = et.evaluate_risk(views["test"]["y_raw"], pr_prob["test"], ds["q95"])
            row = {
                "dataset": key,
                "lambda": lam,
                "val_MAE": mv["MAE"],
                "val_MAE_peak": mv["MAE_peak"],
                "val_PR_AUC": rv["PR_AUC"],
                "val_ROC_AUC": rv["ROC_AUC"],
                "val_Brier": rv["Brier"],
                "test_MAE": mt["MAE"],
                "test_PR_AUC": rt["PR_AUC"],
                "train_s": round(ts, 2),
            }
            lam_rows.append(row)
            lam_scores.append(row)
            print(f"  [{key}] lambda={lam:<4.2f} val_MAE={mv['MAE']:.4f} val_PR_AUC={rv['PR_AUC']:.4f} val_ROC={rv['ROC_AUC']:.4f}")

        ldf = pd.DataFrame(lam_scores)
        feas = ldf[ldf["val_MAE"] <= 1.10 * st_val_mae]
        if not feas.empty:
            best_lam = float(feas.loc[feas["val_PR_AUC"].idxmax(), "lambda"])
        else:
            sc = ldf["val_PR_AUC"] - 0.1 * ldf["val_MAE"] / st_val_mae
            best_lam = float(ldf.loc[sc.idxmax(), "lambda"])
        print(f"  [{key}] Selected lambda={best_lam} on val.")

        # Load independent XGBoost predictions + independent risk from exp3
        exp3_df = pd.read_csv(os.path.join(et.RES_V2, f"exp3_pa_acp_{key}_preds.csv"))
        exp3_splits = {s: exp3_df[exp3_df["split"] == s] for s in ("val", "cal", "test")}
        assert len(exp3_splits["test"]) == len(views["test"]["y_raw"])
        assert np.allclose(exp3_splits["test"]["y_true"].to_numpy(), views["test"]["y_raw"])

        # Independent summary on test
        ind_reg_m = et.evaluate_predictions(
            exp3_splits["test"]["y_true"], exp3_splits["test"]["y_pred"], ds["q95"], views["test"]["prev_raw"]
        )
        ind_risk_m = et.evaluate_risk(exp3_splits["test"]["y_true"], exp3_splits["test"]["p_risk"], ds["q95"])
        comp_rows.append(
            {
                "dataset": key,
                "model": "Independent XGBoost (Point + Risk)",
                "seed": 42,
                "lambda": np.nan,
                "calibrator": frozen_all[key]["cal_mode"],
                "test_MAE": ind_reg_m["MAE"],
                "test_MAE_non_peak": ind_reg_m["MAE_non_peak"],
                "test_MAE_peak": ind_reg_m["MAE_peak"],
                "test_onset_recall_raw": ind_reg_m["onset_recall_raw"],
                "test_PR_AUC": ind_risk_m["PR_AUC"],
                "test_ROC_AUC": ind_risk_m["ROC_AUC"],
                "test_Brier": ind_risk_m["Brier"],
                "test_ECE_10bin": ind_risk_m["ECE_10bin"],
            }
        )

        # 3-seed confirmation for Multi-Task GRU
        seed42_reg, seed42_prob, seed42_cal = None, None, None
        for sd in et.SEEDS_FINAL:
            pr_reg, pr_prob_raw, ts = fit_and_eval_multitask(ginfo, ds, views, best_lam, reg_scale, seed=sd)
            pr_prob_cal, cal_mode = recalibrate_inside_val(pr_prob_raw, views["val"]["y_raw"], ds["q95"])
            if sd == 42:
                seed42_reg, seed42_prob, seed42_cal = pr_reg, pr_prob_cal, cal_mode
            mt = et.evaluate_predictions(views["test"]["y_raw"], pr_reg["test"], ds["q95"], views["test"]["prev_raw"])
            rt = et.evaluate_risk(views["test"]["y_raw"], pr_prob_cal["test"], ds["q95"])
            comp_rows.append(
                {
                    "dataset": key,
                    "model": "Multi-Task GRU",
                    "seed": sd,
                    "lambda": best_lam,
                    "calibrator": cal_mode,
                    "test_MAE": mt["MAE"],
                    "test_MAE_non_peak": mt["MAE_non_peak"],
                    "test_MAE_peak": mt["MAE_peak"],
                    "test_onset_recall_raw": mt["onset_recall_raw"],
                    "test_PR_AUC": rt["PR_AUC"],
                    "test_ROC_AUC": rt["ROC_AUC"],
                    "test_Brier": rt["Brier"],
                    "test_ECE_10bin": rt["ECE_10bin"],
                }
            )
            print(
                f"  [{key}] Multi-Task GRU seed={sd} ({cal_mode}): MAE={mt['MAE']:.4f} "
                f"peak_MAE={mt['MAE_peak']:.3f} PR_AUC={rt['PR_AUC']:.4f} ROC={rt['ROC_AUC']:.4f} Brier={rt['Brier']:.4f}"
            )

        # (iii) Feed Frozen PA-ACP with (1) XGB+IndepRisk, (2) XGB+MTRisk, (3) MTGRU+MTRisk
        fcfg = frozen_all[key]
        y_cal = exp3_splits["cal"]["y_true"].to_numpy()
        y_te = exp3_splits["test"]["y_true"].to_numpy()
        pv_te = views["test"]["prev_raw"]
        yh_xgb_cal = exp3_splits["cal"]["y_pred"].to_numpy()
        yh_xgb_te = exp3_splits["test"]["y_pred"].to_numpy()
        pr_ind_cal = exp3_splits["cal"]["p_risk"].to_numpy()
        pr_ind_te = exp3_splits["test"]["p_risk"].to_numpy()

        combos = [
            ("XGBoost + Indep. XGB Risk", yh_xgb_cal, yh_xgb_te, pr_ind_cal, pr_ind_te),
            ("XGBoost + Multi-Task GRU Risk", yh_xgb_cal, yh_xgb_te, seed42_prob["cal"], seed42_prob["test"]),
            ("Multi-Task GRU (Point + Risk)", seed42_reg["cal"], seed42_reg["test"], seed42_prob["cal"], seed42_prob["test"]),
        ]
        for cname, yhc, yht, prc, prt in combos:
            lo_g, hi_g, ess_g, fb_g = e3.interval_pa_acp_groups(
                y_cal, yhc, prc, yht, prt, fcfg["pa_acp_groups"]["n_bins"], fcfg["pa_acp_groups"]["asym_hi"]
            )
            mg = e3.evaluate_intervals(y_te, lo_g, hi_g, ds["q95"], pv_te, ds["block_len"], ess_g, fb_g, with_ci=True)
            pa_rows.append({"dataset": key, "pipeline": cname, "pa_variant": "PA-ACP (Risk Groups)", **mg})

            lo_f, hi_f, ess_f, fb_f = e3.interval_pa_acp_continuous(
                y_cal, yhc, prc, yht, prt, fcfg["pa_acp_full"]["sigma"], fcfg["pa_acp_full"]["alpha_pos_min"]
            )
            mf = e3.evaluate_intervals(y_te, lo_f, hi_f, ds["q95"], pv_te, ds["block_len"], ess_f, fb_f, with_ci=True)
            pa_rows.append({"dataset": key, "pipeline": cname, "pa_variant": "PA-ACP (Full: Cont + Asym)", **mf})

            lo_r, hi_r, ess_r, fb_r = e3.interval_pa_acp_continuous(
                y_cal, yhc, prc, yht, prt, fcfg["pa_acp_rank"]["sigma_u"], fcfg["pa_acp_rank"]["alpha_pos_min"], rank_space=True
            )
            mr = e3.evaluate_intervals(y_te, lo_r, hi_r, ds["q95"], pv_te, ds["block_len"], ess_r, fb_r, with_ci=True)
            pa_rows.append({"dataset": key, "pipeline": cname, "pa_variant": "PA-ACP (Rank + Asym)", **mr})

        # Decision check on dataset
        mt_mean_pr = float(
            pd.DataFrame([r for r in comp_rows if r["dataset"] == key and r["model"] == "Multi-Task GRU"])["test_PR_AUC"].mean()
        )
        better_risk = mt_mean_pr > ind_risk_m["PR_AUC"]
        print(
            f"  [{key}] DECISION (§4): Multi-Task GRU mean PR-AUC={mt_mean_pr:.4f} vs Indep XGB PR-AUC={ind_risk_m['PR_AUC']:.4f} "
            f"-> {'IMPROVED risk quality' if better_risk else 'DID NOT beat independent classifier (retain independent XGB risk)'}"
        )

    pd.DataFrame(lam_rows).to_csv(LAMBDA_CSV, index=False)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(COMP_CSV, index=False)
    pa_df = pd.DataFrame(pa_rows)
    pa_df.to_csv(PA_COMP_CSV, index=False)

    # Plot PR-AUC & PA-ACP Peak Coverage comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for i, key in enumerate(("A", "B")):
        sub_p = pa_df[(pa_df["dataset"] == key) & (pa_df["pa_variant"] == "PA-ACP (Rank + Asym)")]
        x = np.arange(len(sub_p))
        axes[i].bar(x, sub_p["cov_peak"], color=["#2563eb", "#0d9488", "#d97706"], width=0.55)
        axes[i].axhline(0.90, color="#dc2626", ls="--", lw=1.0, label="0.90 target")
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(["XGB +\nIndep. Risk", "XGB +\nMT-GRU Risk", "MT-GRU\n(Joint)"], fontsize=8)
        axes[i].set_ylim(0, 1.05)
        axes[i].set_ylabel("Peak Coverage ($y > q_{95}$)")
        axes[i].set_title(f"[{key}] PA-ACP (Rank+Asym) by Risk Source")
        axes[i].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(et.FIG_V2, "fig_multitask_comparison.pdf"))
    plt.close(fig)
    print(f"\n[DONE] Saved {LAMBDA_CSV}, {COMP_CSV}, {PA_COMP_CSV}")


if __name__ == "__main__":
    main()

