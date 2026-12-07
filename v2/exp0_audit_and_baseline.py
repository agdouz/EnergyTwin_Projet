"""EnergyTwin v2 - Exp 0:
1) Leakage & data audits (past-only imputation causality, boundary window integrity,
   common origin alignment across W=6h/12h/24h, 55/15/15/15 split & peak counts).
2) Reference baselines (Persistence, Seasonal D-1, Seasonal W-1, XGBoost W=24h Feature Set C)
   and baseline XGBoost P95 risk classifier with val-calibrated probabilities.
3) Export unified timestamped predictions to results_v2/ref_{A,B}_xgboost_preds.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

import core_v2 as et


def audit_dataset(key: str):
    print(f"\n{'='*72}\nAUDITING DATASET {key}\n{'='*72}")
    ds = et.make_dataset_v2(key, scale_mode="log1p", verbose=True)
    sph = ds["steps_per_hour"]

    # 1. Past-only imputation causality test for Household (B)
    if key == "B":
        hpc = et.build_raw_hourly_B()
        observed_full = hpc["Global_active_power"].notna()
        f_full = et.impute_past_only(hpc, observed_full)
        valid_rows = ~f_full.isna().any(axis=1)
        first_valid = int(np.argmax(valid_rows.to_numpy())) if not valid_rows.all() else 0
        f_full_clean = f_full.iloc[first_valid:]
        assert len(f_full_clean) == ds["n"]

        for split_name in ("train", "val", "cal"):
            cut = ds["splits"][split_name][1]
            hpc_cut = hpc.iloc[: first_valid + cut]
            obs_cut = hpc_cut["Global_active_power"].notna()
            f_cut = et.impute_past_only(hpc_cut, obs_cut).iloc[first_valid:]
            assert np.array_equal(
                f_cut.to_numpy(), f_full_clean.iloc[:cut].to_numpy(), equal_nan=True
            ), f"Imputation leakage detected at boundary {split_name} (cut={cut})!"
        print(f"  [PASS] Past-only imputation bit-identical on truncated prefixes (train/val/cal).")

    # 2. Common origin alignment across W = 6h, 12h, 24h (H = 1)
    windows_h = [6, 12, 24]
    ref_rows = None
    for wh in windows_h:
        W = wh * sph
        views = et.get_views(ds, W=W, H=1, feature_set="C")
        if ref_rows is None:
            ref_rows = {s: views[s]["rows"] for s in ("train", "val", "cal", "test")}
        else:
            for s in ("train", "val", "cal", "test"):
                assert np.array_equal(
                    views[s]["rows"], ref_rows[s]
                ), f"Origin mismatch for {key} W={wh}h split={s}"
    print(f"  [PASS] Exact target timestamp alignment verified across W={windows_h}h.")

    # 3. Boundary window integrity check on W=24h
    W24 = 24 * sph
    views24 = et.get_views(ds, W=W24, H=1, feature_set="C")
    for s in ("train", "val", "cal", "test"):
        v = views24[s]
        rows = v["rows"]
        orig = v["origin_rows"]
        assert np.all(orig == rows - 1)
        assert np.all(ds["ok"][rows])
        assert np.all(v["X_tab"][:, : W24 * len(ds["features"])] == v["X_seq"].reshape(len(rows), -1))
        assert np.all(v["X_tab"][:, W24 * len(ds["features"]) :] == v["X_stats"])
        # Check first 3 and last 3 sequences strictly precede target
        for idx in list(range(min(3, len(rows)))) + list(range(max(0, len(rows) - 3), len(rows))):
            t = int(orig[idx])
            j = int(rows[idx])
            win_end = t
            win_start = t - W24 + 1
            assert 0 <= win_start <= win_end < j
            assert np.allclose(v["X_seq"][idx, -1, ds["idx_y"]], ds["y_model"][t])
            assert np.isclose(v["y_raw"][idx], ds["y_raw"][j])
    print(f"  [PASS] Boundary window integrity & A/B/C feature equivalence verified on all splits.")

    # 4. Split summary rows
    split_rows = []
    for s, (a, b) in ds["splits"].items():
        v = views24[s]
        yt = v["y_raw"]
        pv = v["prev_raw"]
        is_p = yt > ds["q95"]
        is_on = is_p & (pv <= ds["q95"])
        split_rows.append(
            {
                "dataset": key,
                "split": s,
                "start": str(ds["index"][a]),
                "end": str(ds["index"][b - 1]),
                "raw_rows": int(b - a),
                "observed_rows": int(ds["ok"][a:b].sum()),
                "usable_windows_W24h": int(len(yt)),
                "q95_train_only": float(ds["q95"]),
                "peak_count": int(is_p.sum()),
                "peak_rate": float(is_p.mean()),
                "onset_count": int(is_on.sum()),
            }
        )
    return ds, views24, split_rows


def run_baselines(key: str, ds: dict, views24: dict):
    print(f"\n--- Running Reference Baselines & Risk Classifier for {key} (W=24h, Set C, seed=42) ---")
    per_day = 1440 // ds["step_min"]
    summary_rows = []

    # Naive baselines on val, cal, test
    for s in ("val", "cal", "test"):
        v = views24[s]
        rows = v["rows"]
        yt = v["y_raw"]
        pv = v["prev_raw"]
        assert (rows - 7 * per_day >= 0).all()
        preds_map = {
            "Persistence (t)": ds["y_raw"][rows - 1],
            "Seasonal Daily (t-1d)": ds["y_raw"][rows - per_day],
            "Seasonal Weekly (t-7d)": ds["y_raw"][rows - 7 * per_day],
        }
        for mname, yp in preds_map.items():
            m = et.evaluate_predictions(yt, yp, ds["q95"], prev_y=pv)
            summary_rows.append({"dataset": key, "split": s, "model": mname, **m})

    # Reference XGBoost Regressor
    X_tr, y_tr = views24["train"]["X_tab"], views24["train"]["y_model"]
    X_va, y_va = views24["val"]["X_tab"], views24["val"]["y_model"]

    reg = xgb.XGBRegressor(
        n_estimators=1500,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=5,
        tree_method="hist",
        early_stopping_rounds=50,
        n_jobs=et.NJOBS,
        random_state=42,
    )
    reg.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    reg_preds = {}
    for s in ("val", "cal", "test"):
        yp = et.to_unit(ds, reg.predict(views24[s]["X_tab"]))
        reg_preds[s] = yp
        m = et.evaluate_predictions(views24[s]["y_raw"], yp, ds["q95"], prev_y=views24[s]["prev_raw"])
        summary_rows.append({"dataset": key, "split": s, "model": "XGBoost (W=24h, Set C)", **m})
        print(
            f"  [{key}] {s:4s} XGBoost MAE={m['MAE']:.4f} | non_peak={m['MAE_non_peak']:.4f} "
            f"| peak={m['MAE_peak']:.4f} | bias_peak={m['bias_peak']:.4f}"
        )

    # Reference XGBoost P95 Risk Classifier (compare unweighted vs weighted on val, then isotonic cal)
    y_tr_bin = (views24["train"]["y_raw"] > ds["q95"]).astype(int)
    y_va_bin = (views24["val"]["y_raw"] > ds["q95"]).astype(int)
    pos_rate = float(y_tr_bin.mean())
    spw = (1.0 - pos_rate) / max(pos_rate, 1e-6)

    best_clf = None
    best_name = None
    best_prauc = -1.0
    for cname, wgt in [("unweighted", 1.0), ("weighted", spw)]:
        clf = xgb.XGBClassifier(
            n_estimators=1500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.5,
            min_child_weight=5,
            scale_pos_weight=wgt,
            tree_method="hist",
            early_stopping_rounds=50,
            eval_metric="logloss",
            n_jobs=et.NJOBS,
            random_state=42,
        )
        clf.fit(X_tr, y_tr_bin, eval_set=[(X_va, y_va_bin)], verbose=False)
        p_va = clf.predict_proba(X_va)[:, 1]
        rm_va = et.evaluate_risk(views24["val"]["y_raw"], p_va, ds["q95"])
        print(
            f"  [{key}] RiskClf ({cname:10s}) val PR_AUC={rm_va['PR_AUC']:.4f} "
            f"ROC_AUC={rm_va['ROC_AUC']:.4f} Brier={rm_va['Brier']:.4f} ECE={rm_va['ECE_10bin']:.4f}"
        )
        if rm_va["PR_AUC"] > best_prauc:
            best_prauc = rm_va["PR_AUC"]
            best_clf = clf
            best_name = cname

    # Fit isotonic probability calibration on val; verify on cal & test
    p_va_raw = best_clf.predict_proba(X_va)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_va_raw, y_va_bin)
    risk_preds = {}
    for s in ("val", "cal", "test"):
        p_raw = best_clf.predict_proba(views24[s]["X_tab"])[:, 1]
        p_cal = np.clip(iso.predict(p_raw), 0.0, 1.0)
        # Keep raw if unweighted already has better Brier on cal, else isotonic
        risk_preds[s] = p_cal
        rm_raw = et.evaluate_risk(views24[s]["y_raw"], p_raw, ds["q95"])
        rm_cal = et.evaluate_risk(views24[s]["y_raw"], p_cal, ds["q95"])
        print(
            f"  [{key}] {s:4s} Risk ({best_name}) raw Brier={rm_raw['Brier']:.4f} ECE={rm_raw['ECE_10bin']:.4f} | "
            f"iso Brier={rm_cal['Brier']:.4f} ECE={rm_cal['ECE_10bin']:.4f} PR_AUC={rm_cal['PR_AUC']:.4f}"
        )

    # Export unified timestamped CSV covering val, cal, test
    all_ts, all_splits, all_yt, all_yp, all_pv, all_pr = [], [], [], [], [], []
    for s in ("val", "cal", "test"):
        v = views24[s]
        all_ts.append(v["timestamps"].to_numpy())
        all_splits.extend([s] * len(v["y_raw"]))
        all_yt.append(v["y_raw"])
        all_yp.append(reg_preds[s])
        all_pv.append(v["prev_raw"])
        all_pr.append(risk_preds[s])

    out_csv = os.path.join(et.RES_V2, f"ref_{key}_xgboost_preds.csv")
    et.export_predictions_csv(
        out_csv,
        timestamps=np.concatenate(all_ts),
        splits=all_splits,
        y_true=np.concatenate(all_yt),
        y_pred=np.concatenate(all_yp),
        q95=ds["q95"],
        prev_y=np.concatenate(all_pv),
        p_risk=np.concatenate(all_pr),
    )
    print(f"  [SAVED] {out_csv}")
    return summary_rows


def main():
    all_split_rows = []
    all_summary_rows = []
    for key in ("A", "B"):
        ds, views24, s_rows = audit_dataset(key)
        all_split_rows.extend(s_rows)
        all_summary_rows.extend(run_baselines(key, ds, views24))

    split_df = pd.DataFrame(all_split_rows)
    split_path = os.path.join(et.RES_V2, "split_summary.csv")
    split_df.to_csv(split_path, index=False)

    sum_df = pd.DataFrame(all_summary_rows)
    sum_path = os.path.join(et.RES_V2, "exp0_baseline_summary.csv")
    sum_df.to_csv(sum_path, index=False)

    print(f"\n[DONE] Saved {split_path} and {sum_path}")
    print("\nTest Set Summary (MAE & MAE identity verified):")
    print(
        sum_df[sum_df["split"] == "test"][
            ["dataset", "model", "N", "N_peak", "MAE", "MAE_non_peak", "MAE_peak", "bias_peak"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

