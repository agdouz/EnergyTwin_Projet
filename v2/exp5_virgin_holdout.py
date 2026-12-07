"""EnergyTwin v2 - Exp 5 (§1.1 Virgin Unseen Holdout Confirmation):
- Downloads UCI ElectricityLoadDiagrams20112014 (if not already present), resamples 2012-2014 to
  completed hours (label='right', closed='right'), caches to data/eld/eld_hourly_v2.pkl.
- Strictly excludes the 6 clients already consulted in exp11 (MT_014, MT_094, MT_114, MT_203, MT_244, MT_314).
- Draws 3 genuinely unseen virgin clients (seed=2026) and evaluates ONCE with the completely frozen
  Dataset B configuration (W=12h, Set C, XGBoost max_depth=6, unweighted XGBoost risk classifier,
  and frozen PA-ACP parameters from exp3_frozen_config.json['B']). ZERO hyperparameter tuning.
"""
import os
import sys
import json
import zipfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import core_v2 as et
import exp3_pa_acp as e3

ELD_DIR = os.path.join(et.DATA_DIR, "eld")
ELD_ZIP = os.path.join(ELD_DIR, "LD2011_2014.zip")
ELD_TXT = os.path.join(ELD_DIR, "LD2011_2014.txt")
ELD_CACHE = os.path.join(ELD_DIR, "eld_hourly_v2.pkl")
ELD_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"

CONSULTED_CLIENTS = {"MT_014", "MT_094", "MT_114", "MT_203", "MT_244", "MT_314"}
FROZEN_JSON = os.path.join(et.RES_V2, "exp3_frozen_config.json")
SPLIT_OUT = os.path.join(et.RES_V2, "exp5_virgin_split_summary.csv")
RES_OUT = os.path.join(et.RES_V2, "exp5_virgin_holdout_results.csv")


def load_eld_hourly() -> pd.DataFrame:
    os.makedirs(ELD_DIR, exist_ok=True)
    if os.path.exists(ELD_CACHE):
        return pd.read_pickle(ELD_CACHE)

    if not os.path.exists(ELD_TXT):
        if not os.path.exists(ELD_ZIP):
            print(f"Downloading ELD dataset from {ELD_URL} ...", flush=True)
            urllib.request.urlretrieve(ELD_URL, ELD_ZIP)
        print(f"Extracting {ELD_ZIP} ...", flush=True)
        with zipfile.ZipFile(ELD_ZIP, "r") as zf:
            zf.extractall(ELD_DIR)

    print("Resampling LD2011_2014.txt to completed hourly bins (label='right', closed='right') ...", flush=True)
    raw = pd.read_csv(ELD_TXT, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)
    H = raw.loc["2012-01-01":"2014-12-31 23:45"].astype("float32").resample("1h", label="right", closed="right").mean()
    H.to_pickle(ELD_CACHE)
    return H


def evaluate_virgin_client(client: str, series: pd.Series, fcfg: dict):
    fr = pd.DataFrame({"load": series.astype(float)})
    for nm, val, per in [
        ("hour", fr.index.hour, 24.0),
        ("dow", fr.index.dayofweek, 7.0),
        ("doy", fr.index.dayofyear, 365.25),
    ]:
        fr[f"{nm}_sin"] = np.sin(2.0 * np.pi * val / per)
        fr[f"{nm}_cos"] = np.cos(2.0 * np.pi * val / per)

    ds = et.make_custom_dataset(
        key=client,
        name=f"ELD Virgin {client}",
        frame=fr,
        target_col="load",
        unit="kW",
        step_min=60,
        max_W=48,
        block_len=24,
        bounds=et.SPLITS_DEFAULT,
        scale_mode="log1p",
        verbose=False,
    )

    xinfo = fcfg["xinfo"]
    W = int(xinfo["W"])
    fs = str(xinfo["feature_set"])
    views = et.get_views(ds, W=W, H=1, feature_set=fs)

    # Split summary
    split_rows = []
    for s in ("train", "val", "cal", "test"):
        v = views[s]
        yt = v["y_raw"]
        pv = v["prev_raw"]
        pk = yt > ds["q95"]
        on = pk & (pv <= ds["q95"])
        split_rows.append(
            {
                "client": client,
                "split": s,
                "N": len(yt),
                "q95_train": ds["q95"],
                "peaks": int(pk.sum()),
                "peak_rate": float(pk.mean()),
                "onsets": int(on.sum()),
            }
        )

    # Frozen XGBoost forecaster
    reg = xgb.XGBRegressor(
        n_estimators=800,
        max_depth=int(xinfo["cfg"]["max_depth"]),
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.3,
        min_child_weight=5,
        tree_method="hist",
        early_stopping_rounds=40,
        n_jobs=et.NJOBS,
        random_state=42,
    )
    reg.fit(views["train"]["X_tab"], views["train"]["y_model"], eval_set=[(views["val"]["X_tab"], views["val"]["y_model"])], verbose=False)
    yhat = {s: et.to_unit(ds, reg.predict(views[s]["X_tab"])) for s in ("val", "cal", "test")}

    # Persistence & XGBoost MAE on test
    yt = views["test"]["y_raw"]
    pv = views["test"]["prev_raw"]
    pers_m = et.evaluate_predictions(yt, pv, ds["q95"], prev_y=pv)
    xgb_m = et.evaluate_predictions(yt, yhat["test"], ds["q95"], prev_y=pv)

    # Frozen risk classifier (same spec as B: Set C, unweighted, calibrated on val using frozen cal_mode)
    y_tr_bin = (views["train"]["y_raw"] > ds["q95"]).astype(int)
    y_va_bin = (views["val"]["y_raw"] > ds["q95"]).astype(int)
    clf = xgb.XGBClassifier(
        n_estimators=800,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.3,
        min_child_weight=5,
        scale_pos_weight=1.0,
        tree_method="hist",
        early_stopping_rounds=40,
        eval_metric="logloss",
        n_jobs=et.NJOBS,
        random_state=42,
    )
    clf.fit(views["train"]["X_tab"], y_tr_bin, eval_set=[(views["val"]["X_tab"], y_va_bin)], verbose=False)
    pr_raw = {s: clf.predict_proba(views[s]["X_tab"])[:, 1] for s in ("val", "cal", "test")}

    cal_mode = fcfg["cal_mode"]
    if cal_mode == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip").fit(pr_raw["val"], y_va_bin)
        pr = {s: np.clip(iso.predict(pr_raw[s]), 0.0, 1.0) for s in ("val", "cal", "test")}
    elif cal_mode == "platt":
        eps = 1e-6
        lf = np.log(np.clip(pr_raw["val"], eps, 1 - eps) / (1 - np.clip(pr_raw["val"], eps, 1 - eps)))[:, None]
        lr = LogisticRegression(C=1.0).fit(lf, y_va_bin)
        pr = {
            s: np.clip(
                lr.predict_proba(np.log(np.clip(pr_raw[s], eps, 1 - eps) / (1 - np.clip(pr_raw[s], eps, 1 - eps)))[:, None])[:, 1],
                0.0,
                1.0,
            )
            for s in ("val", "cal", "test")
        }
    else:
        pr = pr_raw

    risk_m = et.evaluate_risk(yt, pr["test"], ds["q95"])

    # Frozen CQR
    mq = xgb.XGBRegressor(
        n_estimators=800,
        max_depth=int(xinfo["cfg"]["max_depth"]),
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.3,
        min_child_weight=5,
        tree_method="hist",
        early_stopping_rounds=40,
        objective="reg:quantileerror",
        quantile_alpha=np.array([0.05, 0.5, 0.95]),
        n_jobs=et.NJOBS,
        random_state=42,
    )
    mq.fit(views["train"]["X_tab"], views["train"]["y_model"], eval_set=[(views["val"]["X_tab"], views["val"]["y_model"])], verbose=False)
    q_cal = mq.predict(views["cal"]["X_tab"])
    q_te = mq.predict(views["test"]["X_tab"])
    cqr_lo_c, cqr_hi_c = et.to_unit(ds, q_cal[:, 0]), et.to_unit(ds, q_cal[:, 2])
    cqr_lo_t, cqr_hi_t = et.to_unit(ds, q_te[:, 0]), et.to_unit(ds, q_te[:, 2])

    y_cal, yh_cal, pr_cal = views["cal"]["y_raw"], yhat["cal"], pr["cal"]
    yh_te, pr_te = yhat["test"], pr["test"]
    hr_cal = pd.to_datetime(views["cal"]["timestamps"]).hour.to_numpy()
    hr_te = pd.to_datetime(views["test"]["timestamps"]).hour.to_numpy()

    methods = {}
    methods["Split Conformal"] = e3.interval_split_conformal(y_cal, yh_cal, yh_te)
    methods["Hour-Conditional (Mondrian)"] = e3.interval_hour_mondrian(y_cal, yh_cal, hr_cal, yh_te, hr_te)
    qc = e3.conformal_q(np.maximum(cqr_lo_c - y_cal, y_cal - cqr_hi_c), e3.ALPHA)
    methods["CQR"] = (np.clip(cqr_lo_t - qc, 0.0, None), cqr_hi_t + qc, len(y_cal), 0.0)
    methods[f"ACI (gamma={fcfg['aci_gamma']})"] = e3.interval_aci(y_cal, yh_cal, yt, yh_te, fcfg["aci_gamma"])
    methods["PA-ACP (Risk Groups)"] = e3.interval_pa_acp_groups(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, fcfg["pa_acp_groups"]["n_bins"], fcfg["pa_acp_groups"]["asym_hi"]
    )
    lo_f, hi_f, ess_f, fb_f = e3.interval_pa_acp_continuous(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, fcfg["pa_acp_full"]["sigma"], fcfg["pa_acp_full"]["alpha_pos_min"]
    )
    methods["PA-ACP (Full: Cont + Asym)"] = (lo_f, hi_f, ess_f, fb_f)
    lo_r, hi_r, ess_r, fb_r = e3.interval_pa_acp_continuous(
        y_cal, yh_cal, pr_cal, yh_te, pr_te, fcfg["pa_acp_rank"]["sigma_u"], fcfg["pa_acp_rank"]["alpha_pos_min"], rank_space=True
    )
    methods["PA-ACP (Rank + Asym)"] = (lo_r, hi_r, ess_r, fb_r)

    lo_main, hi_main = (lo_r, hi_r) if fcfg["main_continuous_variant"] == "rank" else (lo_f, hi_f)
    lo_eq, hi_eq = e3.match_split_conformal_width(y_cal, yh_cal, yh_te, float((hi_main - lo_main).mean()))
    methods["Split Conformal (Equal Width)"] = (lo_eq, hi_eq, len(y_cal), 0.0)
    methods["Oracle (Non-deployable Diagnostic)"] = e3.interval_oracle(y_cal, yh_cal, yt, yh_te, ds["q95"])

    # Export shared CSV for Zahira's verification script
    out_csv = os.path.join(et.RES_V2, f"exp5_virgin_{client}_preds.csv")
    lo_cal_na = np.full(len(y_cal), np.nan)
    hi_cal_na = np.full(len(y_cal), np.nan)
    et.export_predictions_csv(
        out_csv,
        timestamps=np.concatenate([views[s]["timestamps"].to_numpy() for s in ("cal", "test")]),
        splits=(["cal"] * len(y_cal)) + (["test"] * len(yt)),
        y_true=np.concatenate([y_cal, yt]),
        y_pred=np.concatenate([yh_cal, yh_te]),
        q95=ds["q95"],
        prev_y=np.concatenate([views["cal"]["prev_raw"], pv]),
        p_risk=np.concatenate([pr_cal, pr_te]),
        lo=np.concatenate([lo_cal_na, lo_main]),
        hi=np.concatenate([hi_cal_na, hi_main]),
    )

    res_rows = []
    print(
        f"\n--- Virgin Client {client} (mean={yt.mean():.2f} kW, Pers MAE={pers_m['MAE']:.3f}, "
        f"XGB MAE={xgb_m['MAE']:.3f}, gain={100*(1-xgb_m['MAE']/pers_m['MAE']):+.1f}%, "
        f"Risk PR-AUC={risk_m['PR_AUC']:.3f}) ---"
    )
    for mname, (lo, hi, ess, fb) in methods.items():
        m = e3.evaluate_intervals(yt, lo, hi, ds["q95"], pv, ds["block_len"], ess, fb, with_ci=True)
        res_rows.append(
            {
                "client": client,
                "pers_MAE": pers_m["MAE"],
                "xgb_MAE": xgb_m["MAE"],
                "xgb_MAE_non_peak": xgb_m["MAE_non_peak"],
                "xgb_MAE_peak": xgb_m["MAE_peak"],
                "risk_PR_AUC": risk_m["PR_AUC"],
                "risk_Brier": risk_m["Brier"],
                "method": mname,
                **m,
            }
        )
        print(
            f"  [{client}] {mname:36s} cov_all={m['cov_all']:.3f} cov_peak={m['cov_peak']:.3f} "
            f"width={m['width_all']:.2f} winkler={m['winkler_all']:.2f}"
        )
    return split_rows, res_rows


def main():
    frozen_all = json.load(open(FROZEN_JSON))
    fcfg = frozen_all["B"]

    H = load_eld_hourly()
    zero_day = (H.resample("1D").max() <= 0).sum()
    complete = sorted([c for c in H.columns if zero_day[c] == 0 and c not in CONSULTED_CLIENTS])
    rng = np.random.default_rng(2026)
    virgin_clients = sorted(rng.choice(complete, 3, replace=False).tolist())
    print(f"Eligible unseen ELD clients (excluding exp11's 6): {len(complete)} -> Drawn virgin clients: {virgin_clients}")

    all_splits, all_res = [], []
    for cl in virgin_clients:
        sr, rr = evaluate_virgin_client(cl, H[cl], fcfg)
        all_splits.extend(sr)
        all_res.extend(rr)

    pd.DataFrame(all_splits).to_csv(SPLIT_OUT, index=False)
    pd.DataFrame(all_res).to_csv(RES_OUT, index=False)
    print(f"\n[DONE] Saved {SPLIT_OUT} and {RES_OUT}")


if __name__ == "__main__":
    main()

