"""Exp 8 (points 36-43): alert strategies, main split.
Thresholds P90 / P95 / P99 of the validation period. Strategies: persistence; regression (XGBoost, LSTM) with the
threshold applied to the forecast; regression with a decision threshold tuned on validation (best F1, or recall >= 0.5);
direct classifier (XGBoost, class weights) with p > 0.5, tuned F1, or minimum asymmetric cost (missed = 5, false = 1).
Metrics: precision, recall, F1, ROC-AUC, PR-AUC, recall on onsets / continuations, episodes anticipated / late / missed.
B also: seasonal (monthly) threshold.
Usage: python exp8_alerts.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import xgboost as xgb
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
Wx, Px = cfg["XGBoost"]["W"], cfg["XGBoost"]["params"]; wx = et.get_windows(ds, Wx)
X = {s: et.tabular(ds, wx[s][0]) for s in ("train", "val", "test")}
R = {s: wx[s][2] for s in X}; Y = {s: ds["y_raw"][R[s]] for s in X}; PREV = {s: ds["y_raw"][R[s] - 1] for s in X}
xr, _, _ = et.fit_tab("XGBoost", Px, 42, X["train"], wx["train"][1], X["val"], wx["val"][1])
REG = {"XGBoost": {s: et.to_unit(ds, xr.predict(X[s])) for s in ("val", "test")}}
Wl, Pl = cfg["LSTM"]["W"], cfg["LSTM"]["params"]; wl = et.get_windows(ds, Wl)
ml, _, _ = et.fit_nn("lstm", 42, wl["train"][0], wl["train"][1], wl["val"][0], wl["val"][1], units=Pl["units"], lr=Pl["lr"])
REG["LSTM"] = {s: et.to_unit(ds, et.nn_predict(ml, wl[s][0])) for s in ("val", "test")}
keras.backend.clear_session()
REG["Persistence"] = {s: PREV[s] for s in ("val", "test")}

def episodes(actual, alert):
    """Peak episodes = runs of consecutive exceedances. anticipated: alert on the first step of the episode
    (issued one step before it starts); late: first alert later in the episode; missed: no alert."""
    out = {"anticipated": 0, "late": 0, "missed": 0, "delay": []}
    i, n = 0, len(actual)
    while i < n:
        if actual[i]:
            j = i
            while j + 1 < n and actual[j + 1]: j += 1
            hit = np.where(alert[i:j + 1])[0]
            if len(hit) == 0: out["missed"] += 1
            elif hit[0] == 0: out["anticipated"] += 1; out["delay"].append(0)
            else: out["late"] += 1; out["delay"].append(int(hit[0]))
            i = j + 1
        else:
            i += 1
    n_ep = out["anticipated"] + out["late"] + out["missed"]
    return {"episodes": n_ep, "anticipated %": out["anticipated"] / max(n_ep, 1), "late %": out["late"] / max(n_ep, 1),
            "missed %": out["missed"] / max(n_ep, 1), "mean delay (steps) if detected": np.mean(out["delay"]) if out["delay"] else np.nan}

def tune(score_val, actual_val, mode):
    cand = np.unique(np.quantile(score_val, np.linspace(0.5, 0.999, 400)))
    best, best_v = cand[0], -np.inf
    for t in cand:
        pa = score_val > t; tp = (pa & actual_val).sum(); fp = (pa & ~actual_val).sum(); fn = (~pa & actual_val).sum()
        if mode == "f1": v = 2 * tp / max(2 * tp + fp + fn, 1)
        elif mode == "recall50": v = (tp / max(tp + fp, 1)) if tp / max(tp + fn, 1) >= 0.5 else -np.inf
        else: v = -(5 * fn + fp)
        if v > best_v: best, best_v = t, v
    return float(best)

rows = []
def record(level, thr, strategy, score_te, t, actual_te, extra=""):
    pa = score_te > t
    m = et.alert_metrics(actual_te, score_te, t, PREV["test"] > thr)
    rows.append({"dataset": KEY, "level": level, "threshold": thr, "strategy": strategy, "decision threshold": t, "note": extra,
                 "test exceedance rate": actual_te.mean(), **m, **episodes(actual_te, pa)})
    print(f"[{KEY}] {level} {strategy:45s} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['F1']:.2f} onset={m.get('recall onset', 0):.2f}", flush=True)

va = Y["val"]
for level, q in [("P90", 90), ("P95", 95), ("P99", 99)]:
    thr = float(np.percentile(va, q))
    act = {s: Y[s] > thr for s in X}
    for name in ["Persistence", "XGBoost", "LSTM"]:
        sv, st = REG[name]["val"], REG[name]["test"]
        record(level, thr, f"{name} regression, forecast > threshold", st, thr, act["test"])
        if name != "Persistence":
            record(level, thr, f"{name} regression, tuned for best F1 on val", st, tune(sv, act["val"], "f1"), act["test"])
            record(level, thr, f"{name} regression, tuned for recall >= 0.5 on val", st, tune(sv, act["val"], "recall50"), act["test"])
            record(level, thr, f"{name} regression, min cost (miss=5, false=1)", st, tune(sv, act["val"], "cost"), act["test"])
    ytr = act["train"].astype(int); spw = (1 - ytr.mean()) / max(ytr.mean(), 1e-6)
    clf = xgb.XGBClassifier(n_estimators=2000, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, tree_method="hist",
                            early_stopping_rounds=50, eval_metric="logloss", n_jobs=et.NJOBS, random_state=42, scale_pos_weight=spw,
                            max_depth=Px["max_depth"], learning_rate=Px["learning_rate"])
    clf.fit(X["train"], ytr, eval_set=[(X["val"], act["val"].astype(int))], verbose=False)
    pv, pt = clf.predict_proba(X["val"])[:, 1], clf.predict_proba(X["test"])[:, 1]
    record(level, thr, "XGBoost classifier, p > 0.5 (class weights)", pt, 0.5, act["test"])
    record(level, thr, "XGBoost classifier, tuned for best F1 on val", pt, tune(pv, act["val"], "f1"), act["test"])
    record(level, thr, "XGBoost classifier, tuned for recall >= 0.5 on val", pt, tune(pv, act["val"], "recall50"), act["test"])
    record(level, thr, "XGBoost classifier, min cost (miss=5, false=1)", pt, tune(pv, act["val"], "cost"), act["test"])
pd.DataFrame(rows).to_csv(os.path.join(et.RES, f"exp8_alerts_{KEY}.csv"), index=False)

# Seasonal threshold (point 43): P95 of the training period for each calendar month
if KEY == "B":
    a, b = ds["splits"]["train"]; idx = ds["index"]
    tr = pd.Series(ds["y_raw"][a:b], index=idx[a:b])[ds["ok"][a:b]]
    thr_m = tr.groupby(tr.index.month).quantile(.95)
    glob = float(np.percentile(tr, 95))
    rates = []
    for s, (lo, hi) in ds["splits"].items():
        yy = pd.Series(ds["y_raw"][lo:hi], index=idx[lo:hi])[ds["ok"][lo:hi]]
        rates.append({"split": s, "share > P95 val (2.9 kW)": (yy > ds["thr"]).mean(), "share > P95 train (global)": (yy > glob).mean(),
                      "share > monthly P95 of train": (yy > yy.index.month.map(thr_m).to_numpy()).mean()})
    pd.DataFrame(rates).to_csv(os.path.join(et.RES, "exp8_seasonal_threshold_rates_B.csv"), index=False)
    thr_te = pd.Index(idx[R["test"]].month).map(thr_m).to_numpy(); thr_va = pd.Index(idx[R["val"]].month).map(thr_m).to_numpy()
    act_te, act_va = Y["test"] > thr_te, Y["val"] > thr_va
    srows = []
    for name in ["Persistence", "XGBoost", "LSTM"]:
        for mode, t_off in [("forecast > monthly threshold", 0.0)]:
            st = REG[name]["test"] - thr_te
            m = et.alert_metrics(act_te, st, 0.0, PREV["test"] > thr_te)
            srows.append({"model": name, "rule": mode, "test exceedance rate": act_te.mean(), **m, **episodes(act_te, st > 0)})
        if name != "Persistence":
            t = tune(REG[name]["val"] - thr_va, act_va, "f1"); st = REG[name]["test"] - thr_te
            m = et.alert_metrics(act_te, st, t, PREV["test"] > thr_te)
            srows.append({"model": name, "rule": "monthly threshold, margin tuned for F1 on val", "test exceedance rate": act_te.mean(), **m, **episodes(act_te, st > t)})
    pd.DataFrame(srows).to_csv(os.path.join(et.RES, "exp8_seasonal_threshold_alerts_B.csv"), index=False)
    print(pd.DataFrame(rates)); print(pd.DataFrame(srows)[["model", "rule", "precision", "recall", "F1"]])
print("done")
