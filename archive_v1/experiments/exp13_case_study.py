"""Exp 13 (points 30, 31, 35): case study of the largest jump of the test period of A (27 May, ~50 -> 580 Wh) and a
systematic test of precursors: can any input variable announce a sudden rise (> 100 Wh / 1 kW in one step)?
For every variable, AUC of its change over the last 10 / 30 min (A) or 1 / 3 h (B) to separate the steps followed by a
sudden rise from the other steps (AUC 0.5 = no information). Also the error of XGBoost around the peak hours.
Usage: python exp13_case_study.py A|B
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import xgboost as xgb
from sklearn.metrics import roc_auc_score

KEY = sys.argv[1]
ds = et.make_dataset(KEY, verbose=True)
meta = json.load(open(os.path.join(et.MODELS_DIR, f"{KEY}_metadata.json")))
W = meta["models"]["XGBoost"]["W"]
m = xgb.XGBRegressor(); m.load_model(os.path.join(os.path.dirname(et.MODELS_DIR), meta["models"]["XGBoost"]["file"]))
w = et.get_windows(ds, W); rows = w["test"][2]; Xt = et.tabular(ds, w["test"][0])
pred = et.to_unit(ds, m.predict(Xt)); y = ds["y_raw"][rows]; prev = ds["y_raw"][rows - 1]
frame = ds["frame"]; idx = ds["index"]

# 1) the largest under-prediction of a sudden rise, with its context and SHAP decomposition
rise = (y - prev) > ds["change_thr"]
i = int(np.argmax(np.where(rise, y - pred, -np.inf))); j = rows[i]
ctx = frame.iloc[j - 6:j + 2].copy(); ctx["XGBoost forecast"] = np.nan; ctx.iloc[6, ctx.columns.get_loc("XGBoost forecast")] = pred[i]
ctx.to_csv(os.path.join(et.RES, f"exp13_case_context_{KEY}.csv"))
cols, groups = et.tab_groups(ds, W)
sh = m.get_booster().predict(xgb.DMatrix(Xt[[i]]), pred_contribs=True)[0]
shap = pd.DataFrame({"feature": cols + ["bias"], "group": list(groups) + ["bias"], "SHAP": sh}).sort_values("SHAP", key=np.abs, ascending=False)
shap.head(15).to_csv(os.path.join(et.RES, f"exp13_case_shap_{KEY}.csv"), index=False)
print(f"[{KEY}] case: {idx[j]}  previous={prev[i]:.3f}  actual={y[i]:.3f}  forecast={pred[i]:.3f}")
print(ctx.round(2).T.to_string())

# 2) precursors: AUC of the recent change of each variable for 'the next step is a sudden rise'
all_rows = np.arange(W + 6, ds["n"]); all_rows = all_rows[ds["ok"][all_rows] & ds["ok"][all_rows - 1]]
yr = ds["y_raw"]; label = (yr[all_rows] - yr[all_rows - 1]) > ds["change_thr"]
lags = (1, 3) if KEY == "A" else (1, 3)
res = []
for f in [c for c in frame.columns if not c.startswith(("hour_", "dow_", "doy_"))]:
    v = frame[f].to_numpy(float)
    for L in lags:
        d = v[all_rows - 1] - v[all_rows - 1 - L]          # change known at the time of the forecast (before the step)
        auc = roc_auc_score(label, d); res.append({"variable": f, "change over (steps)": L, "AUC": auc, "|AUC-0.5|": abs(auc - .5)})
    res.append({"variable": f, "change over (steps)": 0, "AUC": roc_auc_score(label, v[all_rows - 1]), "|AUC-0.5|": abs(roc_auc_score(label, v[all_rows - 1]) - .5)})
hr = pd.Series(idx[all_rows].hour); auc_h = roc_auc_score(label, -np.abs(((hr - hr[label].median() + 12) % 24) - 12))
res.append({"variable": "hour of day (distance to the median hour of the rises)", "change over (steps)": 0, "AUC": auc_h, "|AUC-0.5|": abs(auc_h - .5)})
pr = pd.DataFrame(res).sort_values("|AUC-0.5|", ascending=False)
pr.to_csv(os.path.join(et.RES, f"exp13_precursors_{KEY}.csv"), index=False)
print(f"[{KEY}] {label.sum()} sudden rises out of {len(label)} steps ({label.mean():.1%}); strongest precursors:")
print(pr.head(8).round(3).to_string(index=False))
# AUC of the XGBoost forecast itself (forecast rise) for the test rises
auc_model = roc_auc_score(rise, pred - prev)
print(f"[{KEY}] AUC of the forecast rise (XGBoost forecast - last value) on the test set: {auc_model:.3f}")

# 3) error around the busy hours, decomposed into bias and spread
t = idx[rows]
by = pd.DataFrame({"hour": t.hour, "err": pred - y, "abs": np.abs(pred - y), "y": y, "rise": rise})
hh = by.groupby("hour").agg(MAE=("abs", "mean"), bias=("err", "mean"), mean_actual=("y", "mean"), share_sudden=("rise", "mean"))
hh.to_csv(os.path.join(et.RES, f"exp13_hour_profile_{KEY}.csv"))
json.dump({"case_time": str(idx[j]), "previous": float(prev[i]), "actual": float(y[i]), "forecast": float(pred[i]),
           "auc_forecast_rise": float(auc_model), "n_rises": int(label.sum()), "share_rises": float(label.mean())},
          open(os.path.join(et.RES, f"exp13_case_{KEY}.json"), "w"), indent=2)
print("done")
