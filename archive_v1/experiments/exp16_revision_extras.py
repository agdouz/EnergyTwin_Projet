"""Exp 16 (revision, remarks 10 and 19):
 (a) seasonal-naive baselines at one step: previous day and previous week (same time one day / one week earlier), test MAE.
 (b) adaptive conformal inference (Gibbs and Candes, NeurIPS 2021) on the XGBoost residuals: the miscoverage level is updated
     online, alpha_{t+1} = alpha_t + gamma * (alpha - err_t), and the interval is the (1 - alpha_t) empirical quantile of the
     validation (calibration) scores, on the scaled log1p target as in exp9. Reports coverage overall and on peaks, mean width and
     the Winkler score; gamma = 0.005 (value suggested by the authors) and 0.02.
Usage: python exp16_revision_extras.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et

KEY = sys.argv[1]; ALPHA = 0.10
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=False)
W, P = cfg["XGBoost"]["W"], cfg["XGBoost"]["params"]; w = et.get_windows(ds, W)
rows_te = w["test"][2]; yt = ds["y_raw"][rows_te]
per_day = 1440 // ds["step_min"]
out = []
pers = float(np.mean(np.abs(yt - ds["y_raw"][rows_te - 1])))
for name, lag in (("previous day", per_day), ("previous week", 7 * per_day)):
    mae = float(np.mean(np.abs(yt - ds["y_raw"][rows_te - lag])))
    out.append({"dataset": KEY, "item": f"baseline {name}", "lag steps": lag, "MAE": mae, "gain vs persistence": 1 - mae / pers})
    print(out[-1], flush=True)

X = {s: et.tabular(ds, w[s][0]) for s in ("train", "val", "test")}; Z = {s: w[s][1] for s in X}
m, _, _ = et.fit_tab("XGBoost", P, 42, X["train"], Z["train"], X["val"], Z["val"])
zv, zt = m.predict(X["val"]), m.predict(X["test"])
cal = np.sort(np.abs(Z["val"] - zv)); n = len(cal)
def quantile(a):                       # (1 - a) conformal quantile of the calibration scores
    if a <= 0: return np.inf
    if a >= 1: return 0.0
    return float(cal[min(n - 1, int(np.ceil((n + 1) * (1 - a))) - 1)])
peaks = yt > ds["thr"]
for gamma in (0.0, 0.005, 0.02):       # gamma = 0: plain split conformal
    a_t, lo, hi, errs = ALPHA, np.empty(len(zt)), np.empty(len(zt)), np.empty(len(zt), bool)
    for t in range(len(zt)):
        q = quantile(a_t); lo[t], hi[t] = zt[t] - q, zt[t] + q
        errs[t] = abs(Z["test"][t] - zt[t]) > q
        a_t = a_t + gamma * (ALPHA - errs[t])
    lo_u, hi_u = et.to_unit(ds, lo), et.to_unit(ds, np.where(np.isinf(hi), 50, hi))
    cov = (yt >= lo_u) & (yt <= hi_u)
    wink = (hi_u - lo_u) + (2 / ALPHA) * ((lo_u - yt) * (yt < lo_u) + (yt - hi_u) * (yt > hi_u))
    out.append({"dataset": KEY, "item": f"ACI gamma={gamma}", "coverage": cov.mean(), "coverage peaks": cov[peaks].mean(),
                "mean width": (hi_u - lo_u).mean(), "Winkler": wink.mean()})
    print(out[-1], flush=True)
pd.DataFrame(out).to_csv(os.path.join(et.RES, f"exp16_revision_extras_{KEY}.csv"), index=False)
print("done")
