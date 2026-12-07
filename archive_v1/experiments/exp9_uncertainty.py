"""Exp 9 (points 44, 45): 90 % prediction intervals, main split.
Methods: XGBoost quantile regression (5 % / 95 %); split conformal on the XGBoost residuals (log scale, calibrated on
validation); conformal by hour of day (Mondrian); conformalised quantile regression (CQR); ensemble of the 5 seeds
(LSTM and XGBoost, mean +- 1.645 sd). Needs exp1 (5-seed predictions of the main split).
Saves the conformal quantiles used by the inference service in models/<key>_conformal.json.
Usage: python exp9_uncertainty.py A|B
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

KEY = sys.argv[1]
ALPHA = 0.10
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
W, P = cfg["XGBoost"]["W"], cfg["XGBoost"]["params"]; w = et.get_windows(ds, W)
X = {s: et.tabular(ds, w[s][0]) for s in ("train", "val", "test")}
Y = {s: ds["y_raw"][w[s][2]] for s in X}; Z = {s: w[s][1] for s in X}
hours = {s: ds["index"][w[s][2]].hour.to_numpy() for s in X}

def cq(scores, a=ALPHA):
    n = len(scores); return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - a)) / n)))

m, _, _ = et.fit_tab("XGBoost", P, 42, X["train"], Z["train"], X["val"], Z["val"])
zv, zt = m.predict(X["val"]), m.predict(X["test"])
q = cq(np.abs(Z["val"] - zv))
INT = {"Split conformal (XGBoost, log scale)": (et.to_unit(ds, zt - q), et.to_unit(ds, zt + q))}
qh = {int(h): cq(np.abs(Z["val"] - zv)[hours["val"] == h]) for h in range(24)}
qt = np.array([qh[h] for h in hours["test"]])
INT["Conformal by hour of day (Mondrian)"] = (et.to_unit(ds, zt - qt), et.to_unit(ds, zt + qt))
mq, _, _ = et.fit_tab("XGBoost", P, 42, X["train"], Z["train"], X["val"], Z["val"],
                      objective="reg:quantileerror", quantile_alpha=np.array([ALPHA / 2, 0.5, 1 - ALPHA / 2]))
Qv, Qt = mq.predict(X["val"]), mq.predict(X["test"])
INT["Quantile regression (XGBoost 5 % / 95 %)"] = (et.to_unit(ds, Qt[:, 0]), et.to_unit(ds, Qt[:, 2]))
e = np.maximum(Qv[:, 0] - Z["val"], Z["val"] - Qv[:, 2]); qc = cq(e)
INT["Conformalised quantile regression (CQR)"] = (et.to_unit(ds, Qt[:, 0] - qc), et.to_unit(ds, Qt[:, 2] + qc))
pre = np.load(os.path.join(et.RES, f"exp1_preds_{KEY}.npz"), allow_pickle=True)
assert (pre["main|rows_test"] == w["test"][2]).all()
for name in ["XGBoost", "LSTM"]:
    P5 = np.stack([pre[f"main|{name}|{s}|test"] for s in et.SEEDS]); mu, sd = P5.mean(0), P5.std(0, ddof=1)
    INT[f"Ensemble of 5 seeds ({name}), mean +- 1.645 sd"] = (np.clip(mu - 1.645 * sd, 0, None), mu + 1.645 * sd)

yt = Y["test"]; peaks = yt > ds["thr"]; low = yt <= ds["q_low"]
rows = []
for k, (lo, hi) in INT.items():
    cov = (yt >= lo) & (yt <= hi)
    winkler = (hi - lo) + (2 / ALPHA) * ((lo - yt) * (yt < lo) + (yt - hi) * (yt > hi))
    rows.append({"dataset": KEY, "method": k, "coverage (target 90 %)": cov.mean(), "mean width": (hi - lo).mean(), "median width": np.median(hi - lo),
                 "coverage peaks": cov[peaks].mean(), "coverage low": cov[low].mean(), "interval score (Winkler)": winkler.mean()})
res = pd.DataFrame(rows); res.to_csv(os.path.join(et.RES, f"exp9_intervals_{KEY}.csv"), index=False); print(res.round(3))

ts = ds["index"][w["test"][2]]; sl = slice(0, 2 * 1440 // ds["step_min"])
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(ts[sl], yt[sl], c="black", lw=1.3, label="actual"); ax.plot(ts[sl], et.to_unit(ds, zt)[sl], c="tab:purple", lw=1, label="XGBoost")
for k, c in [("Conformal by hour of day (Mondrian)", "tab:blue"), ("Conformalised quantile regression (CQR)", "tab:orange")]:
    ax.fill_between(ts[sl], INT[k][0][sl], INT[k][1][sl], alpha=.25, color=c, label=k)
ax.axhline(ds["thr"], ls="--", c="red", lw=.8, label="alert threshold"); ax.set_ylabel(ds["unit"]); ax.legend(fontsize=7, ncol=2)
ax.set_title(f"[{KEY}] 90 % prediction intervals, first 2 days of the test period")
plt.tight_layout(); plt.savefig(os.path.join(et.FIG, f"exp9_intervals_{KEY}.png"), dpi=150)
os.makedirs(et.MODELS_DIR, exist_ok=True)
json.dump({"alpha": ALPHA, "space": "scaled log1p target", "global_q": q, "by_hour_q": qh}, open(os.path.join(et.MODELS_DIR, f"{KEY}_conformal.json"), "w"), indent=2)
print("done")
