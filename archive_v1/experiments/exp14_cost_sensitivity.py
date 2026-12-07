"""Exp 14 (revision, remark 17): sensitivity of the asymmetric-cost alert rule to the cost ratio.
XGBoost regression score (same model as exp8, seed 42, main split). The decision threshold is tuned on validation for the
cost  ratio * missed + 1 * false alarm, ratio in {1, 2, 5, 10, 20}, for the P90 and P95 exceedance levels.
Reports precision, recall, F1, share of episodes anticipated / late / missed, and the number of false alarms per true alert.
Usage: python exp14_cost_sensitivity.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=False)
Wx, Px = cfg["XGBoost"]["W"], cfg["XGBoost"]["params"]; wx = et.get_windows(ds, Wx)
X = {s: et.tabular(ds, wx[s][0]) for s in ("train", "val", "test")}
R = {s: wx[s][2] for s in X}; Y = {s: ds["y_raw"][R[s]] for s in X}
xr, _, _ = et.fit_tab("XGBoost", Px, 42, X["train"], wx["train"][1], X["val"], wx["val"][1])
sv, st = (et.to_unit(ds, xr.predict(X[s])) for s in ("val", "test"))


def episodes(actual, alert):
    ant = late = miss = 0
    i, n = 0, len(actual)
    while i < n:
        if actual[i]:
            j = i
            while j + 1 < n and actual[j + 1]:
                j += 1
            hit = np.where(alert[i:j + 1])[0]
            if len(hit) == 0: miss += 1
            elif hit[0] == 0: ant += 1
            else: late += 1
            i = j + 1
        else:
            i += 1
    tot = max(ant + late + miss, 1)
    return ant / tot, late / tot, miss / tot, ant + late + miss


def tune(score, actual, ratio):
    cand = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 400)))
    best, bv = cand[0], -np.inf
    for t in cand:
        pa = score > t; fp = (pa & ~actual).sum(); fn = (~pa & actual).sum()
        v = -(ratio * fn + fp)
        if v > bv: best, bv = t, v
    return float(best)


rows = []
for level, q in (("P90", 90), ("P95", 95)):
    thr = float(np.percentile(Y["val"], q)); av, at = Y["val"] > thr, Y["test"] > thr
    for ratio in (1, 2, 5, 10, 20):
        t = tune(sv, av, ratio); pa = st > t
        tp = (pa & at).sum(); fp = (pa & ~at).sum(); fn = (~pa & at).sum()
        P, Rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        an, la, mi, nep = episodes(at, pa)
        rows.append({"dataset": KEY, "level": level, "cost ratio (missed : false)": ratio, "precision": P, "recall": Rc,
                     "F1": 2 * P * Rc / max(P + Rc, 1e-9), "anticipated": an, "late": la, "missed": mi, "episodes": nep,
                     "false alarms per true alert": fp / max(tp, 1), "alerts": int(pa.sum())})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(et.RES, f"exp14_cost_sensitivity_{KEY}.csv"), index=False)
print("done")
