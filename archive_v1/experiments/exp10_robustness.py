"""Exp 10 (point 46): robustness of XGBoost and LSTM (seed 42, main split) to degraded inputs on the test set:
measurement noise, missing values (carried forward), failed sensor groups (replaced by the training mean),
and a change of behaviour (all consumption x 1.2 or x 0.8, inputs and targets).
Usage: python exp10_robustness.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
iy = ds["idx_y"]; F = ds["features"]
GROUPS = ({"room sensors": [f for f in F if f[:2] in ("T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9", "RH") and f not in ("RH_6", "RH_out")],
           "weather": et.WEATHER_A + ["T6", "RH_6"], "lights": ["lights"]} if KEY == "A" else
          {"sub-meters": [f for f in F if f.startswith("Sub_")], "voltage / reactive": ["Voltage", "Global_reactive_power"]})
rng = np.random.default_rng(0)

def perturb(Xw, kind):
    X = Xw.copy()
    exo = [i for i in range(X.shape[2]) if i != iy and not F[i].startswith(("hour_", "dow_", "doy_"))]
    if kind.startswith("noise exo"):
        s = float(kind.split("=")[1]); X[:, :, exo] += rng.normal(0, s, X[:, :, exo].shape)
    elif kind.startswith("noise all"):
        s = float(kind.split("=")[1]); cols = exo + [iy]; X[:, :, cols] += rng.normal(0, s, X[:, :, cols].shape)
    elif kind.startswith("missing"):
        frac = float(kind.split("=")[1]); miss = rng.random(X.shape[:2]) < frac; miss[:, 0] = False
        for t in range(1, X.shape[1]):
            X[miss[:, t], t, :] = X[miss[:, t], t - 1, :]
    elif kind.startswith("failed"):
        g = kind.split(": ")[1]; cols = [F.index(f) for f in GROUPS[g]]; X[:, :, cols] = 0.0
    elif kind.startswith("consumption x"):
        k = float(kind.split("x")[1]); yraw = np.expm1(X[:, :, iy] * ds["y_std"] + ds["y_mean"])
        X[:, :, iy] = (np.log1p(k * yraw) - ds["y_mean"]) / ds["y_std"]
    return X

KINDS = ["clean", "noise exo sd=0.1", "noise exo sd=0.3", "noise all sd=0.1", "missing frac=0.1", "missing frac=0.3"] + \
        [f"failed: {g}" for g in GROUPS] + ["consumption x1.2", "consumption x0.8"]
rows = []
for name in ["XGBoost", "LSTM"]:
    W, p = cfg[name]["W"], cfg[name]["params"]; w = et.get_windows(ds, W)
    if name == "XGBoost":
        m, _, _ = et.fit_tab("XGBoost", p, 42, et.tabular(ds, w["train"][0]), w["train"][1], et.tabular(ds, w["val"][0]), w["val"][1])
        pred = lambda Xw: et.to_unit(ds, m.predict(et.tabular(ds, Xw)))
    else:
        m, _, _ = et.fit_nn("lstm", 42, w["train"][0], w["train"][1], w["val"][0], w["val"][1], units=p["units"], lr=p["lr"])
        pred = lambda Xw: et.to_unit(ds, et.nn_predict(m, Xw))
    yt = ds["y_raw"][w["test"][2]]
    for kind in KINDS:
        k = float(kind.split("x")[1]) if kind.startswith("consumption") else 1.0
        pt = pred(perturb(w["test"][0], kind) if kind != "clean" else w["test"][0])
        rows.append({"dataset": KEY, "model": name, "perturbation": kind, **et.reg_metrics(k * yt, pt)})
        print(f"[{KEY}] {name:8s} {kind:28s} MAE={rows[-1]['MAE']:.4f}", flush=True)
    keras.backend.clear_session()
res = pd.DataFrame(rows)
res["MAE vs clean"] = res["MAE"] / res.groupby("model")["MAE"].transform("first") - 1
res.to_csv(os.path.join(et.RES, f"exp10_robustness_{KEY}.csv"), index=False)
print("done")
