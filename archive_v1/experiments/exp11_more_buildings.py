"""Exp 11 (point 47): generalisation to other buildings. UCI ElectricityLoadDiagrams20112014 (370 Portuguese clients,
15-min kW), resampled to 1 h, 2012-01-01 -> 2014-12-31. 6 clients drawn at random (seed 0) among those with a complete
series. Same pipeline as dataset B (70/15/15 split, log1p, scaler on train, calendar features) and the configurations
selected on B, transferred without re-tuning. Inputs: past consumption + calendar (no other variable in this dataset).
Usage: python exp11_more_buildings.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

PATH = os.path.join(et.ROOT, "data", "eld", "LD2011_2014.txt")
cache = os.path.join(et.ROOT, "data", "eld", "eld_hourly.pkl")
if os.path.exists(cache):
    H = pd.read_pickle(cache)
else:
    raw = pd.read_csv(PATH, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)
    H = raw.loc["2012-01-01":"2014-12-31 23:45"].astype("float32").resample("1h").mean()   # kW (mean of the four 15-min values)
    H.to_pickle(cache)
zero_day = (H.resample("1D").max() <= 0).sum()
complete = [c for c in H.columns if zero_day[c] == 0]
rng = np.random.default_rng(0)
clients = sorted(rng.choice(complete, 6, replace=False).tolist())
print(f"{len(complete)} clients with a complete series; drawn: {clients}")
cfgB = et.load_main_configs()["B"]
rows = []
for c in clients:
    fr = pd.DataFrame({"load": H[c].astype(float)})
    for nm, v, per in [("hour", fr.index.hour, 24), ("dow", fr.index.dayofweek, 7), ("doy", fr.index.dayofyear, 365.25)]:
        fr[f"{nm}_sin"] = np.sin(2 * np.pi * v / per); fr[f"{nm}_cos"] = np.cos(2 * np.pi * v / per)
    et.SPEC["E"] = dict(name=f"ELD {c}", target="load", unit="kW", step_min=60, change_thr=np.inf)
    ds = et.make_dataset("E", fr, None)
    ref = et.get_windows(ds, 72)["test"][2]; yt = ds["y_raw"][ref]
    pers = et.reg_metrics(yt, ds["y_raw"][ref - 1])["MAE"]
    def add(model, pred):
        r = et.reg_metrics(yt, pred)
        rows.append({"client": c, "mean load (kW)": yt.mean(), "model": model, **r, "skill vs persistence": 1 - r["MAE"] / pers})
        print(f"{c} {model:18s} MAE={r['MAE']:.3f} skill={rows[-1]['skill vs persistence']:.3f}", flush=True)
    add("Persistence", ds["y_raw"][ref - 1]); add("Seasonal naive (D-1)", ds["y_raw"][ref - 24])
    for name in ["Ridge", "Random Forest", "XGBoost", "LSTM", "LSTM + Attention"]:
        W, p = cfgB[name]["W"], cfgB[name]["params"]; w = et.get_windows(ds, W); assert (w["test"][2] == ref).all()
        if name in ("LSTM", "LSTM + Attention"):
            m, _, _ = et.fit_nn("lstm" if name == "LSTM" else "att_add", 42, w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                                units=p["units"], lr=p["lr"])
            pt = et.nn_predict(m, w["test"][0]); keras.backend.clear_session()
        else:
            Xtr, Xva, Xte = (et.tabular(ds, w[s][0]) for s in ("train", "val", "test"))
            m, _, _ = et.fit_tab(name, p, 42, Xtr, w["train"][1], Xva, w["val"][1]); pt = m.predict(Xte)
        add(name, et.to_unit(ds, pt))
    pd.DataFrame(rows).to_csv(os.path.join(et.RES, "exp11_more_buildings.csv"), index=False)
print("done")
