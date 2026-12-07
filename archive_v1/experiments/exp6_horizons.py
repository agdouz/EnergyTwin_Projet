"""Exp 6 (point 10): forecasting horizons. A: 1, 3, 6 steps (10, 30, 60 min); B: 1, 3, 6, 24 steps (h).
Same frozen configurations as the main notebook, models retrained for each horizon (direct strategy).
Baselines: persistence (y_t) and seasonal naive (same time the previous day). XGBoost 3 seeds, deep models seed 42.
Usage: python exp6_horizons.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
HS = [1, 3, 6] if KEY == "A" else [1, 3, 6, 24]
day = 144 if KEY == "A" else 24
rows = []
for H in HS:
    ref = et.get_windows(ds, max(cfg[m]["W"] for m in cfg), H)["test"][2]
    yt = ds["y_raw"][ref]
    def add(model, pred, seed=0):
        r = et.reg_metrics(yt, pred); reg = et.regime_masks(ds, ref)
        rows.append({"dataset": KEY, "horizon_steps": H, "horizon": f"{H * ds['step_min']} min", "model": model, "seed": seed, **r,
                     "MAE peaks": np.abs(pred - yt)[reg["peaks"]].mean()})
        print(f"[{KEY}] H={H} {model:18s} seed={seed} MAE={r['MAE']:.4f} R2={r['R2']:.3f}", flush=True)
    add("Persistence", ds["y_raw"][ref - H]); add("Seasonal naive (D-1)", ds["y_raw"][ref - day])
    for name in ["Ridge", "XGBoost", "LSTM", "LSTM + Attention"]:
        W, p = cfg[name]["W"], cfg[name]["params"]; w = et.get_windows(ds, W, H)
        sel = np.isin(w["test"][2], ref); assert sel.sum() == len(ref)
        seeds = [0] if name == "Ridge" else (et.SEEDS[:3] if name == "XGBoost" else [42])
        for seed in seeds:
            if name in ("Ridge", "XGBoost"):
                Xtr, Xva, Xte = (et.tabular(ds, w[s][0]) for s in ("train", "val", "test"))
                m, _, _ = et.fit_tab(name, p, seed, Xtr, w["train"][1], Xva, w["val"][1]); pt = m.predict(Xte)
            else:
                m, _, _ = et.fit_nn("lstm" if name == "LSTM" else "att_add", seed, w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                                    units=p["units"], lr=p["lr"])
                pt = et.nn_predict(m, w["test"][0]); keras.backend.clear_session()
            add(name, et.to_unit(ds, pt)[sel], seed)
    pd.DataFrame(rows).to_csv(os.path.join(et.RES, f"exp6_horizons_{KEY}.csv"), index=False)
print("done")
