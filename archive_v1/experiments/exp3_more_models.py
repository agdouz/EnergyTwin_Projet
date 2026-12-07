"""Exp 3 (points 17, 18): GRU, CNN-LSTM, TCN, Transformer, N-BEATS, LightGBM, CatBoost, same pipeline, main split. Deep models: one configuration, 3 seeds (CPU budget).
LightGBM / CatBoost: grid of 4 configurations on validation (seed 42), then 5 seeds. Deep models use the LSTMs' window, boosting models the XGBoost window.
Usage: python exp3_more_models.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
W_nn, W_tab = cfg["LSTM"]["W"], cfg["XGBoost"]["W"]
# deep models: one configuration (CPU budget), 3 seeds; boosting: grid of 4 on validation, 5 seeds
GRID = {"GRU": ("gru", [dict(units=64)]), "CNN-LSTM": ("cnn_lstm", [dict(units=64)]), "TCN": ("tcn", [dict(units=32)]),
        "Transformer": ("transformer", [dict(units=32)]), "N-BEATS": ("nbeats", [dict(units=32)]),
        "LightGBM": (None, [dict(num_leaves=l, learning_rate=r) for l in (15, 63) for r in (0.03, 0.1)]),
        "CatBoost": (None, [dict(depth=d, learning_rate=r) for d in (4, 8) for r in (0.03, 0.1)])}
out_npz = os.path.join(et.RES, f"exp3_preds_{KEY}.npz")
store = {}
log = []
for name, (kind, grid) in GRID.items():
    W = W_nn if kind else W_tab
    w = et.get_windows(ds, W)
    Xs = {s: (w[s][0] if kind else et.tabular(ds, w[s][0])) for s in ("train", "val", "test")}
    yv = ds["y_raw"][w["val"][2]]; yt = ds["y_raw"][w["test"][2]]
    store["rows_test"] = w["test"][2]
    def run(p, seed):
        if kind:
            m, h, tt = et.fit_nn(kind, seed, Xs["train"], w["train"][1], Xs["val"], w["val"][1], lr=1e-3, **p)
            pv, pt, n = et.nn_predict(m, Xs["val"]), et.nn_predict(m, Xs["test"]), m.count_params()
            keras.backend.clear_session()
        else:
            m, h, tt = et.fit_tab(name, p, seed, Xs["train"], w["train"][1], Xs["val"], w["val"][1])
            pv, pt, n = m.predict(Xs["val"]), m.predict(Xs["test"]), None
        return et.to_unit(ds, pv), et.to_unit(ds, pt), tt, n
    res = []
    for p in grid:
        pv, pt, tt, n = run(p, 42)
        res.append((et.reg_metrics(yv, pv)["MAE"], p, pv, pt, tt, n))
        print(f"[{KEY}] {name:12s} {p} val MAE={res[-1][0]:.4f} ({tt:.0f}s)", flush=True)
        log.append({"dataset": KEY, "model": name, "W": W, "config": str(p), "seed": 42, "stage": "grid", "val_MAE": res[-1][0],
                    "test_MAE": et.reg_metrics(yt, pt)["MAE"], "train_s": tt, "params": n})
    best = min(res, key=lambda r: r[0])
    for seed in (et.SEEDS[:3] if kind else et.SEEDS):
        if seed == 42:
            vm, p, pv, pt, tt, n = best
        else:
            pv, pt, tt, n = run(best[1], seed); vm = et.reg_metrics(yv, pv)["MAE"]
        store[f"{name}|{seed}"] = pt; store[f"{name}|{seed}|val"] = pv
        r = et.reg_metrics(yt, pt)
        log.append({"dataset": KEY, "model": name, "W": W, "config": str(best[1]), "seed": seed, "stage": "seeds", "val_MAE": vm,
                    "test_MAE": r["MAE"], "test_RMSE": r["RMSE"], "test_R2": r["R2"], "train_s": tt, "params": n})
        print(f"[{KEY}] {name:12s} {best[1]} seed={seed} test MAE={r['MAE']:.4f}", flush=True)
    np.savez_compressed(out_npz, **store)
    pd.DataFrame(log).to_csv(os.path.join(et.RES, f"exp3_log_{KEY}.csv"), index=False)
print("done")
