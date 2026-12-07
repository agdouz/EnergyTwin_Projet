"""Exp 1 (points 7, 15, 22, 23, 24, 25): walk-forward validation x 5 seeds with the configurations frozen in the main notebook.
Folds: 'main' = the 70/15/15 split of the notebook; WF1..WF4 = expanding training window, validation 10 %, test 10 %,
test blocks covering the last 40 % of each series without overlap. Seeds: 5 for every model on the main split and
for RF / XGBoost on every fold; 3 for the two LSTMs on the walk-forward folds (CPU budget). Saves every prediction for the statistical analysis.
Usage: python exp1_walkforward.py A|B
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et

KEY = sys.argv[1]
FOLDS = {"main": (0.70, 0.85, 1.00), "WF1": (0.50, 0.60, 0.70), "WF2": (0.60, 0.70, 0.80),
         "WF3": (0.70, 0.80, 0.90), "WF4": (0.80, 0.90, 1.00)}
cfg = et.load_main_configs()[KEY]
frame, ok = (et.load_A(), None) if KEY == "A" else et.load_B()
NN = {"LSTM": "lstm", "LSTM + Attention": "att_add"}
out_npz = os.path.join(et.RES, f"exp1_preds_{KEY}.npz")
store = dict(np.load(out_npz, allow_pickle=True)) if os.path.exists(out_npz) else {}
log = []
for fold, bounds in FOLDS.items():
    ds = et.make_dataset(KEY, frame, ok, bounds=bounds, verbose=True)
    rows_te = et.get_windows(ds, cfg["XGBoost"]["W"])["test"][2]; rows_va = et.get_windows(ds, cfg["XGBoost"]["W"])["val"][2]
    store[f"{fold}|rows_test"] = rows_te; store[f"{fold}|rows_val"] = rows_va
    store[f"{fold}|thr"] = np.array(ds["thr"]); store[f"{fold}|q_low"] = np.array(ds["q_low"])
    store[f"{fold}|Persistence|0|test"] = ds["y_raw"][rows_te - 1]; store[f"{fold}|Persistence|0|val"] = ds["y_raw"][rows_va - 1]
    for name in ["Ridge", "Random Forest", "XGBoost", "LSTM", "LSTM + Attention"]:
        W, p = cfg[name]["W"], cfg[name]["params"]
        w = et.get_windows(ds, W)
        assert (w["test"][2] == rows_te).all() and (w["val"][2] == rows_va).all()
        # 5 seeds everywhere, except the two LSTMs on the 4 walk-forward folds (3 seeds, CPU budget)
        seeds = [0] if name == "Ridge" else (et.SEEDS[:3] if name in NN and fold != "main" else et.SEEDS)
        for seed in seeds:
            k = f"{fold}|{name}|{seed}|test"
            if k in store:
                continue
            if name in NN:
                m, hist, tt = et.fit_nn(NN[name], seed, w["train"][0], w["train"][1], w["val"][0], w["val"][1],
                                        units=p["units"], lr=p["lr"])
                pv, pt = et.nn_predict(m, w["val"][0]), et.nn_predict(m, w["test"][0]); n_it = len(hist["loss"])
            else:
                Xtr, Xva, Xte = (et.tabular(ds, w[s][0]) for s in ("train", "val", "test"))
                m, hist, tt = et.fit_tab(name, p, seed, Xtr, w["train"][1], Xva, w["val"][1])
                pv, pt = m.predict(Xva), m.predict(Xte); n_it = len(hist["loss"]) if hist else None
            store[k] = et.to_unit(ds, pt); store[f"{fold}|{name}|{seed}|val"] = et.to_unit(ds, pv)
            mae = et.reg_metrics(ds["y_raw"][rows_te], store[k])["MAE"]
            log.append({"dataset": KEY, "fold": fold, "model": name, "seed": seed, "test_MAE": mae, "train_s": tt, "iters": n_it})
            print(f"[{KEY}] {fold} {name:16s} seed={seed:5d} test MAE={mae:.4f} ({tt:.0f}s)", flush=True)
            np.savez_compressed(out_npz, **store)
        if name in NN:
            import keras; keras.backend.clear_session()
    store[f"{fold}|y_test"] = ds["y_raw"][rows_te]; store[f"{fold}|y_val"] = ds["y_raw"][rows_va]
    store[f"{fold}|prev_test"] = ds["y_raw"][rows_te - 1]
    store[f"{fold}|time_test"] = ds["index"][rows_te].astype("int64").to_numpy()
    np.savez_compressed(out_npz, **store)
logf = os.path.join(et.RES, f"exp1_log_{KEY}.csv")
pd.DataFrame(log).to_csv(logf, mode="a", header=not os.path.exists(logf), index=False)
print("done")
