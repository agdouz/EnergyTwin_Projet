"""Exp 4 (points 19, 20): wider random search on validation (seed 42), main split.
XGBoost: 30 configurations (depth, learning rate, min_child_weight, subsample, colsample, L1 / L2 regularisation, window).
LSTM: 10 (A) / 6 (B) and LSTM + attention: 6 (A) / 4 (B) configurations (layers, units, dropout, batch size, learning rate, window).
Every learning curve is saved. The best configuration of each model is then evaluated once on test.
Usage: python exp4_random_search.py A|B
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
ds = et.make_dataset(KEY, verbose=True)
WINDOWS = [36, 72, 144, 288] if KEY == "A" else [12, 24, 48, 72]
rng = np.random.default_rng(2026)
def sample_xgb():
    return {"W": int(rng.choice(WINDOWS)), "max_depth": int(rng.integers(3, 11)), "learning_rate": float(np.exp(rng.uniform(np.log(.01), np.log(.3)))),
            "min_child_weight": int(rng.choice([1, 3, 5, 10])), "subsample": float(rng.uniform(.6, 1)), "colsample_bytree": float(rng.uniform(.3, 1)),
            "reg_lambda": float(np.exp(rng.uniform(np.log(.1), np.log(10)))), "reg_alpha": float(rng.choice([0, .1, 1]))}
def sample_nn():
    return {"W": int(rng.choice(WINDOWS)), "n_layers": int(rng.choice([1, 2])), "units": int(rng.choice([32, 64, 128])),
            "dropout": float(rng.choice([0, .1, .2, .3])), "batch": int(rng.choice([64, 128, 256])),
            "lr": float(np.exp(rng.uniform(np.log(3e-4), np.log(1e-2))))}
PLAN = [("XGBoost", sample_xgb) for _ in range(30)] + [("LSTM", sample_nn) for _ in range(10 if KEY == "A" else 6)] + [("LSTM + Attention", sample_nn) for _ in range(6 if KEY == "A" else 4)]
plan = [(n, f()) for n, f in PLAN]
log, hists, best = [], [], {}
for i, (name, p) in enumerate(plan):
    W = p["W"]; w = et.get_windows(ds, W); yv = ds["y_raw"][w["val"][2]]
    if name == "XGBoost":
        q = {k: v for k, v in p.items() if k != "W"}
        Xtr, Xva = et.tabular(ds, w["train"][0]), et.tabular(ds, w["val"][0])
        m, h, tt = et.fit_tab("XGBoost", {}, 42, Xtr, w["train"][1], Xva, w["val"][1], **q)
        pv = et.to_unit(ds, m.predict(Xva)); n_it = m.best_iteration + 1
    else:
        kind = "lstm" if name == "LSTM" else "att_add"
        m, h, tt = et.fit_nn(kind, 42, w["train"][0], w["train"][1], w["val"][0], w["val"][1], batch=p["batch"],
                             units=p["units"], lr=p["lr"], dropout=p["dropout"], n_layers=p["n_layers"])
        pv = et.to_unit(ds, et.nn_predict(m, w["val"][0])); n_it = int(np.argmin(h["val_loss"])) + 1
    vm = et.reg_metrics(yv, pv)["MAE"]
    log.append({"dataset": KEY, "model": name, "trial": i, **p, "val_MAE": vm, "best_iter": n_it, "train_s": tt})
    hists.append({"model": name, "trial": i, "params": p, "loss": list(map(float, h["loss"])), "val_loss": list(map(float, h["val_loss"]))})
    print(f"[{KEY}] {i:2d} {name:16s} {p} val MAE={vm:.4f} ({tt:.0f}s)", flush=True)
    if name not in best or vm < best[name][0]:
        Xte = w["test"][0] if name != "XGBoost" else et.tabular(ds, w["test"][0])
        pt = et.to_unit(ds, m.predict(Xte) if name == "XGBoost" else et.nn_predict(m, Xte))
        best[name] = (vm, p, et.reg_metrics(ds["y_raw"][w["test"][2]], pt))
    if name != "XGBoost":
        keras.backend.clear_session()
    pd.DataFrame(log).to_csv(os.path.join(et.RES, f"exp4_log_{KEY}.csv"), index=False)
    json.dump(hists, open(os.path.join(et.RES, f"exp4_histories_{KEY}.json"), "w"))
et.save_json({k: {"val_MAE": v[0], "params": v[1], **{f"test_{a}": b for a, b in v[2].items()}} for k, v in best.items()}, f"exp4_best_{KEY}.json")
print("done")
