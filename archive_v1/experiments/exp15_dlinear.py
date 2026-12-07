"""Exp 15 (revision, remark 14): DLinear baseline (Zeng et al., AAAI 2023) on the same windows, main split, 5 seeds.
DLinear = a moving-average decomposition of the target window into trend and remainder, one linear map for each, summed.
Univariate (target channel only), predicting log(1+y) standardised, same window as the LSTM. Kernel 25 steps for A (W = 72)
and 5 steps for B (W = 12, a 25-step kernel would exceed the window).
Usage: python exp15_dlinear.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=False)
W = cfg["LSTM"]["W"]; w = et.get_windows(ds, W)
iy = ds["idx_y"]; k = 25 if W >= 48 else 5


def decompose(Xw):
    x = Xw[:, :, iy].astype("float32")
    pad = (k - 1) // 2
    xp = np.concatenate([np.repeat(x[:, :1], pad, 1), x, np.repeat(x[:, -1:], pad, 1)], 1)
    trend = np.stack([xp[:, i:i + W] for i in range(k)], 0).mean(0)
    return np.concatenate([trend, x - trend], 1)


F = {s: decompose(w[s][0]) for s in ("train", "val", "test")}
y_val = ds["y_raw"][w["val"][2]]; y_te = ds["y_raw"][w["test"][2]]
rows = []
for seed in et.SEEDS:
    et.set_seed(seed)
    m = keras.Sequential([keras.layers.Input((2 * W,)), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    m.fit(F["train"], w["train"][1], validation_data=(F["val"], w["val"][1]), epochs=40, batch_size=128, callbacks=cbs, verbose=0)
    pv = et.to_unit(ds, m.predict(F["val"], verbose=0).ravel()); pt = et.to_unit(ds, m.predict(F["test"], verbose=0).ravel())
    r = et.reg_metrics(y_te, pt)
    rows.append({"dataset": KEY, "seed": seed, "W": W, "kernel": k, "params": m.count_params(),
                 "val_MAE": et.reg_metrics(y_val, pv)["MAE"], **{f"test_{a}": b for a, b in r.items()}})
    print(rows[-1], flush=True)
    keras.backend.clear_session()
pd.DataFrame(rows).to_csv(os.path.join(et.RES, f"exp15_dlinear_{KEY}.csv"), index=False)
print("done")
