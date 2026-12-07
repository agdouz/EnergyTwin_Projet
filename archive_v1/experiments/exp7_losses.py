"""Exp 7 (points 32, 33, 40): loss functions and peak-oriented training, main split.
XGBoost (3 seeds) and LSTM (A: 3 seeds, B: 2 seeds) trained with: MSE on log (notebook), MAE, Huber, quantile 0.9,
MSE on the raw scale (no log), MSE weighted x5 on the peaks of the training period, asymmetric loss (under-prediction x3).
Usage: python exp7_losses.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
a, b = ds["splits"]["train"]; p95_tr = np.percentile(ds["y_raw"][a:b][ds["ok"][a:b]], 95)
mu_raw, sd_raw = ds["y_raw"][a:b][ds["ok"][a:b]].mean(), ds["y_raw"][a:b][ds["ok"][a:b]].std()

def asym_obj(y_true, y_pred):            # XGBoost custom objective: squared error, under-prediction weighted x3
    r = y_pred - y_true; wgt = np.where(r < 0, 3.0, 1.0)
    return wgt * r, wgt

def asym_loss(y_true, y_pred):
    r = y_pred - y_true
    return keras.ops.mean(keras.ops.where(r < 0, 3.0, 1.0) * keras.ops.square(r), axis=-1)

VARIANTS = ["MSE on log (notebook)", "MAE", "Huber", "Quantile 0.9", "MSE raw scale (no log)", "Weighted MSE (peaks x5)", "Asymmetric (under x3)"]
rows = []
def evaluate(model, variant, seed, pt, w):
    rt = w["test"][2]; yt = ds["y_raw"][rt]; reg = et.regime_masks(ds, rt); prev = ds["y_raw"][rt - 1]
    al = et.alert_metrics(yt > ds["thr"], pt, ds["thr"], prev > ds["thr"])
    rows.append({"dataset": KEY, "model": model, "loss": variant, "seed": seed, **et.reg_metrics(yt, pt),
                 "MAE peaks": np.abs(pt - yt)[reg["peaks"]].mean(), "bias peaks": (pt - yt)[reg["peaks"]].mean(),
                 "MAE sudden": np.abs(pt - yt)[reg["sudden"]].mean(), "MAE low": np.abs(pt - yt)[reg["low"]].mean(),
                 **{f"alert {k}": v for k, v in al.items() if k in ("precision", "recall", "F1", "recall onset")}})
    print(f"[{KEY}] {model:8s} {variant:28s} seed={seed} MAE={rows[-1]['MAE']:.4f} peaks={rows[-1]['MAE peaks']:.3f} recall={al['recall']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(et.RES, f"exp7_losses_{KEY}.csv"), index=False)

# ---- XGBoost
W, P = cfg["XGBoost"]["W"], cfg["XGBoost"]["params"]; w = et.get_windows(ds, W)
X = {s: et.tabular(ds, w[s][0]) for s in ("train", "val", "test")}
yraw = {s: ds["y_raw"][w[s][2]] for s in X}
for variant in VARIANTS:
    for seed in et.SEEDS[:3]:
        ytr, yva, extra, sw, back = w["train"][1], w["val"][1], {}, None, (lambda z: et.to_unit(ds, z))
        if variant == "MAE": extra = {"objective": "reg:absoluteerror"}
        if variant == "Huber": extra = {"objective": "reg:pseudohubererror", "huber_slope": 0.5}
        if variant == "Quantile 0.9": extra = {"objective": "reg:quantileerror", "quantile_alpha": 0.9}
        if variant == "Asymmetric (under x3)": extra = {"objective": asym_obj, "eval_metric": "rmse"}
        if variant == "Weighted MSE (peaks x5)": sw = np.where(yraw["train"] > p95_tr, 5.0, 1.0)
        if variant == "MSE raw scale (no log)":
            ytr, yva = (yraw["train"] - mu_raw) / sd_raw, (yraw["val"] - mu_raw) / sd_raw
            back = lambda z: np.clip(np.asarray(z) * sd_raw + mu_raw, 0, None)
        m, _, _ = et.fit_tab("XGBoost", P, seed, X["train"], ytr, X["val"], yva, sample_weight=sw, **extra)
        evaluate("XGBoost", variant, seed, back(m.predict(X["test"])), w)

# ---- LSTM
W, P = cfg["LSTM"]["W"], cfg["LSTM"]["params"]; w = et.get_windows(ds, W)
yraw = {s: ds["y_raw"][w[s][2]] for s in ("train", "val", "test")}
for variant in VARIANTS:
    for seed in (et.SEEDS[:3] if KEY == "A" else et.SEEDS[:2]):
        ytr, yva, loss, sw, back = w["train"][1], w["val"][1], "mse", None, (lambda z: et.to_unit(ds, z))
        if variant == "MAE": loss = "mae"
        if variant == "Huber": loss = keras.losses.Huber(delta=0.5)
        if variant == "Quantile 0.9":
            loss = lambda yt_, yp_: keras.ops.mean(keras.ops.maximum(0.9 * (yt_ - yp_), -0.1 * (yt_ - yp_)), axis=-1)
        if variant == "Asymmetric (under x3)": loss = asym_loss
        if variant == "Weighted MSE (peaks x5)": sw = np.where(yraw["train"] > p95_tr, 5.0, 1.0)
        if variant == "MSE raw scale (no log)":
            ytr, yva = (yraw["train"] - mu_raw) / sd_raw, (yraw["val"] - mu_raw) / sd_raw
            back = lambda z: np.clip(np.asarray(z) * sd_raw + mu_raw, 0, None)
        m, _, _ = et.fit_nn("lstm", seed, w["train"][0], ytr, w["val"][0], yva, sample_weight=sw, units=P["units"], lr=P["lr"], loss=loss)
        evaluate("LSTM", variant, seed, back(et.nn_predict(m, w["test"][0])), w)
        keras.backend.clear_session()
print("done")
