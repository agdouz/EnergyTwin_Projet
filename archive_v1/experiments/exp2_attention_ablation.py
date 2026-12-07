"""Exp 2 (points 12, 13, 14, 15, 16, 22): ablation of the attention mechanism, 5 seeds, main split, same window,
same units / learning rate (those selected for 'LSTM + Attention' in the main notebook). 5 seeds for the 4 core
variants (LSTM, param-matched LSTM, additive attention with / without the last state), 3 for the others.
Variants: LSTM (same units), LSTM with as many parameters as the attention model, additive attention (notebook model),
additive attention without the last hidden state (context only), multiplicative attention, multi-head attention, GRU.
Usage: python exp2_attention_ablation.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import keras

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]
ds = et.make_dataset(KEY, verbose=True)
W = cfg["LSTM + Attention"]["W"]; u = cfg["LSTM + Attention"]["params"]["units"]; lr = cfg["LSTM + Attention"]["params"]["lr"]
w = et.get_windows(ds, W); F = w["train"][0].shape[2]
n_att = et.build_nn("att_add", W, F, units=u).count_params()
u_match = min(range(8, 257), key=lambda k: abs(et.build_nn("lstm", W, F, units=k).count_params() - n_att))
keras.backend.clear_session()
VARIANTS = {"LSTM": ("lstm", u), "LSTM (param-matched)": ("lstm", u_match), "GRU": ("gru", u),
            "Additive attention + last state (notebook)": ("att_add", u), "Additive attention, context only": ("att_add_ctx", u),
            "Multiplicative attention + last state": ("att_mul", u), "Multi-head attention (4 heads) + last state": ("att_mha", u)}
print(f"[{KEY}] W={W}, units={u}, lr={lr}; additive-attention params={n_att}, param-matched LSTM units={u_match}")

out_npz = os.path.join(et.RES, f"exp2_preds_{KEY}.npz")
store = dict(np.load(out_npz, allow_pickle=True)) if os.path.exists(out_npz) else {}
rows_te = w["test"][2]; y = ds["y_raw"][rows_te]; store["rows_test"] = rows_te; store["y_test"] = y
log = []
CORE = {"LSTM", "LSTM (param-matched)", "Additive attention + last state (notebook)", "Additive attention, context only"}
for vname, (kind, units) in VARIANTS.items():
    for seed in (et.SEEDS if vname in CORE else et.SEEDS[:3]):      # 5 seeds for the core variants, 3 for the others
        k = f"{vname}|{seed}"
        m, hist, tt = et.fit_nn(kind, seed, w["train"][0], w["train"][1], w["val"][0], w["val"][1], units=units, lr=lr)
        pv, pt = et.to_unit(ds, et.nn_predict(m, w["val"][0])), et.to_unit(ds, et.nn_predict(m, w["test"][0]))
        store[k] = pt; store[k + "|val"] = pv
        if m.attn_model is not None:
            store[k + "|alpha"] = m.attn_model.predict(w["test"][0], batch_size=1024, verbose=0).astype("float32")
        r = et.reg_metrics(y, pt)
        log.append({"dataset": KEY, "variant": vname, "kind": kind, "units": units, "params": m.count_params(), "seed": seed,
                    "val_MAE": et.reg_metrics(ds["y_raw"][w["val"][2]], pv)["MAE"], **{f"test_{a}": b for a, b in r.items()},
                    "epochs": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"])) + 1, "train_s": tt})
        print(f"[{KEY}] {vname:45s} seed={seed:5d} params={m.count_params():6d} val={log[-1]['val_MAE']:.4f} test={r['MAE']:.4f} ({tt:.0f}s)", flush=True)
        np.savez_compressed(out_npz, **store)
        pd.DataFrame(log).to_csv(os.path.join(et.RES, f"exp2_log_{KEY}.csv"), index=False)
        keras.backend.clear_session()
print("done")
