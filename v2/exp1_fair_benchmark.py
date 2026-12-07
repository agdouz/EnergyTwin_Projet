"""EnergyTwin v2 - Exp 1 (§2.1 Controlled ML/DL Comparison):
- Common window generator across feature sets A (target only), B (raw multivariate),
  and C (B + 8 causal summary stats for both tabular ML/MLP and a dense RNN branch).
- Windows: 12 h and 24 h, aligned to identical target timestamps.
- Reference baselines: Persistence, Seasonal Daily, Seasonal Weekly, DLinear.
- 7 compared model families (Ridge, Random Forest, XGBoost, LightGBM, MLP, LSTM, GRU)
  with comparable 2-candidate validation budget, saved incrementally to results_v2/exp1_fair_benchmark.csv.
- 3-seed confirmation on the best (window_h, feature_set, cfg) per model family,
  with moving-block bootstrap 95% CI and Diebold-Mariano tests, saved to results_v2/exp1_multiseed_best.csv.
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
import keras
from keras import layers

import core_v2 as et

WINDOWS_H = [12, 24]
FEATURE_SETS = ["A", "B", "C"]
MODEL_FAMILIES = ["Ridge", "Random Forest", "XGBoost", "LightGBM", "MLP", "LSTM", "GRU"]

BENCH_CSV = os.path.join(et.RES_V2, "exp1_fair_benchmark.csv")
MULTI_CSV = os.path.join(et.RES_V2, "exp1_multiseed_best.csv")


def build_dlinear(W: int, kernel: int, lr: float = 1e-3):
    inp = keras.Input((2 * W,))
    out = layers.Dense(1)(inp)
    m = keras.Model(inp, out, name="DLinear")
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return m


def decompose_dlinear(X_seq: np.ndarray, idx_y: int, kernel: int) -> np.ndarray:
    x = X_seq[:, :, idx_y].astype(np.float32)
    W = x.shape[1]
    pad = (kernel - 1) // 2
    xp = np.concatenate(
        [np.repeat(x[:, :1], pad, axis=1), x, np.repeat(x[:, -1:], pad, axis=1)],
        axis=1,
    )
    trend = np.stack([xp[:, i : i + W] for i in range(kernel)], axis=0).mean(axis=0)
    return np.concatenate([trend, x - trend], axis=1).astype(np.float32)


def build_nn_model(kind: str, view_tr: dict, units: int, lr: float = 1e-3, dropout: float = 0.2):
    if kind == "MLP":
        inp = keras.Input((view_tr["X_tab"].shape[1],))
        x = layers.Dense(units, activation="relu")(inp)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(1)(x)
        m = keras.Model(inp, out, name="MLP")
    else:
        W, F = view_tr["X_seq"].shape[1], view_tr["X_seq"].shape[2]
        inp_seq = keras.Input((W, F), name="seq")
        R = layers.LSTM if kind == "LSTM" else layers.GRU
        h = R(units)(inp_seq)
        if view_tr["X_stats"] is not None:
            inp_st = keras.Input((view_tr["X_stats"].shape[1],), name="stats")
            st_branch = layers.Dense(16, activation="relu")(inp_st)
            feat = layers.Concatenate()([h, st_branch])
            inputs = [inp_seq, inp_st]
        else:
            feat = h
            inputs = inp_seq
        x = layers.Dropout(dropout)(feat)
        x = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(1)(x)
        m = keras.Model(inputs, out, name=kind)
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="mse")
    return m


def _nn_inputs(kind: str, view: dict):
    if kind == "MLP":
        return view["X_tab"]
    if view["X_stats"] is not None:
        return [view["X_seq"], view["X_stats"]]
    return view["X_seq"]


def fit_and_predict(model_name: str, cfg: dict, seed: int, ds: dict, views: dict):
    """Train one model candidate on views['train'], early-stop on views['val'], return (preds_dict, train_s)."""
    t0 = time.perf_counter()
    if model_name in ("Ridge", "Random Forest", "XGBoost", "LightGBM"):
        Xtr, ytr = views["train"]["X_tab"], views["train"]["y_model"]
        Xva, yva = views["val"]["X_tab"], views["val"]["y_model"]
        if model_name == "Ridge":
            m = Ridge(alpha=cfg["alpha"]).fit(Xtr, ytr)
        elif model_name == "Random Forest":
            m = RandomForestRegressor(
                n_estimators=150,
                max_depth=cfg["max_depth"],
                max_features="sqrt",
                min_samples_leaf=3,
                n_jobs=et.NJOBS,
                random_state=seed,
            ).fit(Xtr, ytr)
        elif model_name == "XGBoost":
            m = xgb.XGBRegressor(
                n_estimators=800,
                max_depth=cfg["max_depth"],
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.3,
                min_child_weight=5,
                tree_method="hist",
                early_stopping_rounds=40,
                n_jobs=et.NJOBS,
                random_state=seed,
            )
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            m = lgb.LGBMRegressor(
                n_estimators=800,
                num_leaves=cfg["num_leaves"],
                learning_rate=0.05,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.3,
                min_child_samples=20,
                n_jobs=et.NJOBS,
                random_state=seed,
                verbose=-1,
            )
            m.fit(
                Xtr,
                ytr,
                eval_set=[(Xva, yva)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
        train_s = time.perf_counter() - t0
        preds = {s: et.to_unit(ds, m.predict(views[s]["X_tab"])) for s in ("val", "cal", "test")}
        return preds, train_s

    # Neural models (DLinear, MLP, LSTM, GRU)
    et.set_seed(seed)
    if model_name == "DLinear":
        W = views["train"]["X_seq"].shape[1]
        kernel = cfg["kernel"]
        y_col = 0 if views["train"]["X_seq"].shape[2] == 1 else ds["idx_y"]
        Ftr = decompose_dlinear(views["train"]["X_seq"], y_col, kernel)
        Fva = decompose_dlinear(views["val"]["X_seq"], y_col, kernel)
        m = build_dlinear(W, kernel)
        cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
        m.fit(
            Ftr,
            views["train"]["y_model"],
            validation_data=(Fva, views["val"]["y_model"]),
            epochs=25,
            batch_size=256,
            callbacks=cbs,
            verbose=0,
        )
        train_s = time.perf_counter() - t0
        preds = {}
        for s in ("val", "cal", "test"):
            Fs = decompose_dlinear(views[s]["X_seq"], y_col, kernel)
            preds[s] = et.to_unit(ds, m.predict(Fs, batch_size=1024, verbose=0).ravel())
        keras.backend.clear_session()
        return preds, train_s

    m = build_nn_model(model_name, views["train"], units=cfg["units"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    m.fit(
        _nn_inputs(model_name, views["train"]),
        views["train"]["y_model"],
        validation_data=(_nn_inputs(model_name, views["val"]), views["val"]["y_model"]),
        epochs=25,
        batch_size=256,
        callbacks=cbs,
        verbose=0,
    )
    train_s = time.perf_counter() - t0
    preds = {
        s: et.to_unit(ds, m.predict(_nn_inputs(model_name, views[s]), batch_size=1024, verbose=0).ravel())
        for s in ("val", "cal", "test")
    }
    keras.backend.clear_session()
    return preds, train_s


def get_candidates(model_name: str):
    if model_name == "Ridge":
        return [{"alpha": 10.0}, {"alpha": 100.0}]
    if model_name == "Random Forest":
        return [{"max_depth": 10}, {"max_depth": 14}]
    if model_name == "XGBoost":
        return [{"max_depth": 4}, {"max_depth": 6}]
    if model_name == "LightGBM":
        return [{"num_leaves": 15}, {"num_leaves": 31}]
    if model_name == "MLP":
        return [{"units": 64}, {"units": 128}]
    if model_name in ("LSTM", "GRU"):
        return [{"units": 32}, {"units": 64}]
    raise ValueError(model_name)


def make_row(key: str, wh: int, W: int, fs: str, model_name: str, cfg: dict, seed: int, train_s: float, ds: dict, views: dict, preds: dict):
    mv = et.evaluate_predictions(views["val"]["y_raw"], preds["val"], ds["q95"], views["val"]["prev_raw"])
    mc = et.evaluate_predictions(views["cal"]["y_raw"], preds["cal"], ds["q95"], views["cal"]["prev_raw"])
    mt = et.evaluate_predictions(views["test"]["y_raw"], preds["test"], ds["q95"], views["test"]["prev_raw"])
    return {
        "dataset": key,
        "window_h": wh,
        "W": W,
        "feature_set": fs,
        "model": model_name,
        "best_cfg": json.dumps(cfg, sort_keys=True),
        "seed": seed,
        "train_time_s": round(train_s, 3),
        "val_MAE": mv["MAE"],
        "cal_MAE": mc["MAE"],
        "test_MAE": mt["MAE"],
        "test_RMSE": mt["RMSE"],
        "test_R2": mt["R2"],
        "test_MAE_non_peak": mt["MAE_non_peak"],
        "test_MAE_peak": mt["MAE_peak"],
        "test_bias_peak": mt["bias_peak"],
        "test_N": mt["N"],
        "test_N_peak": mt["N_peak"],
        "test_N_onset": mt["N_onset"],
        "test_onset_recall_raw": mt["onset_recall_raw"],
    }


def load_existing(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def run_controlled_grid():
    df_done = load_existing(BENCH_CSV)
    rows = df_done.to_dict("records") if not df_done.empty else []
    done_keys = set()
    if not df_done.empty:
        for _, r in df_done.iterrows():
            done_keys.add((r["dataset"], int(r["window_h"]), str(r["feature_set"]), str(r["model"])))

    datasets = {}
    for key in ("A", "B"):
        ds = et.make_dataset_v2(key, scale_mode="log1p", verbose=True)
        datasets[key] = ds
        sph = ds["steps_per_hour"]
        per_day = 1440 // ds["step_min"]

        for wh in WINDOWS_H:
            W = wh * sph
            # Reference baselines once per (dataset, window_h) using Set A views for exact alignment
            views_ref = et.get_views(ds, W=W, H=1, feature_set="A")
            base_preds = {}
            for bname, fn in [
                ("Persistence", lambda v: ds["y_raw"][v["rows"] - 1]),
                ("Seasonal Daily", lambda v: ds["y_raw"][v["rows"] - per_day]),
                ("Seasonal Weekly", lambda v: ds["y_raw"][v["rows"] - 7 * per_day]),
            ]:
                if (key, wh, "REF", bname) not in done_keys:
                    preds = {s: fn(views_ref[s]) for s in ("val", "cal", "test")}
                    rows.append(make_row(key, wh, W, "REF", bname, {}, 0, 0.0, ds, views_ref, preds))
                    pd.DataFrame(rows).to_csv(BENCH_CSV, index=False)
                    done_keys.add((key, wh, "REF", bname))
                    print(f"[{key}] W={wh:2d}h REF  {bname:16s} val={rows[-1]['val_MAE']:.4f} test={rows[-1]['test_MAE']:.4f}")

            if (key, wh, "A", "DLinear") not in done_keys:
                kernel = 25 if W >= 48 else 5
                cfg_dl = {"kernel": kernel}
                preds, ts = fit_and_predict("DLinear", cfg_dl, 42, ds, views_ref)
                rows.append(make_row(key, wh, W, "A", "DLinear", cfg_dl, 42, ts, ds, views_ref, preds))
                pd.DataFrame(rows).to_csv(BENCH_CSV, index=False)
                done_keys.add((key, wh, "A", "DLinear"))
                print(f"[{key}] W={wh:2d}h SetA DLinear          val={rows[-1]['val_MAE']:.4f} test={rows[-1]['test_MAE']:.4f} ({ts:.1f}s)")

            # 7 model families across A, B, C
            for fs in FEATURE_SETS:
                views = et.get_views(ds, W=W, H=1, feature_set=fs)
                for mname in MODEL_FAMILIES:
                    if (key, wh, fs, mname) in done_keys:
                        continue
                    best_val = np.inf
                    best_row = None
                    total_t = 0.0
                    for cfg in get_candidates(mname):
                        preds, ts = fit_and_predict(mname, cfg, 42, ds, views)
                        total_t += ts
                        val_mae = float(np.mean(np.abs(preds["val"] - views["val"]["y_raw"])))
                        if val_mae < best_val:
                            best_val = val_mae
                            best_row = make_row(key, wh, W, fs, mname, cfg, 42, total_t, ds, views, preds)
                    rows.append(best_row)
                    pd.DataFrame(rows).to_csv(BENCH_CSV, index=False)
                    done_keys.add((key, wh, fs, mname))
                    print(
                        f"[{key}] W={wh:2d}h Set{fs} {mname:15s} cfg={best_row['best_cfg']} "
                        f"val={best_row['val_MAE']:.4f} test={best_row['test_MAE']:.4f} "
                        f"peak={best_row['test_MAE_peak']:.3f} ({total_t:.1f}s)"
                    )
    return datasets, pd.DataFrame(rows)


def run_multiseed_confirmation(datasets: dict, bench_df: pd.DataFrame):
    print(f"\n{'='*72}\nRUNNING 3-SEED CONFIRMATION ON BEST CONFIG PER MODEL FAMILY\n{'='*72}")
    multi_rows = []
    for key in ("A", "B"):
        ds = datasets[key]
        sph = ds["steps_per_hour"]
        sub = bench_df[bench_df["dataset"] == key]

        # Persistence reference on test
        ref_v = et.get_views(ds, W=12 * sph, H=1, feature_set="A")
        yt_test = ref_v["test"]["y_raw"]
        pv_test = ref_v["test"]["prev_raw"]
        pers_err = np.abs(yt_test - ds["y_raw"][ref_v["test"]["rows"] - 1])

        model_test_preds = {}
        families_to_confirm = MODEL_FAMILIES + ["DLinear"]
        for mname in families_to_confirm:
            msub = sub[sub["model"] == mname]
            best_pick = msub.loc[msub["val_MAE"].idxmin()]
            wh = int(best_pick["window_h"])
            W = int(best_pick["W"])
            fs = str(best_pick["feature_set"])
            cfg = json.loads(best_pick["best_cfg"])
            views = et.get_views(ds, W=W, H=1, feature_set=fs)
            assert np.array_equal(views["test"]["rows"], ref_v["test"]["rows"])

            seeds = [42] if mname == "Ridge" else et.SEEDS_FINAL
            seed_preds_test = []
            seed_maes = []
            seed_peaks = []
            seed_nonpeaks = []
            seed_times = []
            preds_seed42 = None
            for sd in seeds:
                preds, ts = fit_and_predict(mname, cfg, sd, ds, views)
                if sd == 42:
                    preds_seed42 = preds
                mt = et.evaluate_predictions(yt_test, preds["test"], ds["q95"], pv_test)
                seed_preds_test.append(preds["test"])
                seed_maes.append(mt["MAE"])
                seed_peaks.append(mt["MAE_peak"])
                seed_nonpeaks.append(mt["MAE_non_peak"])
                seed_times.append(ts)

            mean_pred = np.mean(np.stack(seed_preds_test, axis=0), axis=0)
            model_test_preds[mname] = {
                "mean_err": np.abs(yt_test - mean_pred),
                "mean_mae": float(np.mean(seed_maes)),
                "std_mae": float(np.std(seed_maes, ddof=1)) if len(seeds) > 1 else 0.0,
                "mean_non_peak": float(np.mean(seed_nonpeaks)),
                "mean_peak": float(np.mean(seed_peaks)),
                "mean_time": float(np.mean(seed_times)),
                "wh": wh,
                "W": W,
                "fs": fs,
                "cfg": best_pick["best_cfg"],
                "val_MAE": float(best_pick["val_MAE"]),
                "seeds": len(seeds),
            }

            if mname in ("XGBoost", "GRU"):
                all_ts, all_sp, all_yt, all_yp, all_pv = [], [], [], [], []
                for s in ("val", "cal", "test"):
                    all_ts.append(views[s]["timestamps"].to_numpy())
                    all_sp.extend([s] * len(views[s]["y_raw"]))
                    all_yt.append(views[s]["y_raw"])
                    all_yp.append(preds_seed42[s])
                    all_pv.append(views[s]["prev_raw"])
                out_csv = os.path.join(et.RES_V2, f"exp1_best_{key}_{mname}_preds.csv")
                et.export_predictions_csv(
                    out_csv,
                    timestamps=np.concatenate(all_ts),
                    splits=all_sp,
                    y_true=np.concatenate(all_yt),
                    y_pred=np.concatenate(all_yp),
                    q95=ds["q95"],
                    prev_y=np.concatenate(all_pv),
                )

        # Compute block-bootstrap CI & DM tests vs Persistence and vs XGBoost
        xgb_err = model_test_preds["XGBoost"]["mean_err"]
        pers_mae = float(pers_err.mean())
        for mname in families_to_confirm:
            info = model_test_preds[mname]
            ci_lo, ci_hi = et.block_bootstrap_ci(info["mean_err"], block=ds["block_len"], n_boot=1000, seed=42)
            dm_p_stat, dm_p_pval = et.dm_test(info["mean_err"], pers_err, h=1)
            dm_x_stat, dm_x_pval = et.dm_test(info["mean_err"], xgb_err, h=1) if mname != "XGBoost" else (0.0, 1.0)
            row = {
                "dataset": key,
                "model": mname,
                "window_h": info["wh"],
                "W": info["W"],
                "feature_set": info["fs"],
                "best_cfg": info["cfg"],
                "n_seeds": info["seeds"],
                "val_MAE_seed42": info["val_MAE"],
                "test_MAE_mean": info["mean_mae"],
                "test_MAE_std": info["std_mae"],
                "test_MAE_ci95_lo": ci_lo,
                "test_MAE_ci95_hi": ci_hi,
                "gain_vs_persistence_pct": 100.0 * (1.0 - info["mean_mae"] / pers_mae),
                "test_MAE_non_peak_mean": info["mean_non_peak"],
                "test_MAE_peak_mean": info["mean_peak"],
                "mean_train_s": round(info["mean_time"], 3),
                "dm_vs_pers_stat": dm_p_stat,
                "dm_vs_pers_p": dm_p_pval,
                "dm_vs_xgb_stat": dm_x_stat,
                "dm_vs_xgb_p": dm_x_pval,
            }
            multi_rows.append(row)
            print(
                f"  [{key}] {mname:15s} (W={info['wh']}h, Set {info['fs']}) "
                f"test MAE={info['mean_mae']:.4f}+/-{info['std_mae']:.4f} "
                f"[{ci_lo:.3f},{ci_hi:.3f}] gain={row['gain_vs_persistence_pct']:+.2f}% "
                f"peak={info['mean_peak']:.3f} p_vs_pers={dm_p_pval:.2e}"
            )

    pd.DataFrame(multi_rows).to_csv(MULTI_CSV, index=False)
    print(f"\n[DONE] Saved {BENCH_CSV} and {MULTI_CSV}")


def main():
    datasets, bench_df = run_controlled_grid()
    run_multiseed_confirmation(datasets, bench_df)


if __name__ == "__main__":
    main()
