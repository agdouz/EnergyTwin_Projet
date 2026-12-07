"""EnergyTwin v2 - Exp 2 (§2.2 Target Transformations & Asymmetric Loss L_PAR):
- Reads best (window_h, feature_set, best_cfg) for XGBoost and GRU from exp1_fair_benchmark.csv.
- Part 2A: Compare target scales (raw, std, log1p) with MSE, evaluated in original units.
- Part 2B: On standardized target (scale_mode='std'), compare:
    MSE, MAE, Huber, Weighted Huber, Peak-weighted MSE (x5), Quantile 0.5, Quantile 0.9,
    and proposed L_PAR = mean((1 + a*b_i)*rho_delta(e_i) + b*b_i*max(0, e_i)^2).
  Tunes (a, b, delta) on val; runs 3 seeds [42, 7, 123].
- Part 2C: Interaction study of log1p vs std on MSE, MAE, Huber.
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import xgboost as xgb
import keras
from keras import layers

import core_v2 as et
import exp1_fair_benchmark as e1

BENCH_CSV = os.path.join(et.RES_V2, "exp1_fair_benchmark.csv")
TRANS_CSV = os.path.join(et.RES_V2, "exp2_transforms.csv")
GRID_CSV = os.path.join(et.RES_V2, "exp2_lpar_grid.csv")
RUNS_CSV = os.path.join(et.RES_V2, "exp2_losses_runs.csv")
SUM_CSV = os.path.join(et.RES_V2, "exp2_losses_summary.csv")
INTER_CSV = os.path.join(et.RES_V2, "exp2_log_interaction.csv")


def pinball(y_true, y_pred, q: float) -> float:
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def load_best_configs():
    df = pd.read_csv(BENCH_CSV)
    out = {}
    for key in ("A", "B"):
        out[key] = {}
        for mname in ("XGBoost", "GRU"):
            sub = df[(df["dataset"] == key) & (df["model"] == mname)]
            min_val = float(sub["val_MAE"].min())
            sub12 = sub[(sub["window_h"] == 12) & (sub["val_MAE"] <= min_val + 0.005)]
            if not sub12.empty:
                best = sub12.loc[sub12["val_MAE"].idxmin()]
            else:
                best = sub.loc[sub["val_MAE"].idxmin()]
            out[key][mname] = {
                "window_h": int(best["window_h"]),
                "W": int(best["W"]),
                "feature_set": str(best["feature_set"]),
                "cfg": json.loads(best["best_cfg"]),
            }
    return out


# ---------------------------------------------------------------------------
# Custom objectives / losses
# ---------------------------------------------------------------------------
def make_xgb_lpar_obj(q95_scaled: float, a: float, b: float, delta: float):
    """Smooth pseudo-Huber weighted by (1 + a*b_i) + quadratic under-prediction penalty on peaks."""
    def obj(y_true, y_pred):
        e = y_true - y_pred
        b_i = (y_true > q95_scaled).astype(np.float64)
        u_i = (e > 0.0).astype(np.float64)
        s = np.sqrt(1.0 + (e / delta) ** 2)
        grad = -(1.0 + a * b_i) * (e / s) - 2.0 * b * b_i * u_i * e
        hess = (1.0 + a * b_i) * np.power(1.0 + (e / delta) ** 2, -1.5) + 2.0 * b * b_i * u_i
        return grad, np.maximum(hess, 1e-6)
    return obj


def make_keras_lpar_loss(q95_scaled: float, a: float, b: float, delta: float):
    """Exact Huber weighted by (1 + a*b_i) + quadratic under-prediction penalty on peaks."""
    def loss_fn(y_true, y_pred):
        yt = keras.ops.reshape(y_true, (-1,))
        yp = keras.ops.reshape(y_pred, (-1,))
        e = yt - yp
        abs_e = keras.ops.abs(e)
        huber = keras.ops.where(
            abs_e <= delta,
            0.5 * keras.ops.square(e),
            delta * (abs_e - 0.5 * delta),
        )
        b_i = keras.ops.cast(yt > q95_scaled, "float32")
        under = keras.ops.maximum(0.0, e)
        return keras.ops.mean((1.0 + a * b_i) * huber + b * b_i * keras.ops.square(under))
    return loss_fn


def make_keras_pinball(q: float):
    def loss_fn(y_true, y_pred):
        yt = keras.ops.reshape(y_true, (-1,))
        yp = keras.ops.reshape(y_pred, (-1,))
        e = yt - yp
        return keras.ops.mean(keras.ops.maximum(q * e, (q - 1.0) * e))
    return loss_fn


def fit_xgb_loss(cfg: dict, seed: int, ds: dict, views: dict, loss_name: str, lpar_params=None):
    Xtr, ytr = views["train"]["X_tab"], views["train"]["y_model"]
    Xva, yva = views["val"]["X_tab"], views["val"]["y_model"]
    q95_scaled = float(et.from_unit(ds, ds["q95"]))
    sw = None
    extra = {}
    impl_note = "native"

    if loss_name == "MSE":
        extra = {"objective": "reg:squarederror"}
    elif loss_name == "MAE":
        extra = {"objective": "reg:absoluteerror"}
    elif loss_name == "Huber":
        delta = lpar_params["delta"] if lpar_params else 1.0
        extra = {"objective": make_xgb_lpar_obj(q95_scaled, a=0.0, b=0.0, delta=delta), "eval_metric": "rmse"}
        impl_note = "smooth pseudo-Huber"
    elif loss_name == "Weighted Huber":
        extra = {
            "objective": make_xgb_lpar_obj(q95_scaled, a=lpar_params["a"], b=0.0, delta=lpar_params["delta"]),
            "eval_metric": "rmse",
        }
        impl_note = "smooth pseudo-Huber (peak weighted)"
    elif loss_name == "Peak-weighted MSE (x5)":
        sw = np.where(views["train"]["y_raw"] > ds["q95"], 5.0, 1.0)
        extra = {"objective": "reg:squarederror"}
    elif loss_name == "Quantile 0.5":
        extra = {"objective": "reg:quantileerror", "quantile_alpha": 0.5}
    elif loss_name == "Quantile 0.9":
        extra = {"objective": "reg:quantileerror", "quantile_alpha": 0.9}
    elif loss_name == "L_PAR":
        extra = {
            "objective": make_xgb_lpar_obj(
                q95_scaled, a=lpar_params["a"], b=lpar_params["b"], delta=lpar_params["delta"]
            ),
            "eval_metric": "rmse",
        }
        impl_note = "smooth pseudo-Huber + asym squared"
    else:
        raise ValueError(loss_name)

    t0 = time.perf_counter()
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
        **extra,
    )
    m.fit(Xtr, ytr, sample_weight=sw, eval_set=[(Xva, yva)], verbose=False)
    ts = time.perf_counter() - t0
    preds = {s: et.to_unit(ds, m.predict(views[s]["X_tab"])) for s in ("val", "cal", "test")}
    return preds, ts, impl_note


def fit_gru_loss(cfg: dict, seed: int, ds: dict, views: dict, loss_name: str, lpar_params=None):
    et.set_seed(seed)
    q95_scaled = float(et.from_unit(ds, ds["q95"]))
    sw = None
    impl_note = "keras native"
    if loss_name == "MSE":
        loss_fn = "mse"
    elif loss_name == "MAE":
        loss_fn = "mae"
    elif loss_name == "Huber":
        delta = lpar_params["delta"] if lpar_params else 1.0
        loss_fn = keras.losses.Huber(delta=delta)
        impl_note = "keras exact Huber"
    elif loss_name == "Weighted Huber":
        loss_fn = make_keras_lpar_loss(q95_scaled, a=lpar_params["a"], b=0.0, delta=lpar_params["delta"])
        impl_note = "keras exact Huber (peak weighted)"
    elif loss_name == "Peak-weighted MSE (x5)":
        sw = np.where(views["train"]["y_raw"] > ds["q95"], 5.0, 1.0)
        loss_fn = "mse"
    elif loss_name == "Quantile 0.5":
        loss_fn = make_keras_pinball(0.5)
    elif loss_name == "Quantile 0.9":
        loss_fn = make_keras_pinball(0.9)
    elif loss_name == "L_PAR":
        loss_fn = make_keras_lpar_loss(
            q95_scaled, a=lpar_params["a"], b=lpar_params["b"], delta=lpar_params["delta"]
        )
        impl_note = "keras exact Huber + asym squared"
    else:
        raise ValueError(loss_name)

    t0 = time.perf_counter()
    m = e1.build_nn_model("GRU", views["train"], units=cfg["units"])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss_fn)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    m.fit(
        e1._nn_inputs("GRU", views["train"]),
        views["train"]["y_model"],
        sample_weight=sw,
        validation_data=(e1._nn_inputs("GRU", views["val"]), views["val"]["y_model"]),
        epochs=25,
        batch_size=256,
        callbacks=cbs,
        verbose=0,
    )
    ts = time.perf_counter() - t0
    preds = {
        s: et.to_unit(ds, m.predict(e1._nn_inputs("GRU", views[s]), batch_size=1024, verbose=0).ravel())
        for s in ("val", "cal", "test")
    }
    keras.backend.clear_session()
    return preds, ts, impl_note


def score_row(ds: dict, views: dict, preds: dict, extra: dict) -> dict:
    mv = et.evaluate_predictions(views["val"]["y_raw"], preds["val"], ds["q95"], views["val"]["prev_raw"])
    mt = et.evaluate_predictions(views["test"]["y_raw"], preds["test"], ds["q95"], views["test"]["prev_raw"])
    yt = views["test"]["y_raw"]
    pt = preds["test"]
    return {
        **extra,
        "val_MAE": mv["MAE"],
        "val_MAE_peak": mv["MAE_peak"],
        "test_MAE": mt["MAE"],
        "test_RMSE": mt["RMSE"],
        "test_MAE_non_peak": mt["MAE_non_peak"],
        "test_MAE_peak": mt["MAE_peak"],
        "test_bias_peak": mt["bias_peak"],
        "test_onset_recall_raw": mt["onset_recall_raw"],
        "test_pinball_0.5": pinball(yt, pt, 0.5),
        "test_pinball_0.9": pinball(yt, pt, 0.9),
    }


def select_lpar(grid_rows: list, huber_val_mae: float) -> dict:
    df = pd.DataFrame(grid_rows)
    feasible = df[df["val_MAE"] <= 1.15 * huber_val_mae]
    if not feasible.empty:
        best = feasible.loc[feasible["val_MAE_peak"].idxmin()]
    else:
        score = df["val_MAE"] + 0.25 * df["val_MAE_peak"]
        best = df.loc[score.idxmin()]
    return {"a": float(best["a"]), "b": float(best["b"]), "delta": float(best["delta"])}


def main():
    best_cfgs = load_best_configs()
    print("Loaded best configs from exp1:", json.dumps(best_cfgs, indent=2))

    # -----------------------------------------------------------------------
    # Part 2A: Target Transformations (raw, std, log1p) with MSE
    # -----------------------------------------------------------------------
    print(f"\n{'='*72}\nPART 2A: TARGET TRANSFORMATION STUDY (raw vs std vs log1p)\n{'='*72}")
    trans_rows = []
    for key in ("A", "B"):
        for scale in ("raw", "std", "log1p"):
            ds = et.make_dataset_v2(key, scale_mode=scale, verbose=False)
            for mname in ("XGBoost", "GRU"):
                info = best_cfgs[key][mname]
                views = et.get_views(ds, W=info["W"], H=1, feature_set=info["feature_set"])
                for seed in et.SEEDS_FINAL:
                    if mname == "XGBoost":
                        preds, ts, _ = fit_xgb_loss(info["cfg"], seed, ds, views, "MSE")
                    else:
                        preds, ts, _ = fit_gru_loss(info["cfg"], seed, ds, views, "MSE")
                    row = score_row(
                        ds,
                        views,
                        preds,
                        {
                            "dataset": key,
                            "model": mname,
                            "scale_mode": scale,
                            "W": info["W"],
                            "feature_set": info["feature_set"],
                            "seed": seed,
                            "train_s": round(ts, 2),
                        },
                    )
                    trans_rows.append(row)
                    pd.DataFrame(trans_rows).to_csv(TRANS_CSV, index=False)
                    print(
                        f"  [{key}] {mname:7s} scale={scale:5s} seed={seed} "
                        f"MAE={row['test_MAE']:.4f} peak={row['test_MAE_peak']:.3f} bias={row['test_bias_peak']:.3f}"
                    )

    # -----------------------------------------------------------------------
    # Part 2B: Loss Function Study on scale_mode='std' + L_PAR grid
    # -----------------------------------------------------------------------
    print(f"\n{'='*72}\nPART 2B: LOSS FUNCTION STUDY & L_PAR ON STANDARDIZED TARGET\n{'='*72}")
    grid_rows = []
    run_rows = []
    LOSS_NAMES = [
        "MSE",
        "MAE",
        "Huber",
        "Weighted Huber",
        "Peak-weighted MSE (x5)",
        "Quantile 0.5",
        "Quantile 0.9",
        "L_PAR",
    ]

    ds_std_map = {k: et.make_dataset_v2(k, scale_mode="std", verbose=False) for k in ("A", "B")}
    for key in ("A", "B"):
        ds = ds_std_map[key]
        # Grid-tune L_PAR on XGBoost first (seed 42, val only for selection)
        xinfo = best_cfgs[key]["XGBoost"]
        xviews = et.get_views(ds, W=xinfo["W"], H=1, feature_set=xinfo["feature_set"])
        h_preds_1, _, _ = fit_xgb_loss(xinfo["cfg"], 42, ds, xviews, "Huber", {"delta": 1.0})
        h_val_mae = float(np.mean(np.abs(h_preds_1["val"] - xviews["val"]["y_raw"])))

        xgb_grid = []
        for delta in (0.5, 1.0):
            for a in (2.0, 4.0):
                for b in (1.0, 3.0):
                    lp = {"a": a, "b": b, "delta": delta}
                    preds, ts, note = fit_xgb_loss(xinfo["cfg"], 42, ds, xviews, "L_PAR", lp)
                    r = score_row(
                        ds,
                        xviews,
                        preds,
                        {"dataset": key, "model": "XGBoost", **lp, "impl_note": note},
                    )
                    xgb_grid.append(r)
                    grid_rows.append(r)
                    pd.DataFrame(grid_rows).to_csv(GRID_CSV, index=False)
        best_xgb_lp = select_lpar(xgb_grid, h_val_mae)
        print(f"  [{key}] Best XGBoost L_PAR on val: {best_xgb_lp}")

        # Tune L_PAR on GRU over top-2 XGBoost candidates + (a=2.0, b=2.0, delta=1.0)
        xgb_df = pd.DataFrame(xgb_grid).sort_values("val_MAE_peak")
        cand_list = []
        for _, rr in xgb_df.head(2).iterrows():
            cand_list.append({"a": float(rr["a"]), "b": float(rr["b"]), "delta": float(rr["delta"])})
        default_cand = {"a": 2.0, "b": 2.0, "delta": 1.0}
        if default_cand not in cand_list:
            cand_list.append(default_cand)

        ginfo = best_cfgs[key]["GRU"]
        gviews = et.get_views(ds, W=ginfo["W"], H=1, feature_set=ginfo["feature_set"])
        gh_preds, _, _ = fit_gru_loss(ginfo["cfg"], 42, ds, gviews, "Huber", {"delta": 1.0})
        gh_val_mae = float(np.mean(np.abs(gh_preds["val"] - gviews["val"]["y_raw"])))
        gru_grid = []
        for lp in cand_list:
            preds, ts, note = fit_gru_loss(ginfo["cfg"], 42, ds, gviews, "L_PAR", lp)
            r = score_row(ds, gviews, preds, {"dataset": key, "model": "GRU", **lp, "impl_note": note})
            gru_grid.append(r)
            grid_rows.append(r)
            pd.DataFrame(grid_rows).to_csv(GRID_CSV, index=False)
        best_gru_lp = select_lpar(gru_grid, gh_val_mae)
        print(f"  [{key}] Best GRU L_PAR on val: {best_gru_lp}")

        # 3-seed evaluation across all 8 losses
        for mname, lp_best in [("XGBoost", best_xgb_lp), ("GRU", best_gru_lp)]:
            info = best_cfgs[key][mname]
            views = et.get_views(ds, W=info["W"], H=1, feature_set=info["feature_set"])
            for lname in LOSS_NAMES:
                for seed in et.SEEDS_FINAL:
                    if mname == "XGBoost":
                        preds, ts, note = fit_xgb_loss(info["cfg"], seed, ds, views, lname, lp_best)
                    else:
                        preds, ts, note = fit_gru_loss(info["cfg"], seed, ds, views, lname, lp_best)
                    row = score_row(
                        ds,
                        views,
                        preds,
                        {
                            "dataset": key,
                            "model": mname,
                            "loss": lname,
                            "lpar_cfg": json.dumps(lp_best) if lname in ("Huber", "Weighted Huber", "L_PAR") else "",
                            "impl_note": note,
                            "seed": seed,
                            "train_s": round(ts, 2),
                        },
                    )
                    run_rows.append(row)
                    pd.DataFrame(run_rows).to_csv(RUNS_CSV, index=False)
                sub_l = pd.DataFrame([r for r in run_rows if r["dataset"] == key and r["model"] == mname and r["loss"] == lname])
                print(
                    f"  [{key}] {mname:7s} {lname:24s} "
                    f"MAE={sub_l['test_MAE'].mean():.4f} peak={sub_l['test_MAE_peak'].mean():.3f} "
                    f"bias={sub_l['test_bias_peak'].mean():.3f} onset_rec={sub_l['test_onset_recall_raw'].mean():.3f}"
                )

    runs_df = pd.DataFrame(run_rows)
    num_cols = [
        "val_MAE",
        "val_MAE_peak",
        "test_MAE",
        "test_RMSE",
        "test_MAE_non_peak",
        "test_MAE_peak",
        "test_bias_peak",
        "test_onset_recall_raw",
        "test_pinball_0.5",
        "test_pinball_0.9",
    ]
    agg = runs_df.groupby(["dataset", "model", "loss", "impl_note"], as_index=False)[num_cols].agg(["mean", "std"])
    agg.columns = ["_".join([c for c in col if c]).rstrip("_") for col in agg.columns.to_flat_index()]
    agg.to_csv(SUM_CSV, index=False)

    # -----------------------------------------------------------------------
    # Part 2C: Interaction log1p vs std on MSE, MAE, Huber (reusing 2A/2B runs)
    # -----------------------------------------------------------------------
    print(f"\n{'='*72}\nPART 2C: INTERACTION log1p vs std ON MSE, MAE, HUBER\n{'='*72}")
    inter_rows = []
    # Index existing runs from 2A (log1p MSE) and 2B (std MSE, MAE, Huber if delta=1.0)
    reuse_map = {}
    for r in trans_rows:
        if r["scale_mode"] == "log1p":
            reuse_map[(r["dataset"], r["model"], "log1p", "MSE", r["seed"])] = r
    for r in run_rows:
        if r["loss"] in ("MSE", "MAE") or (
            r["loss"] == "Huber" and r.get("lpar_cfg") and json.loads(r["lpar_cfg"])["delta"] == 1.0
        ):
            reuse_map[(r["dataset"], r["model"], "std", r["loss"], r["seed"])] = r

    for key in ("A", "B"):
        for scale in ("std", "log1p"):
            ds = et.make_dataset_v2(key, scale_mode=scale, verbose=False)
            for mname in ("XGBoost", "GRU"):
                info = best_cfgs[key][mname]
                views = et.get_views(ds, W=info["W"], H=1, feature_set=info["feature_set"])
                for lname in ("MSE", "MAE", "Huber"):
                    for seed in et.SEEDS_FINAL:
                        cached = reuse_map.get((key, mname, scale, lname, seed))
                        if cached is not None:
                            row = {
                                k: cached[k]
                                for k in (
                                    "dataset",
                                    "model",
                                    "val_MAE",
                                    "val_MAE_peak",
                                    "test_MAE",
                                    "test_RMSE",
                                    "test_MAE_non_peak",
                                    "test_MAE_peak",
                                    "test_bias_peak",
                                    "test_onset_recall_raw",
                                    "test_pinball_0.5",
                                    "test_pinball_0.9",
                                    "seed",
                                )
                            }
                            row["scale_mode"] = scale
                            row["loss"] = lname
                            row["impl_note"] = cached.get("impl_note", "native")
                        else:
                            if mname == "XGBoost":
                                preds, ts, note = fit_xgb_loss(info["cfg"], seed, ds, views, lname, {"delta": 1.0})
                            else:
                                preds, ts, note = fit_gru_loss(info["cfg"], seed, ds, views, lname, {"delta": 1.0})
                            row = score_row(
                                ds,
                                views,
                                preds,
                                {
                                    "dataset": key,
                                    "model": mname,
                                    "scale_mode": scale,
                                    "loss": lname,
                                    "impl_note": note,
                                    "seed": seed,
                                },
                            )
                        inter_rows.append(row)
                        pd.DataFrame(inter_rows).to_csv(INTER_CSV, index=False)
                sub_i = pd.DataFrame(
                    [r for r in inter_rows if r["dataset"] == key and r["model"] == mname and r["scale_mode"] == scale]
                )
                for ln in ("MSE", "MAE", "Huber"):
                    ss = sub_i[sub_i["loss"] == ln]
                    print(
                        f"  [{key}] {mname:7s} scale={scale:5s} {ln:5s} "
                        f"MAE={ss['test_MAE'].mean():.4f} peak={ss['test_MAE_peak'].mean():.3f}"
                    )
    print(f"\n[DONE] Saved {TRANS_CSV}, {GRID_CSV}, {RUNS_CSV}, {SUM_CSV}, {INTER_CSV}")


if __name__ == "__main__":
    main()

