"""Exp 5 (points 6, 27, 28, 29): XGBoost feature ablation by group (3 seeds), SHAP values (TreeSHAP of xgboost),
group permutation importance on test, and effect of the two leakage fixes (weather lag of A, causal imputation of B).
Usage: python exp5_features.py A|B
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
import xgboost as xgb

KEY = sys.argv[1]
cfg = et.load_main_configs()[KEY]["XGBoost"]; W, P = cfg["W"], cfg["params"]
SEEDS3 = et.SEEDS[:3]
ds = et.make_dataset(KEY, verbose=True)
w = et.get_windows(ds, W)
X = {s: et.tabular(ds, w[s][0]) for s in ("train", "val", "test")}
y = {s: w[s][1] for s in X}; yt = ds["y_raw"][w["test"][2]]; yv = ds["y_raw"][w["val"][2]]
cols, groups = et.tab_groups(ds, W)
assert len(cols) == X["train"].shape[1]
past = np.isin(groups, ["target lags", "last value of the target", "window statistics"])
VAR = {"all features": np.ones(len(cols), bool), "past consumption only": past, "without past consumption": ~past,
       "without calendar": groups != "calendar", "without window statistics": groups != "window statistics"}
for g in sorted(set(groups) - {"target lags", "last value of the target", "window statistics", "calendar"}):
    VAR[f"without {g}"] = groups != g
rows = []
models = {}
for v, mask in VAR.items():
    for seed in SEEDS3:
        m, _, tt = et.fit_tab("XGBoost", P, seed, X["train"][:, mask], y["train"], X["val"][:, mask], y["val"])
        pv, pt = et.to_unit(ds, m.predict(X["val"][:, mask])), et.to_unit(ds, m.predict(X["test"][:, mask]))
        reg = et.regime_masks(ds, w["test"][2])
        rows.append({"dataset": KEY, "variant": v, "n features": int(mask.sum()), "seed": seed, "val_MAE": et.reg_metrics(yv, pv)["MAE"],
                     **{f"test_{a}": b for a, b in et.reg_metrics(yt, pt).items()},
                     "test MAE peaks": np.abs(pt - yt)[reg["peaks"]].mean(), "test MAE sudden": np.abs(pt - yt)[reg["sudden"]].mean()})
        if v == "all features" and seed == 42:
            models["all"] = m
        print(f"[{KEY}] {v:35s} seed={seed} val={rows[-1]['val_MAE']:.4f} test={rows[-1]['test_MAE']:.4f}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(et.RES, f"exp5_ablation_{KEY}.csv"), index=False)

# SHAP (exact TreeSHAP, computed by xgboost) on the test set, in the model's unit (scaled log)
m = models["all"]
contrib = m.get_booster().predict(xgb.DMatrix(X["test"]), pred_contribs=True)[:, :-1]
peaks = yt > ds["thr"]
shap_col = pd.DataFrame({"feature": cols, "group": groups, "mean |SHAP| all": np.abs(contrib).mean(0),
                         "mean |SHAP| peaks": np.abs(contrib[peaks]).mean(0), "mean SHAP peaks": contrib[peaks].mean(0)})
shap_col.sort_values("mean |SHAP| all", ascending=False).to_csv(os.path.join(et.RES, f"exp5_shap_columns_{KEY}.csv"), index=False)
shap_grp = shap_col.groupby("group")[["mean |SHAP| all", "mean |SHAP| peaks"]].sum()
shap_grp["share all"] = shap_grp["mean |SHAP| all"] / shap_grp["mean |SHAP| all"].sum()
shap_grp.sort_values("share all", ascending=False).to_csv(os.path.join(et.RES, f"exp5_shap_groups_{KEY}.csv"))
np.save(os.path.join(et.RES, f"exp5_shap_values_{KEY}.npy"), contrib.astype("float32"))

# Permutation importance by group (rows of the group's columns shuffled together), 5 repeats
rng = np.random.default_rng(0)
base = np.abs(et.to_unit(ds, m.predict(X["test"])) - yt).mean()
perm = []
for g in sorted(set(groups)):
    idx = np.where(groups == g)[0]
    for r in range(5):
        Xp = X["test"].copy(); Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
        perm.append({"group": g, "repeat": r, "MAE increase": np.abs(et.to_unit(ds, m.predict(Xp)) - yt).mean() - base})
pd.DataFrame(perm).to_csv(os.path.join(et.RES, f"exp5_permutation_{KEY}.csv"), index=False)

# Leakage fixes: v1 pipeline (A: weather not lagged; B: linear interpolation of short gaps) vs v2
leak = []
if KEY == "A":
    variants = {"v2: weather lagged 1 h (used)": et.load_A(6), "v1: weather as provided (interpolated)": et.load_A(0),
                "no weather variables": et.load_A(6).drop(columns=et.WEATHER_A)}
    oks = {k: None for k in variants}
else:
    fc, okc = et.load_B("causal"); fi, oki = et.load_B("interp")
    variants = {"v2: causal imputation (used)": fc, "v1: linear interpolation of short gaps": fi}; oks = dict(zip(variants, [okc, oki]))
for v, frame in variants.items():
    d2 = et.make_dataset(KEY, frame, oks[v]); w2 = et.get_windows(d2, W)
    X2 = {s: et.tabular(d2, w2[s][0]) for s in ("train", "val", "test")}
    for seed in SEEDS3:
        m2, _, _ = et.fit_tab("XGBoost", P, seed, X2["train"], w2["train"][1], X2["val"], w2["val"][1])
        leak.append({"dataset": KEY, "variant": v, "seed": seed,
                     "val_MAE": et.reg_metrics(d2["y_raw"][w2["val"][2]], et.to_unit(d2, m2.predict(X2["val"])))["MAE"],
                     "test_MAE": et.reg_metrics(d2["y_raw"][w2["test"][2]], et.to_unit(d2, m2.predict(X2["test"])))["MAE"]})
        print(f"[{KEY}] leakage variant {v}: seed={seed} test={leak[-1]['test_MAE']:.4f}", flush=True)
pd.DataFrame(leak).to_csv(os.path.join(et.RES, f"exp5_leakage_{KEY}.csv"), index=False)
print("done")
