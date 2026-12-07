"""Builds EnergyTwin_Etape1_complements.ipynb (analysis of the complementary experiments)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# SAI-6 EnergyTwin Smart — Étape 1: complementary experiments (answers to the review)

This notebook analyses the experiments run after the review of the first report. Each experiment is a script in `experiments/` that uses **the same pipeline** as the main notebook (`energytwin_core.py`: same cleaning, causal imputation, weather lagged by 1 h, log1p target, scaler fitted on train only, sliding windows) and the **configurations frozen in the main notebook** (`models/*_metadata.json`). The scripts save their raw results in `results/complements/`; this notebook only reads them, computes the statistics and draws the figures (`figures/complements/`).

| Script | Review points | What it does |
|---|---|---|
| `exp1_walkforward.py` | 7, 15, 22–25 | walk-forward validation (main split + 4 folds) × 5 seeds, every prediction saved |
| `exp2_attention_ablation.py` | 12–16 | ablation of the attention: 7 variants (param-matched LSTM, additive / multiplicative / multi-head attention, context only, GRU) × 5 seeds |
| `exp3_more_models.py` | 17, 18 | CNN-LSTM, TCN, Transformer, N-BEATS, LightGBM, CatBoost × 5 seeds |
| `exp4_random_search.py` | 19, 20 | random search: 30 XGBoost, 10/6 LSTM, 6/4 LSTM + attention configurations (A/B), all learning curves |
| `exp5_features.py` | 6, 27–29 | feature ablation by group, SHAP, permutation importance, effect of the two leakage fixes |
| `exp6_horizons.py` | 10 | horizons 10 / 30 / 60 min (A) and 1 / 3 / 6 / 24 h (B) |
| `exp7_losses.py` | 32, 33, 40 | MAE, Huber, quantile, raw-scale, weighted and asymmetric losses |
| `exp8_alerts.py` | 36–43 | alert thresholds P90 / P95 / P99, tuned decision thresholds, direct classifier, asymmetric cost, anticipation, seasonal threshold |
| `exp9_uncertainty.py` | 44, 45 | 90 % prediction intervals: quantile regression, conformal, CQR, seed ensembles |
| `exp10_robustness.py` | 46 | noise, missing values, failed sensors, change of behaviour |
| `exp11_more_buildings.py` | 47 | 6 other buildings (UCI ElectricityLoadDiagrams20112014) |
| `inference_service/` + `gateway/` | 48–51 | FastAPI `ai-inference` prototype + Spring Boot gateway, load test |

Run order: main notebook, then `python experiments/expN_....py A` and `... B` (exp9 after exp1), then `inference_service/export_artifacts.py` and `load_test.py`, then this notebook. Total ≈ 8 h on a 16-thread CPU.
""")
code(r"""
import os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import energytwin_core as et
R, FIG = et.RES, et.FIG
sns.set_theme(style="whitegrid", context="notebook"); plt.rcParams["figure.dpi"] = 110
def savefig(name): plt.savefig(os.path.join(FIG, f"{name}.png"), bbox_inches="tight", dpi=150)
UNIT = {"A": "Wh", "B": "kW"}
MAIN6 = ["Persistence", "Ridge", "Random Forest", "XGBoost", "LSTM", "LSTM + Attention"]
pd.set_option("display.width", 200)
""")

# ------------------------------------------------------------------ Exp 1
md(r"""
## 1. Walk-forward validation, 5 seeds and statistical tests (points 7, 15, 22, 23, 24, 25)
**Protocol.** The configurations are those selected in the main notebook (frozen, no re-tuning). Five evaluations: the main 70/15/15 split and four walk-forward folds with an expanding training window (train up to 50, 60, 70, 80 % of the series; then 10 % validation for early stopping and the alert threshold; then 10 % test). The four test blocks do not overlap and cover the last 40 % of each series, so the models are judged on several periods and, for B, on several seasons. The scaler is refitted on each fold's training part. Random Forest and XGBoost are trained with 5 seeds (42, 7, 123, 2024, 31337) on every evaluation, the two LSTMs with 5 seeds on the main split and 3 seeds on the walk-forward folds (CPU budget); Ridge and persistence are deterministic.

**Tests.** For each pair (XGBoost, other model), on each fold: the seed-averaged absolute errors give a loss differential *d<sub>t</sub>*. The **Diebold–Mariano** test (Newey–West variance, Harvey correction) tests *E[d<sub>t</sub>] = 0* while accounting for the autocorrelation of the errors; the p-values are corrected for multiple comparisons (**Holm**). The **95 % confidence intervals** of the MAE come from a moving-block bootstrap (blocks of one day) that keeps the time dependence. Across the (fold × seed) runs available for both models, a **Wilcoxon** signed-rank test compares the MAEs.
""")
code(r"""
FOLDS = ["main", "WF1", "WF2", "WF3", "WF4"]
P1 = {k: np.load(os.path.join(R, f"exp1_preds_{k}.npz"), allow_pickle=True) for k in ("A", "B")}
def seeds_of(z, prefix, suffix="|test"):
    return sorted({int(key[len(prefix):-len(suffix)]) for key in z.files if key.startswith(prefix) and key.endswith(suffix) and key[len(prefix):-len(suffix)].isdigit()})
def preds(k, fold, model):
    z = P1[k]
    return np.stack([z[f"{fold}|{model}|{s}|test"] for s in seeds_of(z, f"{fold}|{model}|")])
rows, per = [], []
for k in ("A", "B"):
    for f in FOLDS:
        y = P1[k][f"{f}|y_test"]; t = pd.to_datetime(P1[k][f"{f}|time_test"])
        per.append({"dataset": k, "fold": f, "test from": t[0], "test to": t[-1], "n": len(y), "mean actual": y.mean()})
        pers = np.abs(preds(k, f, "Persistence")[0] - y).mean()
        for m in MAIN6:
            maes = np.abs(preds(k, f, m) - y).mean(1)
            for s, v in zip(seeds_of(P1[k], f"{f}|{m}|"), maes):
                rows.append({"dataset": k, "fold": f, "model": m, "seed": s, "MAE": v, "skill": 1 - v / pers})
periods = pd.DataFrame(per); wf = pd.DataFrame(rows)
display(periods)
tab = wf.groupby(["dataset", "fold", "model"])["MAE"].agg(["mean", "std"]).unstack("model")
fmt = wf.groupby(["dataset", "fold", "model"])["MAE"].agg(lambda v: f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}").unstack("model")[MAIN6]
display(fmt)
wf.to_csv(os.path.join(R, "exp1_mae_by_fold_seed.csv"), index=False)
""")
code(r"""
# Mean skill over the 5 evaluations, rank per evaluation, and number of evaluations won
agg = wf.groupby(["dataset", "fold", "model"])[["MAE", "skill"]].mean().reset_index()
agg["rank"] = agg.groupby(["dataset", "fold"])["MAE"].rank()
summ = agg.groupby(["dataset", "model"]).agg(mean_skill=("skill", "mean"), sd_skill_over_folds=("skill", "std"),
                                             mean_rank=("rank", "mean"), wins=("rank", lambda r: int((r == 1).sum()))).reset_index()
seed_sd = wf.groupby(["dataset", "fold", "model"])["MAE"].std().groupby(["dataset", "model"]).mean().rename("mean seed sd of MAE")
summ = summ.join(seed_sd, on=["dataset", "model"])
display(summ.sort_values(["dataset", "mean_rank"]).round(3))
summ.to_csv(os.path.join(R, "exp1_summary.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(16, 4.2))
for ax, k in zip(axes, ("A", "B")):
    d = agg[agg.dataset == k].pivot(index="fold", columns="model", values="skill").loc[FOLDS, MAIN6[1:]]
    e = wf[wf.dataset == k].groupby(["fold", "model"])["skill"].std().unstack().loc[FOLDS, MAIN6[1:]].fillna(0)
    d.plot.bar(ax=ax, yerr=e, capsize=2, rot=0, width=.8)
    ax.axhline(0, c="black", lw=.6); ax.set_ylabel("MAE skill vs persistence"); ax.set_title(f"[{k}] skill by evaluation (mean ± sd over 5 seeds)")
    ax.legend(fontsize=7, ncol=3)
plt.tight_layout(); savefig("c01_walkforward_skill"); plt.show()
""")
code(r"""
# Diebold-Mariano: XGBoost vs each model, per evaluation (seed-averaged absolute errors), Holm correction per dataset
dm_rows = []
for k in ("A", "B"):
    block = 144 if k == "A" else 24
    for f in FOLDS:
        y = P1[k][f"{f}|y_test"]; ex = np.abs(preds(k, f, "XGBoost") - y).mean(0)
        for m in MAIN6:
            if m == "XGBoost": continue
            em = np.abs(preds(k, f, m) - y).mean(0)
            st, p = et.dm_test(ex, em)
            lo, hi = et.block_bootstrap_ci(ex - em, block, n_boot=1000)
            dm_rows.append({"dataset": k, "fold": f, "comparison": f"XGBoost vs {m}", "MAE diff (XGB - other)": (ex - em).mean(),
                            "95% CI low": lo, "95% CI high": hi, "DM stat": st, "p": p})
dm = pd.DataFrame(dm_rows)
dm["p Holm"] = dm.groupby("dataset")["p"].transform(lambda p: et.holm(p.values))
dm["significant (5 %)"] = dm["p Holm"] < 0.05
dm.to_csv(os.path.join(R, "exp1_dm_tests.csv"), index=False)
display(dm.pivot_table(index=["dataset", "comparison"], columns="fold", values="MAE diff (XGB - other)").round(3))
display(dm.pivot_table(index=["dataset", "comparison"], columns="fold", values="p Holm").round(4))
print("Share of significant comparisons in favour of XGBoost:",
      dm.assign(fav=(dm["MAE diff (XGB - other)"] < 0) & dm["significant (5 %)"]).groupby("dataset")["fav"].mean().round(2).to_dict())
""")
code(r"""
# Wilcoxon over the common (fold x seed) runs, and 95 % block-bootstrap CI of the MAE on the main split
wil = []
for k in ("A", "B"):
    a = wf[(wf.dataset == k) & (wf.model == "XGBoost")].set_index(["fold", "seed"])["MAE"]
    for m in ["Random Forest", "LSTM", "LSTM + Attention"]:
        b = wf[(wf.dataset == k) & (wf.model == m)].set_index(["fold", "seed"])["MAE"]
        c = a.index.intersection(b.index)
        wil.append({"dataset": k, "comparison": f"XGBoost vs {m}", "runs": len(c), "XGBoost better in": int((a[c] < b[c]).sum()),
                    "Wilcoxon p": stats.wilcoxon(a[c], b[c]).pvalue})
    a = wf[(wf.dataset == k) & (wf.model == "LSTM + Attention")].set_index(["fold", "seed"])["MAE"]
    b = wf[(wf.dataset == k) & (wf.model == "LSTM")].set_index(["fold", "seed"])["MAE"]
    c = a.index.intersection(b.index)
    wil.append({"dataset": k, "comparison": "LSTM + Attention vs LSTM", "runs": len(c), "XGBoost better in": int((a[c] < b[c]).sum()),
                "Wilcoxon p": stats.wilcoxon(a[c], b[c]).pvalue})
wil = pd.DataFrame(wil).rename(columns={"XGBoost better in": "first model better in"}); display(wil.round(4))
wil.to_csv(os.path.join(R, "exp1_wilcoxon.csv"), index=False)
ci = []
for k in ("A", "B"):
    y = P1[k]["main|y_test"]
    for m in MAIN6:
        e = np.abs(preds(k, "main", m) - y).mean(0)
        lo, hi = et.block_bootstrap_ci(e, 144 if k == "A" else 24, n_boot=1000)
        ci.append({"dataset": k, "model": m, "MAE (5-seed mean)": e.mean(), "95% CI low": lo, "95% CI high": hi})
ci = pd.DataFrame(ci); ci.to_csv(os.path.join(R, "exp1_main_ci.csv"), index=False); display(ci.round(3))
""")
md(r"""
**Season effect on B (point 8).** MAE by month of the test period, for the main split (validation in winter, test from spring to autumn) and for the walk-forward folds, whose test blocks fall in different seasons.
""")
code(r"""
rows = []
for f in FOLDS:
    y = P1["B"][f"{f}|y_test"]; t = pd.to_datetime(P1["B"][f"{f}|time_test"])
    for m in ["Persistence", "XGBoost", "LSTM", "LSTM + Attention"]:
        e = np.abs(preds("B", f, m).mean(0) - y)
        for mo, v in pd.Series(e, index=t).groupby(t.month).mean().items():
            rows.append({"fold": f, "model": m, "month": mo, "MAE": v, "mean actual": pd.Series(y, index=t).groupby(t.month).mean()[mo]})
mon = pd.DataFrame(rows)
season = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
mon["season"] = mon.month.map(season)
ss = mon.groupby(["season", "model"])[["MAE", "mean actual"]].mean().unstack("model")["MAE"]
ss["mean actual (kW)"] = mon.groupby("season")["mean actual"].mean()
display(ss.loc[["winter", "spring", "summer", "autumn"]].round(3))
sk = mon.pivot_table(index=["season"], columns="model", values="MAE")
print("XGBoost skill vs persistence by season:", (1 - sk["XGBoost"] / sk["Persistence"]).round(3).to_dict())
ss.to_csv(os.path.join(R, "exp1_B_by_season.csv"))
fig, ax = plt.subplots(figsize=(10, 3.6))
for m in ["Persistence", "XGBoost", "LSTM"]:
    d = mon[mon.model == m].groupby("month")["MAE"].mean(); ax.plot(d.index, d.values, marker="o", label=m)
ax2 = ax.twinx(); ax2.bar(range(1, 13), mon[mon.model == "XGBoost"].groupby("month")["mean actual"].mean().reindex(range(1, 13)), alpha=.12, color="k"); ax2.grid(False)
ax.set_xticks(range(1, 13)); ax.set_xlabel("month"); ax.set_ylabel("MAE (kW)"); ax2.set_ylabel("mean consumption (kW, bars)")
ax.set_title("[B] MAE by month over the 5 test periods"); ax.legend(); plt.tight_layout(); savefig("c02_B_mae_by_month"); plt.show()
""")

# ------------------------------------------------------------------ Exp 2
md(r"""
## 2. Ablation of the attention mechanism (points 12, 13, 14, 15, 16)
Main split, the LSTMs' window W, same number of units and same learning rate for every variant (those selected for *LSTM + attention*); 5 seeds for the four core variants (LSTM, param-matched LSTM, additive attention with and without the last state), 3 seeds for the others. The *param-matched* LSTM has as many trainable parameters as the attention model (more units), so a difference cannot come from the model size alone. Three attention scores are compared:
* **additive** (Bahdanau), the notebook's model: *e<sub>t</sub> = vᵀ tanh(W h<sub>t</sub> + b)*;
* **multiplicative** (Luong *general*), query = last hidden state: *e<sub>t</sub> = h<sub>W</sub>ᵀ W<sub>q</sub> h<sub>t</sub> / √d*;
* **multi-head** (4 heads, as in the Transformer), query = last hidden state.

The notebook's model concatenates the context vector with the last hidden state; the *context only* variant removes this shortcut.
""")
code(r"""
abl = pd.concat([pd.read_csv(os.path.join(R, f"exp2_log_{k}.csv")) for k in ("A", "B")])
order = abl.drop_duplicates("variant")["variant"].tolist()
t2 = abl.groupby(["dataset", "variant"]).agg(params=("params", "first"), val_MAE=("val_MAE", "mean"), test_MAE=("test_MAE", "mean"),
                                             test_MAE_sd=("test_MAE", "std"), test_R2=("test_R2", "mean"), best_epoch=("best_epoch", "mean"), train_s=("train_s", "mean"))
display(t2.round(4))
t2.to_csv(os.path.join(R, "exp2_summary.csv"))
P2 = {k: np.load(os.path.join(R, f"exp2_preds_{k}.npz"), allow_pickle=True) for k in ("A", "B")}
tests = []
for k in ("A", "B"):
    S2 = lambda v: [s for s in et.SEEDS if f"{v}|{s}" in P2[k].files]
    y = P2[k]["y_test"]; base = np.abs(np.stack([P2[k][f"LSTM|{s}"] for s in S2("LSTM")]).mean(0) - y)
    for v in order:
        if v == "LSTM": continue
        e = np.abs(np.stack([P2[k][f"{v}|{s}"] for s in S2(v)]).mean(0) - y)
        st, p = et.dm_test(e, base); lo, hi = et.block_bootstrap_ci(e - base, 144 if k == "A" else 24, n_boot=1000)
        a = abl[(abl.dataset == k) & (abl.variant == v)].set_index("seed")["test_MAE"]; b = abl[(abl.dataset == k) & (abl.variant == "LSTM")].set_index("seed")["test_MAE"].reindex(a.index)
        tests.append({"dataset": k, "variant vs LSTM": v, "MAE diff": (e - base).mean(), "95% CI low": lo, "95% CI high": hi,
                      "DM p": p, "seeds where variant better": int((a < b).sum())})
tests = pd.DataFrame(tests); tests["DM p Holm"] = tests.groupby("dataset")["DM p"].transform(lambda p: et.holm(p.values))
display(tests.round(4)); tests.to_csv(os.path.join(R, "exp2_tests.csv"), index=False)
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
for ax, k in zip(axes, ("A", "B")):
    d = abl[abl.dataset == k]
    sns.pointplot(data=d, y="variant", x="test_MAE", order=order, errorbar="sd", ax=ax, join=False, capsize=.2)
    sns.stripplot(data=d, y="variant", x="test_MAE", order=order, ax=ax, color="grey", size=4, alpha=.6)
    ax.set_xlabel(f"test MAE ({UNIT[k]}), 5 seeds"); ax.set_ylabel(""); ax.set_title(f"[{k}] attention ablation")
plt.tight_layout(); savefig("c03_attention_ablation"); plt.show()
""")
md(r"""
**What the attention weights show (point 13).** For the additive model and the 5 seeds: the average weight of each position of the window, its normalised entropy (1 = uniform weights, 0 = all the weight on one step), the share of weight on the last hour, the difference between targets that are peaks and normal targets, the agreement of the profiles across seeds, and the correlation between the weight of a step and the size of the jump |Δy| observed at that step. These numbers **describe how the network combines its hidden states**; they are not causal explanations (the hidden state at a step already mixes all the previous steps).
""")
code(r"""
att_rows = []
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
for ax, k in zip(axes, ("A", "B")):
    v = "Additive attention + last state (notebook)"
    A = np.stack([P2[k][f"{v}|{s}|alpha"] for s in et.SEEDS])           # seeds x N x W
    N, W = A.shape[1], A.shape[2]; step = 10 if k == "A" else 60
    ds = et.make_dataset(k); rows = P2[k]["rows_test"]; y = P2[k]["y_test"]; peak = y > ds["thr"]
    win = np.stack([ds["y_raw"][rows - W + i] for i in range(W)], 1); jump = np.abs(np.diff(np.concatenate([ds["y_raw"][rows - W - 1][:, None], win], 1), axis=1))
    ent = -(A * np.log(A + 1e-12)).sum(-1) / np.log(W)
    last_h = 60 // step
    prof = A.mean(1)
    corr_seeds = np.corrcoef(prof)[np.triu_indices(len(et.SEEDS), 1)]
    r_jump = [stats.spearmanr(A[s].ravel()[::7], jump.ravel()[::7]).correlation for s in range(len(et.SEEDS))]
    att_rows.append({"dataset": k, "W": W, "uniform weight": 1 / W, "max mean weight": prof.mean(0).max(),
                     "normalised entropy (mean)": ent.mean(), "share on last hour": A[:, :, -last_h:].sum(-1).mean(), "uniform share last hour": last_h / W,
                     "share last hour | peak target": A[:, peak, -last_h:].sum(-1).mean(), "share last hour | normal target": A[:, ~peak, -last_h:].sum(-1).mean(),
                     "profile correlation between seeds (mean)": corr_seeds.mean(), "Spearman(weight, |jump| at the step)": np.mean(r_jump)})
    hb = (W - np.arange(W)) * step / 60
    for s in range(len(et.SEEDS)): ax.plot(hb, prof[s], lw=1, alpha=.8, label=f"seed {et.SEEDS[s]}")
    ax.axhline(1 / W, ls=":", c="k", label="uniform"); ax.invert_xaxis(); ax.set_xlabel("hours before the predicted step"); ax.set_ylabel("mean weight")
    ax.set_title(f"[{k}] mean attention profile, 5 seeds"); ax.legend(fontsize=7)
plt.tight_layout(); savefig("c04_attention_profiles_seeds"); plt.show()
att = pd.DataFrame(att_rows); att.to_csv(os.path.join(R, "exp2_attention_analysis.csv"), index=False); display(att.T.round(3))
""")

# ------------------------------------------------------------------ Exp 3
md(r"""
## 3. Other architectures and boosting libraries (points 17, 18)
Same split, same windows, small grid on validation (seed 42) then 5 seeds. The 6 models of the main notebook are taken from experiment 1 (main split, same 5 seeds), so the whole table is on the same test samples.
""")
code(r"""
m3 = pd.concat([pd.read_csv(os.path.join(R, f"exp3_log_{k}.csv")) for k in ("A", "B")])
s3 = m3[m3.stage == "seeds"].groupby(["dataset", "model"]).agg(config=("config", "first"), W=("W", "first"), val_MAE=("val_MAE", "mean"),
        test_MAE=("test_MAE", "mean"), test_MAE_sd=("test_MAE", "std"), test_R2=("test_R2", "mean"), train_s=("train_s", "mean"), params=("params", "first")).reset_index()
base = wf[wf.fold == "main"].groupby(["dataset", "model"])["MAE"].agg(test_MAE="mean", test_MAE_sd="std").reset_index()
allm = pd.concat([base.assign(source="main notebook (exp 1)"), s3.assign(source="exp 3")])
pers = allm[allm.model == "Persistence"].set_index("dataset")["test_MAE"]
allm["skill"] = 1 - allm["test_MAE"] / allm["dataset"].map(pers)
allm["rank"] = allm.groupby("dataset")["test_MAE"].rank()
display(allm.sort_values(["dataset", "test_MAE"])[["dataset", "model", "source", "config", "test_MAE", "test_MAE_sd", "skill", "rank", "train_s"]].round(4))
allm.to_csv(os.path.join(R, "exp3_all_models.csv"), index=False)
rk = allm.pivot(index="model", columns="dataset", values="skill"); rk["mean skill"] = rk.mean(1)
display(rk.sort_values("mean skill", ascending=False).round(3))
fig, ax = plt.subplots(figsize=(10, 4.5)); rk.drop(columns="mean skill").sort_values("A").plot.barh(ax=ax)
ax.set_xlabel("test MAE skill vs persistence (5-seed mean)"); ax.set_title("All models, main split"); plt.tight_layout(); savefig("c05_all_models"); plt.show()
""")

# ------------------------------------------------------------------ Exp 4
md(r"""
## 4. Wider hyperparameter search and learning curves of every configuration (points 19, 20, 21)
Random search on validation (seed 42): 30 XGBoost configurations (depth, learning rate, `min_child_weight`, subsample, colsample, L1/L2 regularisation, window) and 10 + 6 (A) or 6 + 4 (B) configurations for the two LSTMs (1 or 2 layers, 32/64/128 units, dropout 0–0.3, batch 64/128/256, learning rate 3·10⁻⁴–10⁻², window). The best configuration of each model is evaluated once on test and compared with the grid of the main notebook.
""")
code(r"""
rs = pd.concat([pd.read_csv(os.path.join(R, f"exp4_log_{k}.csv")) for k in ("A", "B")])
best4 = {k: json.load(open(os.path.join(R, f"exp4_best_{k}.json"))) for k in ("A", "B")}
grid = {k: et.load_main_configs()[k] for k in ("A", "B")}
cmp_rows = []
for k in ("A", "B"):
    for m in ["XGBoost", "LSTM", "LSTM + Attention"]:
        cmp_rows.append({"dataset": k, "model": m, "grid val MAE (main notebook)": grid[k][m]["val_MAE"], "random search best val MAE": best4[k][m]["val_MAE"],
                         "random search test MAE": best4[k][m]["test_MAE"], "best config": best4[k][m]["params"],
                         "val MAE: median of the trials": rs[(rs.dataset == k) & (rs.model == m)]["val_MAE"].median()})
cmp4 = pd.DataFrame(cmp_rows); display(cmp4.round(4)); cmp4.to_csv(os.path.join(R, "exp4_comparison.csv"), index=False)
H4 = {k: json.load(open(os.path.join(R, f"exp4_histories_{k}.json"))) for k in ("A", "B")}
fig, axes = plt.subplots(2, 3, figsize=(18, 7.5))
for row, k in zip(axes, ("A", "B")):
    for a, m in zip(row, ["XGBoost", "LSTM", "LSTM + Attention"]):
        hs = [h for h in H4[k] if h["model"] == m]
        for i, h in enumerate(hs):
            c = plt.get_cmap("tab20")(i % 20)
            a.plot(h["val_loss"], color=c, lw=1); a.plot(h["loss"], color=c, lw=.7, ls=":")
        a.set_title(f"[{k}] {m}: {len(hs)} random configurations", fontsize=10); a.set_xlabel("tree" if m == "XGBoost" else "epoch")
        if m == "XGBoost": a.set_xscale("log")
        a.set_ylim(top=np.percentile([x for h in hs for x in h["val_loss"]], 95) * 1.2)
plt.tight_layout(); savefig("c06_random_search_learning_curves"); plt.show()
ov = []
for k in ("A", "B"):
    for h in H4[k]:
        v, t = np.array(h["val_loss"]), np.array(h["loss"]); b = int(np.argmin(v))
        ov.append({"dataset": k, "model": h["model"], "best epoch": b + 1, "epochs": len(v), "rise after best": v[b:].max() / v[b] - 1, "gap val/train at best": v[b] / t[b],
                   "dropout": h["params"].get("dropout"), "n_layers": h["params"].get("n_layers")})
ov = pd.DataFrame(ov)
display(ov.groupby(["dataset", "model"])[["best epoch", "rise after best", "gap val/train at best"]].median().round(3))
display(ov[ov.model != "XGBoost"].groupby(["dataset", "dropout"])[["rise after best", "gap val/train at best"]].median().round(3))
""")

# ------------------------------------------------------------------ Exp 5
md(r"""
## 5. Feature ablation, SHAP and the two leakage checks (points 6, 27, 28, 29)
XGBoost with the configuration of the main notebook, 3 seeds. Groups of the tabular input: past consumption (the W lags of the target, its last value and the window statistics), calendar, and the other measured variables (A: room sensors, weather/outside, lights; B: sub-meters, voltage/reactive power). SHAP values are the exact TreeSHAP contributions computed by XGBoost on the test set (in the unit of the model, the scaled log target); the permutation importance shuffles all the columns of a group together and measures the rise of the test MAE.
""")
code(r"""
ab = pd.concat([pd.read_csv(os.path.join(R, f"exp5_ablation_{k}.csv")) for k in ("A", "B")])
t5 = ab.groupby(["dataset", "variant"]).agg(n=("n features", "first"), val_MAE=("val_MAE", "mean"), test_MAE=("test_MAE", "mean"), sd=("test_MAE", "std"),
                                            peaks=("test MAE peaks", "mean"), sudden=("test MAE sudden", "mean"))
full = t5.xs("all features", level="variant")["test_MAE"]
t5["change vs all"] = t5["test_MAE"] / t5.index.get_level_values(0).map(full).values - 1
display(t5.sort_values(["dataset", "test_MAE"]).round(4)); t5.to_csv(os.path.join(R, "exp5_summary.csv"))
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, k in zip(axes[:2], ("A", "B")):
    g = pd.read_csv(os.path.join(R, f"exp5_shap_groups_{k}.csv")).set_index("group").sort_values("share all")
    g["share all"].plot.barh(ax=ax, color="tab:blue"); ax.set_title(f"[{k}] share of mean |SHAP| by group"); ax.set_xlabel("share")
pm = pd.concat([pd.read_csv(os.path.join(R, f"exp5_permutation_{k}.csv")).assign(dataset=k) for k in ("A", "B")])
pm["rel"] = pm["MAE increase"] / pm["dataset"].map(full.to_dict())
sns.barplot(data=pm, y="group", x="rel", hue="dataset", ax=axes[2], errorbar="sd"); axes[2].set_xlabel("relative rise of the test MAE when the group is shuffled")
plt.tight_layout(); savefig("c07_feature_importance"); plt.show()
for k in ("A", "B"):
    print(k, "top-10 columns by mean |SHAP|:", pd.read_csv(os.path.join(R, f"exp5_shap_columns_{k}.csv")).head(10)["feature"].tolist())
lk = pd.concat([pd.read_csv(os.path.join(R, f"exp5_leakage_{k}.csv")) for k in ("A", "B")])
display(lk.groupby(["dataset", "variant"])[["val_MAE", "test_MAE"]].agg(["mean", "std"]).round(4))
""")

# ------------------------------------------------------------------ Exp 6
md(r"""
## 6. Forecasting horizons (point 10)
Direct strategy: one model per horizon, trained to predict *y<sub>t+H</sub>* from the window ending at *t*. Same configurations as the main notebook. The seasonal naive baseline repeats the value of the same time the previous day.
""")
code(r"""
hz = pd.concat([pd.read_csv(os.path.join(R, f"exp6_horizons_{k}.csv")) for k in ("A", "B")])
h6 = hz.groupby(["dataset", "horizon_steps", "horizon", "model"])[["MAE", "RMSE", "R2", "MAE peaks"]].mean().reset_index()
p6 = h6[h6.model == "Persistence"].set_index(["dataset", "horizon_steps"])["MAE"]
h6["skill"] = 1 - h6["MAE"] / [p6[(d, h)] for d, h in zip(h6.dataset, h6.horizon_steps)]
display(h6.pivot_table(index=["dataset", "model"], columns="horizon_steps", values="MAE").round(3))
display(h6.pivot_table(index=["dataset", "model"], columns="horizon_steps", values="R2").round(3))
h6.to_csv(os.path.join(R, "exp6_summary.csv"), index=False)
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
for ax, k in zip(axes, ("A", "B")):
    for m, d in h6[h6.dataset == k].groupby("model"):
        ax.plot(d["horizon"], d["R2"], marker="o", label=m)
    ax.set_title(f"[{k}] R² by horizon"); ax.set_ylabel("R²"); ax.legend(fontsize=8)
plt.tight_layout(); savefig("c08_horizons"); plt.show()
""")

# ------------------------------------------------------------------ Exp 7
md(r"""
## 7. Loss functions and peak-oriented training (points 32, 33, 40)
All models of the main notebook minimise the MSE on the **log** of the consumption, which pulls the forecast towards the geometric mean and therefore under the peaks. Alternatives: MAE, Huber, quantile 0.9 (on the log), MSE on the **raw** scale, MSE with weight 5 on the training peaks (above the training P95), and an asymmetric loss where an under-prediction costs 3 times an over-prediction.
""")
code(r"""
ls7 = pd.concat([pd.read_csv(os.path.join(R, f"exp7_losses_{k}.csv")) for k in ("A", "B")])
cols = ["MAE", "RMSE", "R2", "MAE peaks", "bias peaks", "MAE sudden", "MAE low", "alert precision", "alert recall", "alert F1", "alert recall onset"]
t7 = ls7.groupby(["dataset", "model", "loss"])[cols].mean()
display(t7.round(3)); t7.to_csv(os.path.join(R, "exp7_summary.csv"))
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, k in zip(axes, ("A", "B")):
    d = t7.xs(k, level="dataset").reset_index()
    for mdl, mk in [("XGBoost", "o"), ("LSTM", "s")]:
        e = d[d.model == mdl]; ax.scatter(e["MAE"], e["MAE peaks"], marker=mk, s=40, label=mdl)
        for _, r in e.iterrows(): ax.annotate(r["loss"], (r["MAE"], r["MAE peaks"]), fontsize=6)
    ax.set_xlabel(f"overall MAE ({UNIT[k]})"); ax.set_ylabel(f"MAE on peaks ({UNIT[k]})"); ax.set_title(f"[{k}] trade-off: overall error vs error on peaks"); ax.legend()
plt.tight_layout(); savefig("c09_losses_tradeoff"); plt.show()
""")

# ------------------------------------------------------------------ Exp 8
md(r"""
## 8. Alert strategies (points 36–43)
An **onset** is an exceedance whose previous step is below the threshold: it must be *anticipated* (with a horizon of one step, the alert for the onset step is raised one step before it). A **continuation** follows an exceedance. Persistence copies the last value, so it can never anticipate an onset: its good F1 comes only from continuations (point 41). Episode-level view: an episode is *anticipated* if the alert is raised for its first step, *late* if the first alert comes later in the episode, *missed* otherwise. The decision thresholds are tuned on validation only.
""")
code(r"""
al = pd.concat([pd.read_csv(os.path.join(R, f"exp8_alerts_{k}.csv")) for k in ("A", "B")])
show = ["precision", "recall", "F1", "PR-AUC", "ROC-AUC", "recall onset", "recall continuation", "anticipated %", "late %", "missed %", "alerts", "exceedances"]
for k in ("A", "B"):
    print(f"[{k}] level P95"); display(al[(al.dataset == k) & (al.level == "P95")].set_index("strategy")[show].round(3))
best8 = al.loc[al.groupby(["dataset", "level"])["F1"].idxmax(), ["dataset", "level", "threshold", "test exceedance rate", "strategy", "precision", "recall", "F1", "recall onset"]]
display(best8.round(3))
bestonset = al.loc[al.groupby(["dataset", "level"])["recall onset"].idxmax(), ["dataset", "level", "strategy", "precision", "recall", "F1", "recall onset"]]
display(bestonset.round(3))
fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
for ax, k in zip(axes, ("A", "B")):
    d = al[(al.dataset == k) & (al.level == "P95")]
    ax.scatter(d["recall"], d["precision"], c=["tab:grey" if "Persistence" in s else ("tab:red" if "classifier" in s else ("tab:blue" if "XGBoost" in s else "tab:orange")) for s in d.strategy], s=50)
    for _, r in d.iterrows(): ax.annotate(r["strategy"].replace(" regression", "").replace("XGBoost", "XGB"), (r["recall"], r["precision"]), fontsize=6)
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title(f"[{k}] alert strategies, threshold P95 of validation")
plt.tight_layout(); savefig("c10_alert_strategies"); plt.show()
print(pd.read_csv(os.path.join(R, "exp8_seasonal_threshold_rates_B.csv")).round(3))
display(pd.read_csv(os.path.join(R, "exp8_seasonal_threshold_alerts_B.csv")).set_index(["model", "rule"])[["precision", "recall", "F1", "recall onset", "test exceedance rate"]].round(3))
""")

# ------------------------------------------------------------------ Exp 9
md(r"""
## 9. Prediction intervals (points 44, 45)
Nominal level 90 %. A good method reaches a coverage close to 90 % with narrow intervals (the *interval score* combines both: width + a penalty when the actual value falls outside; lower is better). Conformal methods are calibrated on the validation period, so their guarantee holds only if validation and test look alike.
""")
code(r"""
iv = pd.concat([pd.read_csv(os.path.join(R, f"exp9_intervals_{k}.csv")) for k in ("A", "B")])
display(iv.set_index(["dataset", "method"]).round(3))
""")

# ------------------------------------------------------------------ Exp 10
md(r"""
## 10. Robustness (point 46)
Perturbations applied to the test inputs only (the models are not retrained): Gaussian noise on the measured variables (standard deviation in units of the training standard deviation), missing steps replaced by the previous value, a group of sensors that fails (replaced by its training mean), and a change of behaviour (all the consumption multiplied by 1.2 or 0.8, so the errors are compared with the clean MAE × the same factor).
""")
code(r"""
rb = pd.concat([pd.read_csv(os.path.join(R, f"exp10_robustness_{k}.csv")) for k in ("A", "B")])
fac = rb["perturbation"].str.extract(r"x(\d\.\d)")[0].astype(float).fillna(1.0)
clean = rb[rb.perturbation == "clean"].set_index(["dataset", "model"])["MAE"]
rb["MAE rise vs clean (scaled)"] = rb["MAE"] / (fac * [clean[(d, m)] for d, m in zip(rb.dataset, rb.model)]) - 1
display(rb.pivot_table(index=["dataset", "perturbation"], columns="model", values="MAE rise vs clean (scaled)").round(3))
rb.to_csv(os.path.join(R, "exp10_summary.csv"), index=False)
""")

# ------------------------------------------------------------------ Exp 11
md(r"""
## 11. Other buildings (point 47)
Six clients of the UCI *ElectricityLoadDiagrams20112014* dataset (Portugal, 2012–2014, resampled to 1 h), drawn at random among the complete series. These are electricity clients of a utility, not necessarily dwellings, and the dataset has no variable other than consumption, so the models use only past consumption and the calendar. The configurations selected on B are transferred **without re-tuning**: this tests whether the protocol and the ranking generalise, not the best achievable score.
""")
code(r"""
mb = pd.read_csv(os.path.join(R, "exp11_more_buildings.csv"))
display(mb.pivot_table(index="client", columns="model", values="skill vs persistence").round(3))
mb["rank"] = mb.groupby("client")["MAE"].rank()
display(mb.groupby("model").agg(mean_skill=("skill vs persistence", "mean"), mean_rank=("rank", "mean"), wins=("rank", lambda r: int((r == 1).sum()))).sort_values("mean_rank").round(3))
""")

# ------------------------------------------------------------------ Exp 12
md(r"""
## 12. Deployment prototype: Spring Boot → FastAPI (points 48–52)
`inference_service/app.py` is a FastAPI prototype of the `ai-inference` microservice: it loads the saved models (XGBoost, LSTM, LSTM + attention, both datasets), rebuilds the features from the **raw** history sent by the client (log1p, calendar, scaling with the training scaler), predicts, and returns the forecast with its 90 % conformal interval, the alert threshold and the model version. `gateway/` is a Spring Boot 2.7 gateway (`POST /api/forecast`) that forwards the request to FastAPI, as in the architecture of the brief. `load_test.py` sends real request bodies of the test period with 1, 8 and 32 concurrent clients (1 uvicorn worker, same machine) and checks that the service returns the same forecast as the offline model.
""")
code(r"""
lt = pd.read_csv(os.path.join(R, "exp12_load_test.csv"))
display(lt.pivot_table(index=["chain", "building", "model"], columns="concurrency", values=["latency p50 (ms)", "latency p95 (ms)", "throughput (req/s)"]).round(1))
print("errors:", int(lt["errors"].sum()), "| parity max |API - offline|:", pd.read_csv(os.path.join(R, "exp12_parity.csv"))["abs diff"].max())
print(json.dumps(json.load(open(os.path.join(R, "exp12_example_response.json"))), indent=2))
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
for ax, col in zip(axes, ["latency p95 (ms)", "throughput (req/s)"]):
    d = lt[lt.building == "B"]
    for (ch, m), e in d.groupby(["chain", "model"]): ax.plot(e["concurrency"], e[col], marker="o", ls="-" if "gateway" in ch else "--", label=f"{m} ({'gateway' if 'gateway' in ch else 'direct'})")
    ax.set_xscale("log", base=2); ax.set_xlabel("concurrent clients"); ax.set_ylabel(col); ax.set_title(f"[B] {col}"); ax.legend(fontsize=7)
plt.tight_layout(); savefig("c11_load_test"); plt.show()
cost = pd.read_csv(os.path.join(et.ROOT, "results", "model_costs.csv")); display(cost.round(3))
psi = pd.read_csv(os.path.join(et.ROOT, "results", "psi_train_test.csv")); display(psi.groupby("dataset").head(5).round(3))
""")

md(r"""
## 14. Additions made after the supervisor's second review (article revision)
Four extra analyses requested in the revision report, computed by `experiments/exp14_cost_sensitivity.py`, `exp15_dlinear.py` and `exp16_revision_extras.py` (same split, same XGBoost configuration, seed 42 unless stated):
1. **Cost-ratio sensitivity of the alert rule** (missed : false alarm from 1:1 to 20:1), P90 and P95.
2. **DLinear baseline** (Zeng et al., AAAI 2023): moving-average decomposition of the target window and one linear map, 5 seeds.
3. **Previous-day and previous-week baselines** at one step.
4. **Adaptive conformal inference** (Gibbs and Candès, NeurIPS 2021) on the XGBoost residuals; gamma = 0 is plain split conformal.
""")
code(r"""
cs = pd.concat([pd.read_csv(os.path.join(R, f"exp14_cost_sensitivity_{k}.csv")) for k in "AB"])
print("Alert rule vs cost ratio (XGBoost regression score, tuned on validation):")
display(cs[cs.level == "P95"].drop(columns=["level"]).round(3))
dl = pd.concat([pd.read_csv(os.path.join(R, f"exp15_dlinear_{k}.csv")) for k in "AB"])
print("DLinear, 5 seeds (test MAE; Wh for A, kW for B):")
display(dl.groupby("dataset")[["val_MAE", "test_MAE", "test_RMSE", "test_R2"]].agg(["mean", "std"]).round(4))
ex = pd.concat([pd.read_csv(os.path.join(R, f"exp16_revision_extras_{k}.csv")) for k in "AB"])
print("Seasonal-naive baselines (test MAE, one step ahead):")
display(ex[ex["item"].str.startswith("baseline")].dropna(axis=1, how="all").round(4))
print("Adaptive conformal inference, nominal 90 % (gamma = 0 is split conformal):")
display(ex[ex["item"].str.startswith("ACI")].dropna(axis=1, how="all").round(4))
""")
md(r"""
**Reading.** (1) Raising the cost ratio buys earlier warnings at the price of more false alarms: on A the share of episodes anticipated goes from 10 % (1:1) to 53 % (20:1) while false alarms per true alert grow from 0.7 to 3.3; on B the 10:1 and 20:1 rules select the same threshold. (2) DLinear is competitive on A (24.88 Wh) and weaker on B (0.370 kW) because it ignores the other inputs. (3) Previous day / previous week are far worse than persistence at one step (A 52.5 / 52.8 Wh, B 0.513 / 0.555 kW). (4) Adaptive conformal inference keeps overall coverage at about 0.90 but does not repair the coverage during peaks (A 0.42 to 0.44 with gamma = 0.005, 0.51 with gamma = 0.02 and 16 % wider intervals; B unchanged at about 0.40; gamma = 0.02 gives unbounded intervals at some steps on B, hence the very large mean width).
""")

md(r"""
## 13. Synthesis (points 54, 55)
The summary table below is filled from the results above: the most accurate model (walk-forward, 5 seeds), the fastest, the most robust, the best for peak alerts, and the best calibrated uncertainty.
""")
code(r"""
s1 = summ.sort_values("mean_rank").groupby("dataset").head(3)[["dataset", "model", "mean_skill", "mean_rank", "wins"]]
display(s1.round(3))
cost_r = cost.groupby("model")[["latency 1 sample p50 (ms)", "file size (kB)"]].mean().sort_values("latency 1 sample p50 (ms)")
display(cost_r.round(3))
rob = rb[rb.perturbation != "clean"].groupby("model")["MAE rise vs clean (scaled)"].mean(); print("mean degradation under perturbations:", rob.round(3).to_dict())
print("best F1 / onset recall per dataset (P95):"); display(al[al.level == "P95"].sort_values("F1", ascending=False).groupby("dataset").head(2)[["dataset", "strategy", "precision", "recall", "F1", "recall onset"]].round(3))
print("intervals closest to 90 % coverage:"); display(iv.assign(gap=(iv["coverage (target 90 %)"] - .9).abs()).sort_values("gap").groupby("dataset").head(2)[["dataset", "method", "coverage (target 90 %)", "mean width", "interval score (Winkler)"]].round(3))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]): c["id"] = f"c{i:03d}"
json.dump(nb, open(os.path.join(ROOT, "EnergyTwin_Etape1_complements.ipynb"), "w", encoding="utf8"), indent=1, ensure_ascii=False)
print("cells:", len(cells))
