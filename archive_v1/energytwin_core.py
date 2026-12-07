"""EnergyTwin Smart - Etape 1: shared pipeline for the complementary experiments.

Same data preparation as EnergyTwin_Etape1_model_comparison.ipynb (v2): causal imputation of the Household gaps,
weather of the Appliances dataset lagged by 1 h, log1p target, scaler fitted on train only, sliding windows split by
the position of the target. Extended with: any split (walk-forward), any horizon, seeds, extra architectures, losses,
alert / statistics helpers.
"""
import os, json, time, random, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score
import xgboost as xgb

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "energydata_complete.csv")
HPC_PATH = os.path.join(ROOT, "data", "household_power_consumption.txt")
RES = os.path.join(ROOT, "results", "complements")
FIG = os.path.join(ROOT, "figures", "complements")
SEEDS = [42, 7, 123, 2024, 31337]
EPOCHS, BATCH = 40, 128
MODELS_DIR = os.path.join(ROOT, "models")
NJOBS = int(os.environ.get("OMP_NUM_THREADS", "-1"))      # CPU threads per process (run_all.sh limits it)
if os.environ.get("ET_SMOKE"):           # quick functional test of the scripts
    RES, FIG = os.path.join(ROOT, "..", "et_smoke", "res"), os.path.join(ROOT, "..", "et_smoke", "fig")
    MODELS_DIR = os.path.join(ROOT, "..", "et_smoke", "models"); SEEDS = [42, 7]; EPOCHS = 1
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
WEATHER_A = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint"]


def set_seed(seed):
    import keras
    random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)


# ----------------------------------------------------------------------------------------------- data
def load_A(weather_lag=6):
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).set_index("date").sort_index()
    d = df.drop(columns=["rv1", "rv2"]).copy()
    if weather_lag:
        d[WEATHER_A] = d[WEATHER_A].shift(weather_lag)
        d = d.iloc[weather_lag:]
    mod = d.index.hour * 60 + d.index.minute
    d["hour_sin"] = np.sin(2 * np.pi * mod / 1440); d["hour_cos"] = np.cos(2 * np.pi * mod / 1440)
    d["dow_sin"] = np.sin(2 * np.pi * d.index.dayofweek / 7); d["dow_cos"] = np.cos(2 * np.pi * d.index.dayofweek / 7)
    return d


def impute_causal(h, observed):
    pos = (~observed).groupby(observed.ne(observed.shift()).cumsum()).cumsum()
    out = h.copy()
    short = ~observed & (pos <= 3)
    out[short] = h.ffill()[short]
    while out.isna().any().any():
        out = out.fillna(out.shift(168))
    return out


_B_CACHE = {}
def load_B(imputation="causal"):
    if "raw" not in _B_CACHE:
        cache = os.path.join(ROOT, "data", "household_hourly.pkl")
        if os.path.exists(cache):
            _B_CACHE["raw"] = pd.read_pickle(cache)
        else:
            raw = pd.read_csv(HPC_PATH, sep=";", na_values="?", low_memory=False)
            raw.index = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S")
            raw = raw.drop(columns=["Date", "Time"]).astype("float32").sort_index()
            counts = raw["Global_active_power"].resample("1h").count()
            hpc = raw.resample("1h").mean()
            hpc[counts < 30] = np.nan
            hpc.to_pickle(cache)
            _B_CACHE["raw"] = hpc
    hpc = _B_CACHE["raw"]
    observed = hpc["Global_active_power"].notna()
    if imputation == "causal":
        f = impute_causal(hpc, observed)
    else:   # v1 of the notebook: linear interpolation of short gaps (uses the value AFTER the gap)
        gap_id = observed.ne(observed.shift()).cumsum()
        gap_len = (~observed).groupby(gap_id).transform("sum")
        short = ~observed & (gap_len <= 3)
        f = hpc.copy(); f[short] = hpc.interpolate(method="time")[short]
        while f.isna().any().any():
            f = f.fillna(f.shift(168))
    d = f.drop(columns=["Global_intensity"]).copy()
    for nm, v, per in [("hour", d.index.hour, 24), ("dow", d.index.dayofweek, 7), ("doy", d.index.dayofyear, 365.25)]:
        d[f"{nm}_sin"] = np.sin(2 * np.pi * v / per); d[f"{nm}_cos"] = np.cos(2 * np.pi * v / per)
    return d, observed.to_numpy()


SPEC = {"A": dict(name="Appliances (10 min)", target="Appliances", unit="Wh", step_min=10, change_thr=100),
        "B": dict(name="Household (1 h)", target="Global_active_power", unit="kW", step_min=60, change_thr=1.0)}


def make_dataset(key, frame=None, target_ok=None, bounds=(0.70, 0.85, 1.0), start=0.0, verbose=False):
    """bounds = (end of train, end of val, end of test) as fractions of the series; start = beginning of train."""
    sp = SPEC[key]
    if frame is None:
        frame, target_ok = (load_A(), None) if key == "A" else load_B()
    data = frame.copy()
    data["y_log"] = np.log1p(data[sp["target"]])
    features = [c for c in data.columns if c != sp["target"]]
    n = len(data)
    i0, i_tr, i_va, i_te = int(start * n), int(bounds[0] * n), int(bounds[1] * n), int(bounds[2] * n)
    scaler = StandardScaler().fit(data[features].iloc[i0:i_tr])
    X = scaler.transform(data[features]).astype("float32")
    idx_y = features.index("y_log")
    ok = np.ones(n, bool) if target_ok is None else np.asarray(target_ok, bool)
    y_raw = data[sp["target"]].to_numpy(dtype=float)
    ds = dict(key=key, **sp, index=data.index, features=features, n=n, X=X, y=X[:, idx_y].copy(), idx_y=idx_y,
              y_mean=scaler.mean_[idx_y], y_std=scaler.scale_[idx_y], y_raw=y_raw, ok=ok,
              splits={"train": (i0, i_tr), "val": (i_tr, i_va), "test": (i_va, i_te)}, cache={}, frame=frame, target_ok=target_ok)
    va = y_raw[i_tr:i_va][ok[i_tr:i_va]]
    ds["thr"] = float(np.percentile(va, 95)); ds["q_low"] = float(np.percentile(va, 25))
    if verbose:
        for s, (a, b) in ds["splits"].items():
            print(f"  [{key}] {s:5s}: {data.index[a]} -> {data.index[b-1]} ({b-a} rows)")
    return ds


def to_unit(ds, z):
    return np.expm1(np.asarray(z).ravel() * ds["y_std"] + ds["y_mean"])


def from_unit(ds, y):
    return (np.log1p(np.asarray(y)) - ds["y_mean"]) / ds["y_std"]


def get_windows(ds, W, H=1):
    if (W, H) in ds["cache"]:
        return ds["cache"][W, H]
    win = np.lib.stride_tricks.sliding_window_view(ds["X"], W, axis=0).transpose(0, 2, 1)
    k = np.arange(ds["n"] - W - H + 1)
    j = k + W - 1 + H
    out = {}
    for name, (a, b) in ds["splits"].items():
        m = (j >= a) & (j < b) & ds["ok"][j]
        # the first target of each split must be reachable by every W used in the study (max 288 / 72 steps)
        out[name] = (np.ascontiguousarray(win[k[m]]), ds["y"][j[m]], j[m])
    ds["cache"][W, H] = out
    return out


def tabular(ds, Xw):
    ylags = Xw[:, :, ds["idx_y"]]
    st = np.stack([ylags.mean(1), ylags.std(1), ylags.min(1), ylags.max(1)], axis=1)
    return np.hstack([ylags, Xw[:, -1, :], st])


def tab_groups(ds, W):
    """Column groups of the tabular matrix, for the feature ablation / importance."""
    F = ds["features"]; cols = [f"y_lag{W - i}" for i in range(W)] + [f"{f}@t" for f in F] + ["y_mean", "y_std", "y_min", "y_max"]
    def grp(f):
        if f == "y_log": return "last value of the target"
        if f.startswith(("hour_", "dow_", "doy_")): return "calendar"
        if ds["key"] == "A":
            if f in WEATHER_A or f in ("T6", "RH_6"): return "weather / outside"
            if f == "lights": return "lights"
            return "room sensors"
        if f.startswith("Sub_metering"): return "sub-meters"
        return "voltage / reactive power"
    g = ["target lags"] * W + [grp(f) for f in F] + ["window statistics"] * 4
    return cols, np.array(g)


def reg_metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R2": r2_score(y, p)}


def regime_masks(ds, rows):
    y = ds["y_raw"][rows]; prev = ds["y_raw"][rows - 1]
    return {"low": y <= ds["q_low"], "normal": (y > ds["q_low"]) & (y <= ds["thr"]), "peaks": y > ds["thr"],
            "sudden": np.abs(y - prev) > ds["change_thr"]}


def alert_metrics(actual, score, thr_score, prev_actual_above=None):
    pa = score > thr_score
    tp, fp, fn = int((pa & actual).sum()), int((pa & ~actual).sum()), int((~pa & actual).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"alerts": int(pa.sum()), "exceedances": int(actual.sum()), "precision": prec, "recall": rec,
           "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    if actual.any() and not actual.all():
        out["ROC-AUC"] = roc_auc_score(actual, score); out["PR-AUC"] = average_precision_score(actual, score)
    if prev_actual_above is not None:
        on, co = actual & ~prev_actual_above, actual & prev_actual_above
        out["recall onset"] = (pa & on).sum() / max(on.sum(), 1); out["recall continuation"] = (pa & co).sum() / max(co.sum(), 1)
        out["onsets"] = int(on.sum())
    return out


# ----------------------------------------------------------------------------------------------- statistics
def dm_test(loss_a, loss_b, h=1):
    """Diebold-Mariano test on the loss differential d = loss_a - loss_b (Newey-West variance, Harvey correction).
    Negative statistic: model a has the lower loss."""
    d = np.asarray(loss_a) - np.asarray(loss_b); T = len(d); dm = d.mean()
    L = max(h - 1, int(np.ceil(T ** (1 / 3))))
    dc = d - dm
    gamma = [np.dot(dc[k:], dc[:T - k]) / T for k in range(L + 1)]
    var = gamma[0] + 2 * sum((1 - k / (L + 1)) * gamma[k] for k in range(1, L + 1))
    stat = dm / np.sqrt(var / T)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)


def block_bootstrap_ci(x, block, n_boot=2000, seed=0, func=np.mean):
    """95 % CI of func(x) with a moving-block bootstrap (keeps the autocorrelation of the errors)."""
    rng = np.random.default_rng(seed); x = np.asarray(x); T = len(x); nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :T]
    vals = np.array([func(x[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


# ----------------------------------------------------------------------------------------------- deep models
_LAYERS = {}
def _register():
    if _LAYERS:
        return _LAYERS
    import keras
    from keras import layers

    @keras.saving.register_keras_serializable(package="et")
    class TemporalAttention(layers.Layer):
        """Additive (Bahdanau-style) attention: e_t = v^T tanh(W h_t + b), alpha = softmax(e), c = sum alpha_t h_t."""
        def __init__(self, units, **kw):
            super().__init__(**kw); self.units = units
            self.proj = layers.Dense(units, activation="tanh"); self.score = layers.Dense(1, use_bias=False)
        def call(self, h):
            alpha = keras.ops.softmax(self.score(self.proj(h)), axis=1)
            return keras.ops.sum(alpha * h, axis=1), keras.ops.squeeze(alpha, -1)
        def get_config(self):
            return {**super().get_config(), "units": self.units}

    @keras.saving.register_keras_serializable(package="et")
    class MultiplicativeAttention(layers.Layer):
        """Multiplicative (Luong 'general') attention, query = last hidden state: e_t = h_last^T W h_t / sqrt(d)."""
        def __init__(self, units, **kw):
            super().__init__(**kw); self.units = units; self.Wq = layers.Dense(units, use_bias=False)
        def call(self, h):
            q = self.Wq(h[:, -1, :])
            e = keras.ops.sum(h * q[:, None, :], axis=-1) / np.sqrt(self.units)
            alpha = keras.ops.softmax(e, axis=1)
            return keras.ops.sum(alpha[:, :, None] * h, axis=1), alpha
        def get_config(self):
            return {**super().get_config(), "units": self.units}

    @keras.saving.register_keras_serializable(package="et")
    class PositionalEncoding(layers.Layer):
        def call(self, x):
            W, d = x.shape[1], x.shape[2]
            pos = np.arange(W)[:, None]; i = np.arange(d)[None, :]
            ang = pos / np.power(10000, (2 * (i // 2)) / d)
            pe = np.where(i % 2 == 0, np.sin(ang), np.cos(ang)).astype("float32")
            return x + pe[None]

    _LAYERS.update(TemporalAttention=TemporalAttention, MultiplicativeAttention=MultiplicativeAttention,
                   PositionalEncoding=PositionalEncoding)
    return _LAYERS


def _head(x, layers, dropout=0.2):
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation="relu")(x)
    return layers.Dense(1)(x)


def build_nn(kind, W, F, units=64, lr=1e-3, dropout=0.2, n_layers=1, loss="mse", heads=4):
    """kind in: lstm, gru, att_add (LSTM + additive attention + last state, = notebook), att_add_ctx (context only),
    att_mul (multiplicative), att_mha (multi-head), cnn_lstm, tcn, transformer, nbeats."""
    import keras
    from keras import layers
    L = _register()
    inp = keras.Input((W, F)); attn = None
    if kind in ("lstm", "gru"):
        R = layers.LSTM if kind == "lstm" else layers.GRU
        x = inp
        for i in range(n_layers):
            x = R(units, return_sequences=i < n_layers - 1)(x)
        out = _head(x, layers, dropout)
    elif kind.startswith("att_"):
        h = inp
        for i in range(n_layers):
            h = layers.LSTM(units, return_sequences=True)(h)
        last = h[:, -1, :]
        if kind in ("att_add", "att_add_ctx"):
            ctx, alpha = L["TemporalAttention"](units, name="attention")(h)
        elif kind == "att_mul":
            ctx, alpha = L["MultiplicativeAttention"](units, name="attention")(h)
        else:   # multi-head attention, query = last hidden state
            mha = layers.MultiHeadAttention(num_heads=heads, key_dim=max(units // heads, 4), name="attention")
            ctx, alpha = mha(last[:, None, :], h, return_attention_scores=True)
            ctx = ctx[:, 0, :]; alpha = keras.ops.mean(alpha[:, :, 0, :], axis=1)
        x = ctx if kind == "att_add_ctx" else layers.Concatenate()([ctx, last])
        out = _head(x, layers, dropout); attn = alpha
    elif kind == "cnn_lstm":
        x = layers.Conv1D(units, 3, padding="causal", activation="relu")(inp)
        x = layers.Conv1D(units, 3, padding="causal", activation="relu")(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.LSTM(units)(x)
        out = _head(x, layers, dropout)
    elif kind == "tcn":     # residual stack of dilated causal convolutions
        x = layers.Conv1D(units, 1)(inp)
        d = 1
        while d < W:
            y = layers.Conv1D(units, 3, padding="causal", dilation_rate=d, activation="relu")(x)
            y = layers.Dropout(0.1)(y)
            y = layers.Conv1D(units, 3, padding="causal", dilation_rate=d, activation="relu")(y)
            x = layers.Add()([x, y]); d *= 2
        out = _head(x[:, -1, :], layers, dropout)
    elif kind == "transformer":
        x = layers.Dense(units)(inp); x = L["PositionalEncoding"]()(x)
        for _ in range(max(n_layers, 2)):
            a = layers.MultiHeadAttention(num_heads=heads, key_dim=units // heads, dropout=0.1)(x, x)
            x = layers.LayerNormalization()(x + a)
            f = layers.Dense(2 * units, activation="relu")(x); f = layers.Dense(units)(f)
            x = layers.LayerNormalization()(x + f)
        out = _head(layers.Concatenate()([layers.GlobalAveragePooling1D()(x), x[:, -1, :]]), layers, dropout)
    elif kind == "nbeats":  # N-BEATS (generic blocks, doubly residual) on the flattened window
        x = layers.Flatten()(inp); back = x; fc = None
        for _ in range(3):
            hb = back
            for _ in range(4):
                hb = layers.Dense(4 * units, activation="relu")(hb)
            b = layers.Dense(W * F)(hb); f = layers.Dense(1)(hb)
            back = layers.Subtract()([back, b]); fc = f if fc is None else layers.Add()([fc, f])
        out = fc
    else:
        raise ValueError(kind)
    model = keras.Model(inp, out, name=kind)
    lossf = {"mse": "mse", "mae": "mae", "huber": keras.losses.Huber(delta=1.0)}[loss] if isinstance(loss, str) else loss
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=lossf)
    model.attn_model = keras.Model(inp, attn) if attn is not None else None
    return model


def fit_nn(kind, seed, Xtr, ytr, Xva, yva, sample_weight=None, epochs=EPOCHS, batch=BATCH, **kw):
    import keras
    set_seed(seed)
    model = build_nn(kind, Xtr.shape[1], Xtr.shape[2], **kw)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    t0 = time.perf_counter()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=batch, callbacks=cbs, verbose=0,
                  sample_weight=sample_weight)
    return model, h.history, time.perf_counter() - t0


def nn_predict(model, X):
    return model.predict(X, batch_size=1024, verbose=0).ravel()


# ----------------------------------------------------------------------------------------------- tabular models
def fit_tab(name, p, seed, Xtr, ytr, Xva, yva, sample_weight=None, **extra):
    t0 = time.perf_counter(); hist = None
    if name == "Ridge":
        m = Ridge(alpha=p["alpha"]).fit(Xtr, ytr, sample_weight=sample_weight)
    elif name == "Random Forest":
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=NJOBS, random_state=seed, **p).fit(Xtr, ytr, sample_weight=sample_weight)
    elif name == "XGBoost":
        q = dict(n_estimators=2000, subsample=0.8, colsample_bytree=0.5, min_child_weight=5, tree_method="hist",
                 early_stopping_rounds=50, n_jobs=NJOBS, random_state=seed); q.update(p); q.update(extra)
        m = xgb.XGBRegressor(**q)
        m.fit(Xtr, ytr, sample_weight=sample_weight, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
        r = m.evals_result(); k = list(r["validation_0"].keys())[0]
        hist = {"loss": r["validation_0"][k], "val_loss": r["validation_1"][k]}
    elif name == "LightGBM":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, min_child_samples=20,
                              random_state=seed, n_jobs=NJOBS, verbose=-1, **p)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
    elif name == "CatBoost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=2000, random_seed=seed, verbose=0, early_stopping_rounds=50, thread_count=NJOBS, **p)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
    else:
        raise ValueError(name)
    return m, hist, time.perf_counter() - t0


def load_main_configs():
    """Configurations selected in the main notebook (models/X_metadata.json)."""
    out = {}
    for key in ("A", "B"):
        meta = json.load(open(os.path.join(MODELS_DIR, f"{key}_metadata.json")))
        out[key] = {m: {"W": v["W"], "params": v["params"], "val_MAE": v["val_MAE"]} for m, v in meta["models"].items()}
    return out


def save_json(obj, name):
    json.dump(obj, open(os.path.join(RES, name), "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
