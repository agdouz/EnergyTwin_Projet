"""EnergyTwin Smart - ai-inference service (FastAPI). Prototype of the Etape 2 microservice, used to measure latency.

POST /predict   body: {building_id: "A"|"B", model: "xgboost"|"lstm"|"lstm_attention", timestamps: [...], history: {column: [...]}}
                history = the last W raw observations (oldest first) of the target and of every input variable.
GET  /health, GET /models
Run: python -m uvicorn app:app --port 8000   (from this folder)
"""
import os, json, time, hashlib
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
app = FastAPI(title="EnergyTwin ai-inference", version="1.0")
REG = {}


class PredictRequest(BaseModel):
    building_id: str
    model: str = "xgboost"
    timestamps: List[str]
    history: Dict[str, List[float]]


class PredictResponse(BaseModel):
    building_id: str
    model: str
    model_version: str
    issued_at: str
    prediction_for: str
    horizon_minutes: int
    predicted_consumption: float
    unit: str
    interval_90: List[float]
    alert_threshold: float
    alert: bool
    latency_ms: float


def _version(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:10]


@app.on_event("startup")
def load():
    import keras
    import energytwin_layers  # noqa: F401  (registers the custom attention layer)
    for key in ("A", "B"):
        meta = json.load(open(os.path.join(MODELS, f"{key}_metadata.json")))
        sc = json.load(open(os.path.join(MODELS, f"{key}_scaler.json")))
        conf = json.load(open(os.path.join(MODELS, f"{key}_conformal.json")))
        entry = {"meta": meta, "mean": np.array(sc["mean"], "float64"), "scale": np.array(sc["scale"], "float64"),
                 "features": sc["features"], "target": sc["target"], "conf": conf, "models": {}}
        for name, slug in [("XGBoost", "xgboost"), ("LSTM", "lstm"), ("LSTM + Attention", "lstm_attention")]:
            info = meta["models"][name]; path = os.path.join(ROOT, info["file"])
            if slug == "xgboost":
                m = xgb.XGBRegressor(); m.load_model(path)
            else:
                m = keras.models.load_model(path)
                m(np.zeros((1, info["W"], len(sc["features"])), "float32"), training=False)   # warm-up
            entry["models"][slug] = {"model": m, "W": info["W"], "version": f"{key}-{slug}-{_version(path)}"}
        REG[key] = entry


def features(entry, req: PredictRequest, W: int):
    ts = pd.to_datetime(req.timestamps[-W:])
    df = pd.DataFrame({k: np.asarray(v[-W:], float) for k, v in req.history.items()}, index=ts)
    df["y_log"] = np.log1p(df[entry["target"]])
    step = 10 if entry["meta"]["step_minutes"] == 10 else 60
    if step == 10:
        mod = ts.hour * 60 + ts.minute; df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440)
    else:
        df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * ts.hour / 24), np.cos(2 * np.pi * ts.hour / 24)
        df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * ts.dayofyear / 365.25), np.cos(2 * np.pi * ts.dayofyear / 365.25)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * ts.dayofweek / 7), np.cos(2 * np.pi * ts.dayofweek / 7)
    missing = [f for f in entry["features"] if f not in df.columns]
    if missing:
        raise HTTPException(422, f"missing variables in history: {missing}")
    X = ((df[entry["features"]].to_numpy("float64") - entry["mean"]) / entry["scale"]).astype("float32")[None]
    return X, ts[-1]


@app.get("/health")
def health():
    return {"status": "ok", "buildings": list(REG)}


@app.get("/models")
def models():
    return {k: {s: {"W": v["W"], "version": v["version"]} for s, v in e["models"].items()} for k, e in REG.items()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    if req.building_id not in REG:
        raise HTTPException(404, "unknown building")
    e = REG[req.building_id]
    if req.model not in e["models"]:
        raise HTTPException(404, "unknown model")
    mm = e["models"][req.model]; W = mm["W"]
    if len(req.timestamps) < W:
        raise HTTPException(422, f"history must contain at least W={W} steps")
    X, last = features(e, req, W)
    iy = e["features"].index("y_log")
    if req.model == "xgboost":
        yl = X[:, :, iy]
        tab = np.hstack([yl, X[:, -1, :], np.stack([yl.mean(1), yl.std(1), yl.min(1), yl.max(1)], 1)])
        z = float(mm["model"].predict(tab)[0])
    else:
        z = float(np.asarray(mm["model"](X, training=False)).ravel()[0])
    mu, sd = e["meta"]["target_log1p_mean"], e["meta"]["target_log1p_std"]
    step = e["meta"]["step_minutes"]; nxt = last + timedelta(minutes=step)
    q = e["conf"]["by_hour_q"][str(nxt.hour)]
    back = lambda v: float(np.expm1(v * sd + mu))
    pred = back(z); thr = e["meta"]["alert_threshold"]
    return PredictResponse(building_id=req.building_id, model=req.model, model_version=mm["version"],
                           issued_at=last.isoformat(), prediction_for=nxt.isoformat(), horizon_minutes=step,
                           predicted_consumption=pred, unit=e["meta"]["unit"], interval_90=[back(z - q), back(z + q)],
                           alert_threshold=thr, alert=pred > thr, latency_ms=1000 * (time.perf_counter() - t0))
