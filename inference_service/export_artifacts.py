"""Exports what the inference service needs next to the saved models: the full input scaler of each dataset
(mean / scale of every feature, fitted on the training period, same as the notebook) and a sample of test windows
used by the load test. Run after the main notebook (models/) and exp9 (models/<key>_conformal.json)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import energytwin_core as et
from sklearn.preprocessing import StandardScaler

for key in ("A", "B"):
    ds = et.make_dataset(key)
    meta = json.load(open(os.path.join(et.ROOT, "models", f"{key}_metadata.json")))
    assert meta["features"] == ds["features"]
    frame = ds["frame"].copy(); frame["y_log"] = np.log1p(frame[ds["target"]])
    a, b = ds["splits"]["train"]
    sc = StandardScaler().fit(frame[ds["features"]].iloc[a:b])
    assert np.allclose(sc.mean_[ds["idx_y"]], meta["target_log1p_mean"])
    json.dump({"features": ds["features"], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "target": ds["target"],
               "calendar": [f for f in ds["features"] if f.startswith(("hour_", "dow_", "doy_"))]},
              open(os.path.join(et.ROOT, "models", f"{key}_scaler.json"), "w"), indent=1)
    # 300 request bodies taken from the test period (raw values, as a client would send them)
    Wmax = max(v["W"] for v in meta["models"].values())
    rows = et.get_windows(ds, Wmax)["test"][2]
    raw_cols = [c for c in frame.columns if c not in ("y_log",) and not c.startswith(("hour_", "dow_", "doy_"))]
    rng = np.random.default_rng(0); pick = rng.choice(rows, 300, replace=False)
    bodies = []
    for j in pick:
        hist = frame.iloc[j - Wmax:j]
        bodies.append({"building_id": key, "timestamps": [t.isoformat() for t in hist.index],
                       "history": {c: hist[c].astype(float).round(12).tolist() for c in raw_cols}, "actual_next": float(ds["y_raw"][j]), "row": int(j)})
    json.dump(bodies, open(os.path.join(et.ROOT, "inference_service", f"sample_requests_{key}.json"), "w"))
    print(key, "scaler + 300 sample requests exported; W max =", Wmax)
