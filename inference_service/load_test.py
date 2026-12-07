"""Point 49: latency, throughput and concurrent access of the prototype Spring Boot -> FastAPI chain.
Starts the FastAPI service (uvicorn, 1 worker) and, if built, the Spring Boot gateway; sends real request bodies from the
test period at several concurrency levels; checks that the service returns the same forecast as the offline model.
Usage: python load_test.py
"""
import os, sys, json, time, subprocess, asyncio, statistics
import numpy as np, pandas as pd, httpx

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
PY = sys.executable
JAR = os.path.join(ROOT, "gateway", "target", "forecast-gateway-1.0.0.jar")
OUT = os.path.join(ROOT, "results", "complements")
procs = []

def wait(url, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(url, timeout=2).status_code == 200: return True
        except Exception: pass
        time.sleep(1)
    raise RuntimeError(f"{url} did not start")

env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")
procs.append(subprocess.Popen([PY, "-m", "uvicorn", "app:app", "--port", "8000", "--log-level", "warning"], cwd=HERE, env=env,
                              stdout=open(os.path.join(HERE, "uvicorn.log"), "w"), stderr=subprocess.STDOUT))
wait("http://127.0.0.1:8000/health")
targets = {"FastAPI direct": "http://127.0.0.1:8000/predict"}
if os.path.exists(JAR):
    procs.append(subprocess.Popen(["java", "-jar", JAR], stdout=open(os.path.join(HERE, "gateway.log"), "w"), stderr=subprocess.STDOUT))
    wait("http://127.0.0.1:8080/api/health")
    targets["Spring Boot gateway -> FastAPI"] = "http://127.0.0.1:8080/api/forecast"

bodies = {k: json.load(open(os.path.join(HERE, f"sample_requests_{k}.json"))) for k in ("A", "B")}

async def run(url, key, model, conc, n):
    lat, srv, errors = [], [], 0
    reqs = [dict(bodies[key][i % len(bodies[key])], model=model) for i in range(n)]
    for r in reqs: r.pop("actual_next", None); r.pop("row", None)
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=conc, max_keepalive_connections=conc)) as cl:
        async def one(b):
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await cl.post(url, json=b); r.raise_for_status()
                    lat.append(1000 * (time.perf_counter() - t0)); srv.append(r.json()["latency_ms"])
                except Exception:
                    errors += 1
        for b in reqs[:10]: await one(b)                     # warm-up
        lat.clear(); srv.clear()
        t0 = time.perf_counter(); await asyncio.gather(*[one(b) for b in reqs]); dt = time.perf_counter() - t0
    return {"requests": n, "errors": errors, "throughput (req/s)": len(lat) / dt, "latency p50 (ms)": np.percentile(lat, 50),
            "latency p95 (ms)": np.percentile(lat, 95), "latency p99 (ms)": np.percentile(lat, 99), "server compute p50 (ms)": np.median(srv)}

rows = []
try:
    for tname, url in targets.items():
        for key in ("A", "B"):
            for model in ("xgboost", "lstm", "lstm_attention"):
                for conc in (1, 8, 32):
                    r = asyncio.run(run(url, key, model, conc, 400 if conc > 1 else 200))
                    rows.append({"chain": tname, "building": key, "model": model, "concurrency": conc, **r})
                    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "exp12_load_test.csv"), index=False)
    # Parity: forecast of the service == forecast of the offline model, and an example response
    import energytwin_core as et, xgboost as xgb
    par = []
    for key in ("A", "B"):
        ds = et.make_dataset(key); meta = json.load(open(os.path.join(ROOT, "models", f"{key}_metadata.json")))
        W = meta["models"]["XGBoost"]["W"]; w = et.get_windows(ds, W)["test"]; pos = {int(j): i for i, j in enumerate(w[2])}
        m = xgb.XGBRegressor(); m.load_model(os.path.join(ROOT, meta["models"]["XGBoost"]["file"]))
        for b in bodies[key][:50]:
            off = float(et.to_unit(ds, m.predict(et.tabular(ds, w[0][[pos[b["row"]]]])))[0])
            rb = dict(b, model="xgboost"); rb.pop("actual_next"); rb.pop("row")
            api = httpx.post(targets["FastAPI direct"], json=rb).json()
            par.append({"building": key, "offline": off, "api": api["predicted_consumption"], "abs diff": abs(off - api["predicted_consumption"])})
        example = api
    par = pd.DataFrame(par); par.to_csv(os.path.join(OUT, "exp12_parity.csv"), index=False)
    print("max |API - offline| =", par["abs diff"].max())
    json.dump(example, open(os.path.join(OUT, "exp12_example_response.json"), "w"), indent=2)
    print(json.dumps(example, indent=2))
finally:
    for p in procs: p.terminate()
