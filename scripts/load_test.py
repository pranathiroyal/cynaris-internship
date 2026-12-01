"""Load test: 50 concurrent clients against a running API server.

Scenarios (each with exactly `--concurrency` clients in flight at all times):
  * symptoms_explain   POST /predict/symptoms  (random 3-6 symptoms, SHAP on)
  * clinical_explain   POST /predict/clinical  (random vitals, SHAP on)
  * symptoms_no_shap   POST /predict/symptoms  (explain=false, isolates SHAP cost)
  * mixed              all of the above + /triage + /health, round-robin

Usage:
    uvicorn disease_predictor.api.main:app --app-dir src --port 8000 [--workers 4]
    python scripts/load_test.py --url http://127.0.0.1:8000 --label 1-worker
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from disease_predictor import config  # noqa: E402

RNG = random.Random(42)


def clinical_payload() -> dict:
    flags = {
        k: RNG.randint(0, 1)
        for k in ("fever", "cough", "fatigue", "breathlessness", "chest_pain", "nausea", "headache")
    }
    return {
        "age": RNG.randint(18, 75),
        **flags,
        "bmi": round(RNG.uniform(18, 35), 1),
        "bp_systolic": RNG.randint(100, 160),
        "bp_diastolic": RNG.randint(65, 100),
        "spo2": RNG.randint(88, 99),
        "glucose_mg_dl": RNG.randint(70, 250),
        "hba1c": round(RNG.uniform(4.0, 8.0), 1),
    }


def build_requests(vocab: list[str]) -> dict:
    def sym(explain=True):
        return ("POST", "/predict/symptoms", {"symptoms": RNG.sample(vocab, RNG.randint(3, 6)), "explain": explain})

    return {
        "symptoms_explain": lambda: sym(True),
        "clinical_explain": lambda: ("POST", "/predict/clinical", clinical_payload()),
        "symptoms_no_shap": lambda: sym(False),
        "mixed": lambda: RNG.choice(
            [
                sym(True),
                ("POST", "/predict/clinical", clinical_payload()),
                ("POST", "/triage", {"text": "Age:45 Fever:1 SpO2:93 BP:128/82"}),
                ("GET", "/health", None),
            ]
        ),
    }


async def run_scenario(client: httpx.AsyncClient, make_request, total: int, concurrency: int) -> dict:
    latencies, server_ms, errors = [], [], 0
    queue: asyncio.Queue = asyncio.Queue()
    for _ in range(total):
        queue.put_nowait(make_request())

    async def worker():
        nonlocal errors
        while True:
            try:
                method, path, body = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            t0 = time.perf_counter()
            try:
                r = await client.request(method, path, json=body)
                ok = r.status_code == 200
                if ok:
                    server_ms.append(float(r.headers.get("X-Process-Time-ms", "nan")))
            except httpx.HTTPError:
                ok = False
            latencies.append((time.perf_counter() - t0) * 1000)
            errors += not ok

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - start
    q = statistics.quantiles(latencies, n=100)
    return {
        "requests": total,
        "concurrency": concurrency,
        "errors": errors,
        "error_rate": errors / total,
        "wall_seconds": round(wall, 2),
        "throughput_rps": round(total / wall, 1),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 1),
            "p50": round(q[49], 1),
            "p90": round(q[89], 1),
            "p95": round(q[94], 1),
            "p99": round(q[98], 1),
            "max": round(max(latencies), 1),
        },
        "server_processing_ms_p50": round(statistics.median(server_ms), 1) if server_ms else None,
    }


async def main_async(args) -> dict:
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.url, timeout=60, limits=limits) as client:
        vocab = (await client.get("/symptoms")).json()["symptoms"]
        scenarios = build_requests(vocab)
        for make in scenarios.values():  # warm-up: load caches / JIT paths
            await run_scenario(client, make, 20, 5)
        results = {}
        for name, make in scenarios.items():
            res = await run_scenario(client, make, args.requests, args.concurrency)
            results[name] = res
            lat = res["latency_ms"]
            print(
                f"  {name:<18} {res['throughput_rps']:>7} req/s  p50={lat['p50']:>7} ms  "
                f"p95={lat['p95']:>7} ms  p99={lat['p99']:>7} ms  errors={res['errors']}"
            )
        return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--label", default="default", help="name for this server setup, e.g. '1-worker'")
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--requests", type=int, default=500, help="requests per scenario")
    args = p.parse_args()
    print(f"Load test [{args.label}] {args.url}: {args.concurrency} concurrent, {args.requests} requests/scenario")
    results = asyncio.run(main_async(args))

    out = config.REPORTS_DIR / "load_test_results.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data[args.label] = {"url": args.url, "results": results}
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved {out} [{args.label}]")


if __name__ == "__main__":
    main()
