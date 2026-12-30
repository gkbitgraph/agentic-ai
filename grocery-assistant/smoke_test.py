#!/usr/bin/env python3
"""Smoke test for the grocery shopping assistant.

Default (no tokens spent):
  1. Start the API, check /health, /catalog and the /recommend schema.
  2. Run the grounding check + retry logic against a fake model, offline.

  python smoke_test.py          # no-token checks
  python smoke_test.py --live   # also call /recommend for real (uses OPENAI_API_KEY)
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

WORKDIR = Path(__file__).resolve().parent
REQUEST_FIELDS = {"request", "max_items", "model", "temperature", "force_bad", "include_trace"}
RESPONSE_FIELDS = {
    "recommendations",
    "summary",
    "confidence",
    "needs_clarification",
    "basket_total",
    "tokens_used",
    "model",
    "temperature",
    "latency_ms",
    "cost_usd",
    "attempts",
    "trace",
}


def check(ok: bool, detail: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {detail}")
    return ok


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_up(base: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    return False


# --------------------------------------------------------------------------- #
# 1. Running server (no tokens)
# --------------------------------------------------------------------------- #


def server_checks(base: str) -> bool:
    ok = True
    health = httpx.get(f"{base}/health", timeout=5).json()
    ok &= check(health.get("status") == "ok", f"/health {health}")

    products = httpx.get(f"{base}/catalog", timeout=5).json()
    ids = [p["id"] for p in products]
    ok &= check(len(products) > 0, f"/catalog returns {len(products)} products")
    ok &= check(len(ids) == len(set(ids)), "product ids are unique")
    ok &= check(all(p["price"] > 0 for p in products), "every product has a positive price")
    ok &= check(any(not p["in_stock"] for p in products), "catalog has out-of-stock items to test against")

    produce = httpx.get(f"{base}/catalog", params={"category": "produce"}, timeout=5).json()
    ok &= check(produce and all(p["category"] == "Produce" for p in produce), f"category filter: {len(produce)} produce")

    schemas = httpx.get(f"{base}/openapi.json", timeout=5).json()["components"]["schemas"]
    got_req = set(schemas["RecommendRequest"]["properties"])
    got_resp = set(schemas["RecommendResponse"]["properties"])
    ok &= check(got_req == REQUEST_FIELDS, f"RecommendRequest fields {sorted(got_req)}")
    ok &= check(got_resp == RESPONSE_FIELDS, f"RecommendResponse fields {sorted(got_resp)}")

    status = httpx.post(f"{base}/recommend", json={"request": "", "max_items": 5}, timeout=5).status_code
    ok &= check(status == 422, f"empty request rejected before any model call (HTTP {status})")
    return ok


# --------------------------------------------------------------------------- #
# 2. Grounding + retry logic with a fake model (no tokens)
# --------------------------------------------------------------------------- #


class FakeClient:
    """Stands in for OpenAI: returns scripted ModelRecommendation objects in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self.parse))

    def parse(self, **kwargs):
        self.calls += 1
        rec = self.outputs.pop(0)
        message = SimpleNamespace(parsed=rec, content=rec.model_dump_json() if rec else "", refusal=None)
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def offline_checks() -> bool:
    os.environ.setdefault("OPENAI_API_KEY", "sk-smoke-test-placeholder")
    sys.path.insert(0, str(WORKDIR))
    from fastapi.testclient import TestClient

    import main

    in_stock = [p.id for p in main.CATALOG.values() if p.in_stock]
    out_of_stock = next(p.id for p in main.CATALOG.values() if not p.in_stock)

    def rec(ids, clarify=False):
        return main.ModelRecommendation(
            picks=[main.Pick(product_id=i, reason="test") for i in ids],
            summary="test summary",
            confidence=0.9,
            needs_clarification=clarify,
        )

    client = TestClient(main.app)

    def run(outputs, max_items=3):
        main._client = FakeClient(outputs)
        r = client.post("/recommend", json={"request": "test", "max_items": max_items})
        return r.status_code, r.json(), main._client.calls

    ok = True
    good = in_stock[:3]
    status, data, calls = run([rec(good)])
    expected_total = round(sum(main.CATALOG[i].price for i in good), 2)
    ok &= check(status == 200 and calls == 1, f"valid picks pass first time (HTTP {status}, {calls} call)")
    ok &= check(data["basket_total"] == expected_total, f"basket total from catalog prices: ${data['basket_total']}")

    status, data, calls = run([rec(["P999", *good[:2]]), rec(good)])
    steps = [(a["step"], a["ok"]) for a in data["attempts"]]
    ok &= check(calls == 2 and steps[0][1] is False and steps[1][1] is True, f"invented id P999 -> retry: {steps}")
    ok &= check("P999 is not in the catalog" in data["attempts"][0]["validation_error"], "problem names the bad id")

    status, data, calls = run([rec([out_of_stock]), rec(good)])
    ok &= check("out of stock" in data["attempts"][0]["validation_error"], f"out-of-stock {out_of_stock} caught")

    status, data, calls = run([rec([good[0], good[0]]), rec(good)])
    ok &= check("more than once" in data["attempts"][0]["validation_error"], "duplicate pick caught")

    status, data, calls = run([rec(in_stock[:5]), rec(good)], max_items=3)
    ok &= check("maximum is 3" in data["attempts"][0]["validation_error"], "too many picks caught")

    status, data, calls = run([rec(["P999", good[0]]), rec(["P998", good[1], out_of_stock])])
    kept = [i["product_id"] for i in data["recommendations"]]
    ok &= check(
        status == 200 and kept == [good[1]] and data["attempts"][-1]["step"] == "filtered_invalid_picks",
        f"still bad after retry -> keep only valid picks {kept}",
    )

    status, data, calls = run([rec([], clarify=True)])
    ok &= check(status == 200 and data["needs_clarification"] and calls == 1, "vague request: clarification, no retry")
    return ok


# --------------------------------------------------------------------------- #
# 3. Live calls (optional, spends tokens)
# --------------------------------------------------------------------------- #


def live_checks(base: str) -> bool:
    catalog = {p["id"]: p for p in httpx.get(f"{base}/catalog", timeout=5).json()}
    ok = True

    r = httpx.post(f"{base}/recommend", json={"request": "I'm making tacos for 4 people", "max_items": 5}, timeout=120)
    data = r.json()
    items = data.get("recommendations", [])
    ok &= check(r.status_code == 200, f"tacos: HTTP {r.status_code}")
    ok &= check(0 < len(items) <= 5, f"tacos: {len(items)} items: {[i['name'] for i in items]}")
    ok &= check(all(i["product_id"] in catalog and catalog[i["product_id"]]["in_stock"] for i in items), "all real, in stock")
    print(f"  cost ${data.get('cost_usd')} | tokens {data.get('tokens_used')} | basket ${data.get('basket_total')}")

    r = httpx.post(
        f"{base}/recommend",
        json={"request": "Quick vegan lunch", "max_items": 4, "force_bad": True},
        timeout=120,
    )
    attempts = r.json().get("attempts", [])
    ok &= check(r.status_code == 200, f"force_bad: HTTP {r.status_code}")
    ok &= check(
        bool(attempts) and not attempts[0]["ok"] and attempts[-1]["ok"],
        f"force_bad attempts: {[(a['step'], a['ok']) for a in attempts]}",
    )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="also call /recommend against OpenAI (spends tokens)")
    args = parser.parse_args()

    results: list[tuple[str, bool]] = []
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    if not args.live:
        env.setdefault("OPENAI_API_KEY", "sk-smoke-test-placeholder")

    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=WORKDIR,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            print("=== Server checks (no tokens) ===")
            if not wait_up(base):
                check(False, f"server did not start on {base}")
                log.seek(0)
                print("\n".join("    " + line for line in log.read().splitlines()[-10:]))
                return 1
            results.append(("Server checks", server_checks(base)))

            print("\n=== Grounding + retry with a fake model (no tokens) ===")
            results.append(("Grounding + retry", offline_checks()))

            if args.live:
                print("\n=== Live /recommend calls (spends tokens) ===")
                results.append(("Live calls", live_checks(base)))
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    print("\n" + "=" * 40)
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
