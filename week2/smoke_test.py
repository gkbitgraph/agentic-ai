#!/usr/bin/env python3
"""Smoke-test every stage API plus the final `main.py` API.

Default (no tokens spent): start each app, confirm /docs loads, and check the
/ask request and response fields in its OpenAPI schema match that stage.

  python smoke_test.py          # no-token contract checks for all stages
  python smoke_test.py --live   # also call /ask for real (uses OPENAI_API_KEY)
"""

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import httpx

WORKDIR = Path(__file__).resolve().parent
QUESTION = "What is Retrieval-Augmented Generation in one sentence?"

ANSWER_FIELDS = {"answer", "confidence", "sources_needed"}
FINAL_RESPONSE_FIELDS = {
    "answer",
    "tokens_used",
    "model",
    "temperature",
    "latency_ms",
    "cost_usd",
    "attempts",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(module: str, port: int, log_file, env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            f"{module}:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=WORKDIR,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )


def wait_up(base: str, timeout: float = 15.0) -> bool:
    # Stages have no /health route, so wait on /docs, which every FastAPI app serves.
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/docs", timeout=1.0).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    return False


def check(ok: bool, detail: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {detail}")
    return ok


def schema_fields(openapi: dict, name: str) -> set[str]:
    return set(openapi.get("components", {}).get("schemas", {}).get(name, {}).get("properties", {}))


def post(base: str, payload: dict) -> tuple[int, dict]:
    response = httpx.post(f"{base}/ask", json=payload, timeout=120.0)
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, {"raw": response.text}


# --------------------------------------------------------------------------- #
# No-token contract checks (OpenAPI schema per stage)
# --------------------------------------------------------------------------- #


def contract_check(
    base: str,
    request_fields: set[str],
    response_fields: set[str],
    answer_fields: set[str] | None,
    needs_health: bool = False,
) -> bool:
    openapi = httpx.get(f"{base}/openapi.json", timeout=5.0).json()
    ok = True
    ok &= check("/ask" in openapi.get("paths", {}), "POST /ask route exists")
    got_req = schema_fields(openapi, "AskRequest")
    ok &= check(got_req == request_fields, f"AskRequest fields {sorted(got_req)}")
    got_resp = schema_fields(openapi, "AskResponse")
    ok &= check(got_resp == response_fields, f"AskResponse fields {sorted(got_resp)}")
    if answer_fields is not None:
        got_ans = schema_fields(openapi, "Answer")
        ok &= check(got_ans == answer_fields, f"Answer fields {sorted(got_ans)}")
    if needs_health:
        status = httpx.get(f"{base}/health", timeout=2.0).status_code
        ok &= check(status == 200, f"GET /health HTTP {status}")
        # Token budget: an oversized question is rejected before any model call.
        status = httpx.post(f"{base}/ask", json={"question": "x" * 1001}, timeout=5.0).status_code
        ok &= check(status == 422, f"1001-character question rejected (HTTP {status})")
    return ok


# --------------------------------------------------------------------------- #
# Live checks (real OpenAI calls)
# --------------------------------------------------------------------------- #


def live_stage1(base: str) -> bool:
    status, data = post(base, {"question": QUESTION})
    ok = check(status == 200, f"/ask HTTP {status}")
    ok &= check(isinstance(data.get("answer"), str) and data["answer"] != "", "answer is a non-empty string")
    ok &= check(data.get("tokens_used", 0) > 0, f"tokens_used={data.get('tokens_used')}")
    return ok


def live_structured(base: str) -> bool:
    status, data = post(base, {"question": QUESTION})
    answer = data.get("answer", {})
    ok = check(status == 200, f"/ask HTTP {status}")
    ok &= check(isinstance(answer, dict), "answer is a structured object")
    ok &= check(
        isinstance(answer, dict) and isinstance(answer.get("confidence"), (int, float)),
        f"confidence={answer.get('confidence') if isinstance(answer, dict) else None}",
    )
    ok &= check(
        isinstance(answer, dict) and isinstance(answer.get("sources_needed"), bool),
        f"sources_needed={answer.get('sources_needed') if isinstance(answer, dict) else None}",
    )
    return ok


def live_guardrails(base: str) -> bool:
    _, mini = post(base, {"question": QUESTION, "model": "gpt-4o-mini"})
    status, full = post(base, {"question": QUESTION, "model": "gpt-4o"})
    status_bad, bad = post(base, {"question": QUESTION, "force_bad": True})

    ok = check(status == 200, f"/ask (gpt-4o) HTTP {status}")
    ok &= check(full.get("model") == "gpt-4o", f"model={full.get('model')}")
    ok &= check(isinstance(full.get("latency_ms"), int) and full["latency_ms"] > 0, f"latency_ms={full.get('latency_ms')}")
    mini_cost, full_cost = mini.get("cost_usd", 0) or 0, full.get("cost_usd", 0) or 0
    ok &= check(full_cost > mini_cost > 0, f"cost gpt-4o ${full_cost:.6f} > gpt-4o-mini ${mini_cost:.6f}")

    attempts = bad.get("attempts", [])
    ok &= check(status_bad == 200, f"force_bad HTTP {status_bad} (retry should recover)")
    ok &= check(
        len(attempts) == 2 and not attempts[0].get("ok") and attempts[1].get("ok"),
        f"force_bad attempts: {[(a.get('step'), a.get('ok')) for a in attempts]}",
    )
    return ok


# --------------------------------------------------------------------------- #
# Test plan
# --------------------------------------------------------------------------- #

Contract = Callable[[str], bool]
Live = Callable[[str], bool]

TESTS: list[tuple[str, str, Contract, Live]] = [
    (
        "Stage 1: bare /ask",
        "stages.stage_1_bare_ask",
        lambda b: contract_check(b, {"question"}, {"answer", "tokens_used"}, None),
        live_stage1,
    ),
    (
        "Stage 2: structured output",
        "stages.stage_2_structured_output",
        lambda b: contract_check(b, {"question"}, {"answer", "tokens_used"}, ANSWER_FIELDS),
        live_structured,
    ),
    (
        "Stage 3: guardrails + observability",
        "stages.stage_3_guardrails_and_observability",
        lambda b: contract_check(b, {"question", "model", "temperature", "force_bad"}, FINAL_RESPONSE_FIELDS, ANSWER_FIELDS),
        live_guardrails,
    ),
    (
        "Final: main.py",
        "main",
        lambda b: contract_check(
            b,
            {"question", "model", "temperature", "force_bad", "include_trace", "rag", "top_k"},
            FINAL_RESPONSE_FIELDS | {"trace", "seed", "budget", "fallback", "network_retries",
                                     "rag", "retrieved", "embedding_tokens"},
            ANSWER_FIELDS,
            needs_health=True,
        ),
        live_guardrails,
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="also call /ask against OpenAI (spends tokens)")
    args = parser.parse_args()

    env = os.environ.copy()
    if not args.live:
        # Stage apps build OpenAI() at import time, which needs a key to exist.
        # No request is sent in no-token mode, so a placeholder is enough.
        env.setdefault("OPENAI_API_KEY", "sk-smoke-test-placeholder")
    elif not env.get("OPENAI_API_KEY") and not (WORKDIR / ".env").exists():
        print("FAIL: --live needs OPENAI_API_KEY in the environment or in .env")
        return 1

    print(f"Mode: {'live (calls OpenAI)' if args.live else 'no-token'}")
    results: list[tuple[str, bool]] = []

    for title, module, contract, live in TESTS:
        print(f"\n=== {title}  ({module}) ===")
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryFile(mode="w+") as log:
            proc = start_server(module, port, log, env)
            try:
                if not wait_up(base):
                    check(False, f"server did not start on {base}")
                    log.seek(0)
                    print("  server log (last lines):")
                    for line in log.read().splitlines()[-10:]:
                        print(f"    {line}")
                    results.append((title, False))
                    continue

                ok = contract(base)
                if args.live:
                    ok &= live(base)
                results.append((title, ok))
            except httpx.HTTPError as exc:
                check(False, f"request error: {exc}")
                results.append((title, False))
            finally:
                proc.terminate()
                proc.wait(timeout=5)

    print("\n" + "=" * 40)
    print("SUMMARY")
    for title, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {title}")
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
