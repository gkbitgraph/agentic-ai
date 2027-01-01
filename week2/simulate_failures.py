"""Simulate OpenAI failures against /ask with a fake client. Free: no real calls.

Run from the ask-demo folder:  OPENAI_API_KEY=sk-fake .venv/bin/python simulate_failures.py
"""
from types import SimpleNamespace as NS

import httpx2 as httpx  # the HTTP library the installed openai package uses
import openai
from fastapi.testclient import TestClient

import main

REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def resp(code, headers=None):
    return httpx.Response(code, headers=headers or {}, request=REQ)


GOOD = main.Answer(answer="ok", confidence=0.9, sources_needed=False)


def ok_reply():
    msg = NS(parsed=GOOD, content=GOOD.model_dump_json(), refusal=None)
    return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=300, completion_tokens=80, total_tokens=380))


ERRORS = {
    "timeout": lambda: openai.APITimeoutError(request=REQ),
    "conn": lambda: openai.APIConnectionError(request=REQ),
    "500": lambda: openai.InternalServerError("server error", response=resp(500), body=None),
    "429": lambda: openai.RateLimitError("slow down", response=resp(429, {"retry-after": "3"}), body={"code": "rate_limit_exceeded"}),
    "quota": lambda: openai.RateLimitError("You exceeded your current quota", response=resp(429), body={"code": "insufficient_quota"}),
    "404": lambda: openai.NotFoundError("The model `o3-mini` has been deprecated", response=resp(404), body=None),
}


class FakeClient:
    """Plays a script: "ok" returns a good answer, anything else raises that error."""

    def __init__(self, script):
        self.script, self.timeouts = list(script), []

    def with_options(self, timeout):
        self.timeouts.append(timeout)
        return self

    @property
    def chat(self):
        return NS(completions=self)

    def parse(self, **kwargs):
        step = self.script.pop(0)
        if step == "ok":
            return ok_reply()
        raise ERRORS[step]()


sleeps = []
main._sleep = sleeps.append  # record backoff waits instead of sleeping
client = TestClient(main.app)


def run(name, script, deadline=60.0):
    sleeps.clear()
    main.REQUEST_DEADLINE_S = deadline
    main._client = FakeClient(script)
    r = client.post("/ask", json={"question": "What is a CDN?"})
    d = r.json()
    retries = [f"{e['error_type']} wait {e['wait_s']}s" for e in d.get("network_retries", [])]
    print(f"{name:<28} HTTP {r.status_code}  calls={len(main._client.timeouts)}  "
          f"retries={retries or '-'}  error={d.get('error_type', '-')}")


run("A timeout, conn, ok", ["timeout", "conn", "ok"])
run("B 429 with Retry-After 3", ["429", "ok"])
run("C quota exhausted", ["quota"])
run("D server error x4", ["500"] * 4)
run("E retired model (404)", ["404"])
run("F deadline already gone", ["ok"], deadline=0.0)
run("G wait longer than deadline", ["429", "ok"], deadline=2.0)
