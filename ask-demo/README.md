# Minimal `/ask` Demo

Run one final API and one small Streamlit page.

## What's Built

A typed FastAPI endpoint that accepts a question and returns:

- `answer`: a structured answer object
- `tokens_used`: token usage returned by the model provider
- `model`: the model that produced the answer (a fallback model if one was used)
- `temperature` and `seed`: the sampling settings used
- `latency_ms`: how long the request took
- `cost_usd`: an estimated request cost, every call priced at its own model's rate
- `budget`: the token limits and how much of them was used
- `fallback`: `null`, `model:<name>` or `safe_answer`
- `network_retries`: transient OpenAI errors (timeout, connection, 429, 5xx) that were retried, with the backoff wait
- `attempts`: validation and retry details for the guardrail demo
- `trace` (with `include_trace: true`): exactly what went into the model and what came out

The main idea: an LLM call becomes more useful in software when it has a predictable
request shape, a predictable response shape, and observable runtime metadata.

## How This Meets the Objectives

All references are in [`main.py`](main.py) unless noted.

| Objective | Where |
|-----------|-------|
| **Build and deploy** an `/ask` endpoint + Streamlit UI | `ask()` endpoint; [`demo_page.py`](demo_page.py); deployed on Render as Docker ([`Dockerfile`](Dockerfile), [`start.sh`](start.sh), [`../render.yaml`](../render.yaml)) |
| **Prompting techniques** for deterministic output | ① System prompt with role and rules (`SYSTEM_PROMPT`); ② few-shot examples inside it (CDN, Bitcoin); ③ structured output with field descriptions (`Answer`, `response_format=Answer`); plus low `temperature` (default 0.2) and a fixed `SEED` |
| **Guardrails: typed request validation** | `AskRequest`: empty or over-long question, unknown model, or temperature outside 0–2 is rejected with 422 before any tokens are spent |
| **Guardrails: output checks** | Pydantic validates every reply against `Answer` (non-empty answer, confidence 0–1, boolean `sources_needed`); a reply cut off at the token budget counts as a failure (`call_structured_model`) |
| **Guardrails: safe fallbacks** | `ask()` plan: first attempt → retry on the same model → `fallback_model_for()` → `SAFE_ANSWER` (confidence 0, `sources_needed: true`). Transient OpenAI errors (timeout, connection, 429, 5xx) are retried up to 3 times by `call_with_backoff` with exponential backoff and jitter, honouring `Retry-After`; each call has a 20 s timeout and the whole request a 60 s deadline (504 if exceeded). Permanent errors (bad key, unknown model, exhausted quota) are not retried; `openai_error_handler` returns the real reason as JSON |
| **Cost: token budgeting** | `MAX_QUESTION_CHARS` (input) and `MAX_OUTPUT_TOKENS` (`max_completion_tokens` on every call); usage returned in `budget` |
| **Cost: model selection** | `ModelName`, `MODEL_PRICES_PER_1K`, model dropdown on the page; `cost_usd` per request |
| **Cost: optimisation** | Cheapest capable model as default (`gpt-4o-mini`); short structured answers; retries and fallbacks only on failure, and their cost is shown, not hidden |
| **Context engineering** | Everything the model sees is assembled in code (system prompt, examples, schema, question) and shown on the page under **What went into the model** (`include_trace`, `ModelCall`) |

## Quick Start

Run these commands from this `ask-demo` folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Open `.env` and add your key:

```bash
OPENAI_API_KEY=sk-...
```

## Terminal 1: Start the API

```bash
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Check that the API is running without spending tokens:

```bash
curl http://127.0.0.1:8000/health
```

You can also open the generated API docs:

```text
http://127.0.0.1:8000/docs
```

## Terminal 2: Start the Demo Page

```bash
source .venv/bin/activate
streamlit run demo_page.py
```

Open:

```text
http://localhost:8501
```

Use the page to ask a question, switch models, inspect the JSON response, and copy the
equivalent `curl` request.

## Try the Guardrail Demo

Turn on **Force a bad first response to demo validation + retry** in the Streamlit page.
The API intentionally asks the model for malformed JSON on the first attempt, validates
that response with Pydantic, records the failure, and retries with structured output.

This is a small classroom-friendly example of a production habit: do not trust free-form
LLM output at the boundary of your application.

## Test With Curl

Normal request:

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Retrieval-Augmented Generation in one sentence?", "model": "gpt-4o-mini"}'
```

Validation and retry demo:

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a vector database?", "model": "gpt-4o-mini", "force_bad": true}'
```

## Instructor Flow

Use `main.py` and `demo_page.py` for the live student demo. Open the stage files only when
you want to explain how each capability was introduced:

| Stage | File | Teaching point |
|-------|------|----------------|
| 1 | `stages/stage_1_bare_ask.py` | Smallest typed `/ask`: question in, string answer out. |
| 2 | `stages/stage_2_structured_output.py` | Add a Pydantic `Answer` schema and OpenAI structured output. |
| 3 | `stages/stage_3_guardrails_and_observability.py` | Add validation retry, model selection, latency, and cost. |

Run one stage at a time if you want to teach the build-up live:

```bash
uvicorn stages.stage_1_bare_ask:app --host 127.0.0.1 --port 8000 --reload
uvicorn stages.stage_2_structured_output:app --host 127.0.0.1 --port 8000 --reload
uvicorn stages.stage_3_guardrails_and_observability:app --host 127.0.0.1 --port 8000 --reload
```

## Run With Docker

One image runs both services. `start.sh` runs the API by default, or the Streamlit page
when `SERVICE=ui`.

```bash
docker compose up --build
```

- API: http://localhost:8000/docs
- Page: http://localhost:8501

`docker-compose.yml` reads `OPENAI_API_KEY` from `.env` at runtime. `.dockerignore` keeps
`.env` out of the image, so the key is never baked in.

Without Compose:

```bash
docker build -t ask-demo .
docker run --rm -p 8000:8000 --env-file .env ask-demo                      # API
docker run --rm -p 8501:8501 -e SERVICE=ui -e PORT=8501 \
  -e API_BASE_URL=http://host.docker.internal:8000 ask-demo                # page
```

On Render, `render.yaml` (repo root) builds the same Dockerfile for both
`gk-ask-demo-api` and `gk-ask-demo-ui`.

## Smoke Test

This starts each stage API and the final API in turn. For each one it checks that `/docs`
loads and that the `/ask` request and response fields match that stage. It does not call
OpenAI:

```bash
source .venv/bin/activate
python smoke_test.py
```

Add `--live` to also send real `/ask` requests to every stage. That run checks structured
answers, model selection, latency, cost (`gpt-4o` should cost more than `gpt-4o-mini`) and
the `force_bad` retry. It uses your `OPENAI_API_KEY` and spends a few cents:

```bash
python smoke_test.py --live
```

`simulate_failures.py` tests the timeout, retry and backoff harness. It swaps in a fake
OpenAI client that raises timeouts, connection drops, 429s, 5xx errors and a 404, and
checks the retries, status codes and the 60-second deadline. It makes no real calls:

```bash
OPENAI_API_KEY=sk-fake python simulate_failures.py
```

## File Map

```text
week-1v2/
├── README.md
├── main.py                         # Final API used by students
├── demo_page.py                    # Streamlit UI for the final API
├── smoke_test.py                   # Checks all stages + main (add --live for real calls)
├── simulate_failures.py            # Fake OpenAI failures to test timeout, retry and backoff
├── requirements.txt
├── .env.example
├── .gitignore
└── stages/
    ├── stage_1_bare_ask.py
    ├── stage_2_structured_output.py
    └── stage_3_guardrails_and_observability.py
```

## Troubleshooting

- `Cannot reach http://127.0.0.1:8000`: start the API server in another terminal.
- `OPENAI_API_KEY` error: make sure `.env` exists and contains a real key.
- `Address already in use`: another server is already using port `8000`; stop it or use a different port.
- Streamlit opens but requests fail: confirm the sidebar API base URL is `http://127.0.0.1:8000`.