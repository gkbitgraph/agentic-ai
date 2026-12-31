"""Week 1 v2 demo API: one compact `/ask` endpoint for the intro class.

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
import openai
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")
load_dotenv(THIS_DIR.parent / ".env")

app = FastAPI(title="Week 1 v2 /ask Demo")
_client: OpenAI | None = None

ModelName = Literal["gpt-4o-mini", "gpt-4o", "o3-mini", "gpt-5.4-mini"]
DEFAULT_MODEL: ModelName = "gpt-4o-mini"
# Low temperature = more consistent, less padded answers for factual questions.
DEFAULT_TEMPERATURE = 0.2
# Same seed on every call: OpenAI tries (but doesn't guarantee) to return the same output
# for the same input, settings and seed.
SEED = 42

# Token budget. Questions over the limit are rejected (422) before any tokens are spent;
# answers are capped per call. Typical answers use about 80-120 output tokens.
MAX_QUESTION_CHARS = 1000
MAX_OUTPUT_TOKENS = 300

# Network resilience. Each OpenAI call gets CALL_TIMEOUT_S; temporary failures (timeouts,
# connection errors, 5xx, rate limits) are retried with exponential backoff and jitter;
# the whole request, including retries and fallbacks, must finish within REQUEST_DEADLINE_S.
CALL_TIMEOUT_S = 20.0
MAX_NETWORK_RETRIES = 3
BACKOFF_BASE_S = 0.5  # waits roughly 0.5s, 1s, 2s ... (with jitter)
BACKOFF_MAX_S = 8.0
REQUEST_DEADLINE_S = 60.0

MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o3-mini": (0.0011, 0.0044),
    "gpt-5.4-mini": (0.00075, 0.0045),
}


class Answer(BaseModel):
    """The model output shape we want every caller to receive."""

    answer: str = Field(
        min_length=1,
        description=(
            "One or two precise sentences that directly answer the question. "
            "For a definition: say what it is, how it works, and why it is used. "
            "Prefer concrete terms over vague ones like 'enhance', 'enriched' or 'improve'."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How sure you are that the answer is correct, from 0 to 1. "
            "Use lower values for opinions, ambiguous questions, or facts you are unsure of."
        ),
    )
    sources_needed: bool = Field(
        description=(
            "True if the answer is time-sensitive, may have changed since your training data, "
            "or should be checked against an external source."
        ),
    )


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description=f"The question, up to {MAX_QUESTION_CHARS} characters.",
    )
    model: ModelName | None = None
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE,
        ge=0.0,
        le=2.0,
        description="Randomness of the answer: 0 = most consistent, higher = more varied.",
    )
    force_bad: bool = False
    include_trace: bool = Field(
        default=False,
        description="Also return exactly what was sent to the model and what came back (for teaching/debugging).",
    )


class ModelCall(BaseModel):
    """One call to the model: the exact input and the raw output, before validation."""

    attempt: int
    step: str
    model: str
    temperature: float
    seed: int
    max_output_tokens: int
    messages: list[dict]
    response_format: dict | None = None
    raw_output: str
    prompt_tokens: int
    completion_tokens: int


class AttemptResult(BaseModel):
    attempt: int
    step: str
    ok: bool
    message: str
    raw_output: str | None = None
    validation_error: str | None = None


class RetryEvent(BaseModel):
    """One network-level retry: a temporary OpenAI failure, then a wait, then a retry."""

    step: str
    model: str
    retry: int  # 1 = first retry
    error_type: str  # e.g. APITimeoutError, RateLimitError, InternalServerError
    wait_s: float


class TokenBudget(BaseModel):
    """The limits applied to this request and how much of them was used."""

    max_question_chars: int
    max_output_tokens_per_call: int
    output_tokens_used: int  # across all calls, including failed attempts
    calls: int


class AskResponse(BaseModel):
    answer: Answer
    tokens_used: int
    model: str  # the model that produced the returned answer
    temperature: float
    seed: int
    latency_ms: int
    cost_usd: float  # all calls, each priced at its own model's rate
    budget: TokenBudget
    fallback: str | None = None  # None, "model:<name>" or "safe_answer"
    network_retries: list[RetryEvent] = []
    attempts: list[AttemptResult]
    trace: list[ModelCall] | None = None


_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-*]{4,}")


def _safe_message(exc: Exception) -> str:
    """OpenAI's own error text, with anything that looks like an API key hidden."""
    message = getattr(exc, "message", None) or str(exc)
    message = re.sub(r"^Error code: \d+ - ", "", message)  # status is reported separately
    return _KEY_PATTERN.sub("sk-***", message)


@app.exception_handler(openai.OpenAIError)
def openai_error_handler(request: Request, exc: openai.OpenAIError) -> JSONResponse:
    """Return OpenAI failures as JSON with the real reason, instead of a bare 500.

    Auth errors use fixed text because OpenAI's message includes part of the key.
    """
    error_type = type(exc).__name__
    if isinstance(exc, openai.AuthenticationError):
        status = 502
        detail = "OpenAI rejected the API key. Check OPENAI_API_KEY on the API service."
    elif isinstance(exc, openai.RateLimitError):
        status = 429
        detail = f"OpenAI rate limit or quota exceeded: {_safe_message(exc)}"
    elif isinstance(exc, openai.APIStatusError):
        # e.g. 404 "The model `o3-mini` has been deprecated..."
        status = 502
        detail = f"OpenAI returned HTTP {exc.status_code}: {_safe_message(exc)}"
    elif isinstance(exc, openai.APIError):
        # Connection errors and timeouts: no HTTP status from OpenAI.
        status = 502
        detail = f"Could not reach OpenAI: {_safe_message(exc)}"
    elif "api_key" in str(exc):
        status = 500
        detail = "OPENAI_API_KEY is not set on the API service."
    else:
        # Other client-side errors, e.g. structured output cut off for length.
        status = 502
        detail = _safe_message(exc)
    return JSONResponse(
        status_code=status,
        content={"detail": detail, "error_type": error_type},
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def get_client() -> OpenAI:
    global _client
    if _client is None:
        # max_retries=0: the library's own hidden retries are off, so every retry
        # happens in call_with_backoff() below, where it is visible and recorded.
        _client = OpenAI(max_retries=0)
    return _client


# --------------------------------------------------------------------------- #
# Timeout, retry with backoff, and a request deadline
# --------------------------------------------------------------------------- #

_sleep = time.sleep  # indirection so tests can skip real waiting


class DeadlineExceeded(Exception):
    """The whole /ask request ran out of time (REQUEST_DEADLINE_S)."""


@dataclass
class Deadline:
    seconds: float
    started: float = field(default_factory=time.monotonic)

    def remaining(self) -> float:
        return self.seconds - (time.monotonic() - self.started)


@dataclass
class CallContext:
    """Per-request state shared by every model call."""

    deadline: Deadline
    trace: list[ModelCall] = field(default_factory=list)
    retries: list[RetryEvent] = field(default_factory=list)


def is_transient(exc: Exception) -> bool:
    """True for failures that may succeed if we wait and try again."""
    if isinstance(exc, openai.RateLimitError):
        # 429 has two meanings: "slow down" (retry) or "out of credit" (retrying won't help).
        return getattr(exc, "code", None) != "insufficient_quota"
    return isinstance(
        exc, (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError)
    )


def backoff_delay(retry: int, exc: Exception) -> float:
    """Seconds to wait before retry number `retry` (0-based)."""
    response = getattr(exc, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    if retry_after:
        try:  # the server told us how long to wait: respect it (capped)
            return min(float(retry_after), BACKOFF_MAX_S)
        except ValueError:
            pass
    # Exponential backoff with jitter: 0.5s, 1s, 2s ... capped, each scaled by 50-100%
    # so many clients retrying at once don't all hit the API at the same moment.
    return min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2**retry) * random.uniform(0.5, 1.0)


def call_with_backoff(fn, ctx: CallContext, step: str, model: str):
    """Run fn(timeout) with a per-call timeout, retrying temporary failures with backoff.

    Permanent errors (bad key, retired model, bad request, no quota) are raised at once.
    """
    for retry in range(MAX_NETWORK_RETRIES + 1):
        remaining = ctx.deadline.remaining()
        if remaining <= 0:
            raise DeadlineExceeded()
        try:
            return fn(min(CALL_TIMEOUT_S, remaining))
        except openai.OpenAIError as exc:
            if not is_transient(exc) or retry == MAX_NETWORK_RETRIES:
                raise
            wait = backoff_delay(retry, exc)
            if wait >= ctx.deadline.remaining():
                raise DeadlineExceeded() from exc
            ctx.retries.append(
                RetryEvent(step=step, model=model, retry=retry + 1,
                           error_type=type(exc).__name__, wait_s=round(wait, 2))
            )
            _sleep(wait)


@app.exception_handler(DeadlineExceeded)
def deadline_handler(request: Request, exc: DeadlineExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=504,
        content={
            "detail": f"The request didn't finish within {REQUEST_DEADLINE_S:.0f} seconds, "
            "including retries. OpenAI may be slow or unavailable; try again shortly.",
            "error_type": "DeadlineExceeded",
        },
    )


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_per_1k, output_per_1k = MODEL_PRICES_PER_1K.get(
        model, MODEL_PRICES_PER_1K[DEFAULT_MODEL]
    )
    return (prompt_tokens / 1000 * input_per_1k) + (
        completion_tokens / 1000 * output_per_1k
    )


SYSTEM_PROMPT = """You answer questions precisely, using concrete terms instead of vague ones.

Example 1
Question: What is a CDN?
Answer: {"answer": "A content delivery network (CDN) is a group of servers in many locations \
that keep copies of a website's files and serve each visitor from the nearest one. It makes \
pages load faster and takes traffic off the main server.", "confidence": 0.95, \
"sources_needed": false}

Example 2
Question: What is the current price of Bitcoin?
Answer: {"answer": "I can't give the current price: it changes by the minute and my knowledge \
has a cutoff date, so check a live exchange or price tracker.", "confidence": 0.2, \
"sources_needed": true}

For any question about recent events, prices, rankings, versions or 'the latest' anything, \
say what you know is as of your training data, lower confidence, and set sources_needed \
to true. For opinions, give the main trade-off and lower confidence."""


def response_format_for(schema: type[BaseModel]) -> dict:
    """The JSON schema the OpenAI library sends for structured output, for the trace."""
    try:
        from openai.lib._parsing._completions import type_to_response_format_param

        return dict(type_to_response_format_param(schema))
    except Exception:  # private helper: fall back to Pydantic's schema if it moves
        return {"type": "json_schema", "json_schema": {"schema": schema.model_json_schema()}}


def record_call(
    trace: list[ModelCall],
    attempt: int,
    step: str,
    model: str,
    temperature: float,
    messages: list[dict],
    response_format: dict | None,
    completion,
) -> str:
    """Add one model call to the trace and return its raw text output."""
    message = completion.choices[0].message
    raw = message.content or getattr(message, "refusal", None) or ""
    usage = completion.usage
    trace.append(
        ModelCall(
            attempt=attempt,
            step=step,
            model=model,
            temperature=temperature,
            seed=SEED,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            messages=messages,
            response_format=response_format,
            raw_output=raw,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )
    )
    return raw


def call_structured_model(
    question: str, model: str, temperature: float, ctx: CallContext, attempt: int, step: str
) -> Answer:
    """Normal path: system prompt + question, structured output, capped and seeded."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    def send(timeout: float):
        return get_client().with_options(timeout=timeout).chat.completions.parse(
            model=model,
            temperature=temperature,
            seed=SEED,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            messages=messages,
            response_format=Answer,
        )

    try:
        completion = call_with_backoff(send, ctx, step, model)
    except openai.LengthFinishReasonError as exc:
        # The answer hit the output budget mid-JSON. Keep the cut-off output in the
        # trace (its tokens were still paid for), then treat it as a failed attempt.
        record_call(ctx.trace, attempt, step, model, temperature, messages,
                    response_format_for(Answer), exc.completion)
        raise ValueError(
            f"Answer was cut off at the {MAX_OUTPUT_TOKENS}-token output budget"
        ) from exc

    record_call(ctx.trace, attempt, step, model, temperature, messages,
                response_format_for(Answer), completion)
    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output (possibly a refusal)")
    return parsed


def call_malformed_json_once(
    question: str, model: str, temperature: float, ctx: CallContext, attempt: int
) -> str:
    """Demo-only path: force one malformed response so students can see retry."""
    messages = [
        {
            "role": "user",
            "content": (
                f"{question}\n\n"
                "Reply with ONLY JSON using keys answer, confidence, sources_needed. "
                "Set confidence to the string 'very high' instead of a number."
            ),
        }
    ]
    def send(timeout: float):
        return get_client().with_options(timeout=timeout).chat.completions.create(
            model=model,
            temperature=temperature,
            seed=SEED,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            messages=messages,
        )

    completion = call_with_backoff(send, ctx, "forced_bad_json", model)
    # response_format=None: free-form text, so nothing forces valid JSON.
    return record_call(ctx.trace, attempt, "forced_bad_json", model, temperature, messages, None, completion)


def fallback_model_for(model: str) -> str:
    """A different model to try once if the requested one fails twice."""
    return "gpt-4o" if model == "gpt-4o-mini" else "gpt-4o-mini"


# Returned only when every attempt failed: clearly low-confidence, never a made-up answer.
SAFE_ANSWER = Answer(
    answer="I couldn't produce a reliable answer to this question. Please rephrase it or try again.",
    confidence=0.0,
    sources_needed=True,
)

STEP_MESSAGES = {
    "structured_output": "Structured output matched the Answer schema.",
    "retry": "Retry with structured output matched the Answer schema.",
    "fallback_model": "Fallback model's structured output matched the Answer schema.",
    "forced_bad_json": "Unexpectedly passed validation.",
}


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse:
    model = body.model or DEFAULT_MODEL
    attempts: list[AttemptResult] = []
    ctx = CallContext(deadline=Deadline(REQUEST_DEADLINE_S))
    trace = ctx.trace
    start = time.perf_counter()

    # Two layers of resilience:
    # - Network: each call has a timeout, and temporary failures are retried with
    #   backoff inside call_with_backoff(), all within the request deadline.
    # - Output: this plan. First attempt, one retry on the same model, then one try
    #   on a different model. Permanent API errors (bad key, retired model) are not
    #   retried: they go straight to openai_error_handler with the real reason.
    first_step = "forced_bad_json" if body.force_bad else "structured_output"
    plan = [(first_step, model), ("retry", model), ("fallback_model", fallback_model_for(model))]

    answer: Answer | None = None
    answered_by = model
    fallback: str | None = None

    for number, (step, step_model) in enumerate(plan, start=1):
        try:
            if step == "forced_bad_json":
                raw = call_malformed_json_once(body.question, step_model, body.temperature, ctx, number)
                candidate = Answer.model_validate_json(raw)  # expected to fail: that's the demo
            else:
                candidate = call_structured_model(
                    body.question, step_model, body.temperature, ctx, number, step
                )
        except (ValidationError, ValueError) as exc:
            attempts.append(
                AttemptResult(
                    attempt=number,
                    step=step,
                    ok=False,
                    message="Failed validation or the token budget, so the endpoint tries the next step.",
                    raw_output=trace[-1].raw_output if trace else None,
                    validation_error=str(exc),
                )
            )
            continue

        attempts.append(
            AttemptResult(attempt=number, step=step, ok=True, message=STEP_MESSAGES[step])
        )
        answer, answered_by = candidate, step_model
        if step == "fallback_model":
            fallback = f"model:{step_model}"
        break

    if answer is None:
        # Safe fallback: a clearly flagged non-answer instead of an error or a guess.
        answer, fallback = SAFE_ANSWER, "safe_answer"
        attempts.append(
            AttemptResult(
                attempt=len(plan) + 1,
                step="safe_answer",
                ok=True,
                message="Every model attempt failed, so the endpoint returned a safe low-confidence answer.",
            )
        )

    # Totals come from the trace, so failed and fallback calls are counted too,
    # each at its own model's price.
    prompt_tokens = sum(call.prompt_tokens for call in trace)
    completion_tokens = sum(call.completion_tokens for call in trace)
    cost_usd = sum(
        compute_cost_usd(call.model, call.prompt_tokens, call.completion_tokens) for call in trace
    )

    return AskResponse(
        answer=answer,
        tokens_used=prompt_tokens + completion_tokens,
        model=answered_by,
        temperature=body.temperature,
        seed=SEED,
        latency_ms=int((time.perf_counter() - start) * 1000),
        cost_usd=round(cost_usd, 6),
        budget=TokenBudget(
            max_question_chars=MAX_QUESTION_CHARS,
            max_output_tokens_per_call=MAX_OUTPUT_TOKENS,
            output_tokens_used=completion_tokens,
            calls=len(trace),
        ),
        fallback=fallback,
        network_retries=ctx.retries,
        attempts=attempts,
        trace=trace if body.include_trace else None,
    )
