"""Week 1 v2 demo API: one compact `/ask` endpoint for the intro class.

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import re
import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
import openai
from fastapi import FastAPI, HTTPException, Request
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
    question: str = Field(min_length=1)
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


class AskResponse(BaseModel):
    answer: Answer
    tokens_used: int
    model: str
    temperature: float
    latency_ms: int
    cost_usd: float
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
        _client = OpenAI()
    return _client


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_per_1k, output_per_1k = MODEL_PRICES_PER_1K.get(
        model, MODEL_PRICES_PER_1K[DEFAULT_MODEL]
    )
    return (prompt_tokens / 1000 * input_per_1k) + (
        completion_tokens / 1000 * output_per_1k
    )


def usage_counts(completion) -> tuple[int, int, int]:
    usage = completion.usage
    if usage is None:
        return 0, 0, 0
    return usage.total_tokens, usage.prompt_tokens, usage.completion_tokens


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


def call_structured_model(
    question: str, model: ModelName, temperature: float, trace: list[ModelCall], attempt: int
) -> tuple[Answer, int, int, int]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    completion = get_client().chat.completions.parse(
        model=model,
        temperature=temperature,
        messages=messages,
        response_format=Answer,
    )

    message = completion.choices[0].message
    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    trace.append(
        ModelCall(
            attempt=attempt,
            step="structured_output",
            model=model,
            temperature=temperature,
            messages=messages,
            response_format=response_format_for(Answer),
            raw_output=message.content or message.refusal or "",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    )

    if message.parsed is None:
        raise ValueError("Model returned no parseable structured output")
    return message.parsed, total_tokens, prompt_tokens, completion_tokens


def call_malformed_json_once(
    question: str, model: ModelName, temperature: float, trace: list[ModelCall], attempt: int
) -> tuple[str, int, int, int]:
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
    completion = get_client().chat.completions.create(
        model=model,
        temperature=temperature,
        messages=messages,
    )

    raw = completion.choices[0].message.content or ""
    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    trace.append(
        ModelCall(
            attempt=attempt,
            step="forced_bad_json",
            model=model,
            temperature=temperature,
            messages=messages,
            response_format=None,  # free-form text: no schema on this call
            raw_output=raw,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    )
    return raw, total_tokens, prompt_tokens, completion_tokens


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse:
    model = body.model or DEFAULT_MODEL
    last_error: str | None = None
    attempts: list[AttemptResult] = []
    total_tokens_used = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    trace: list[ModelCall] = []
    start = time.perf_counter()

    for attempt in range(2):
        try:
            if body.force_bad and attempt == 0:
                raw, tokens_used, prompt_tokens, completion_tokens = call_malformed_json_once(
                    body.question, model, body.temperature, trace, attempt + 1
                )
                total_tokens_used += tokens_used
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens

                try:
                    answer = Answer.model_validate_json(raw)
                except ValidationError as exc:
                    last_error = str(exc)
                    attempts.append(
                        AttemptResult(
                            attempt=attempt + 1,
                            step="forced_bad_json",
                            ok=False,
                            message="Validation failed, so the endpoint retries with structured output.",
                            raw_output=raw,
                            validation_error=str(exc),
                        )
                    )
                    continue

                attempts.append(
                    AttemptResult(
                        attempt=attempt + 1,
                        step="forced_bad_json",
                        ok=True,
                        message="Unexpectedly passed validation.",
                        raw_output=raw,
                    )
                )
            else:
                answer, tokens_used, prompt_tokens, completion_tokens = call_structured_model(
                    body.question, model, body.temperature, trace, attempt + 1
                )
                total_tokens_used += tokens_used
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                attempts.append(
                    AttemptResult(
                        attempt=attempt + 1,
                        step="structured_output",
                        ok=True,
                        message="Structured output matched the Answer schema.",
                    )
                )

            latency_ms = int((time.perf_counter() - start) * 1000)
            cost_usd = compute_cost_usd(
                model, total_prompt_tokens, total_completion_tokens
            )
            return AskResponse(
                answer=answer,
                tokens_used=total_tokens_used,
                model=model,
                temperature=body.temperature,
                latency_ms=latency_ms,
                cost_usd=round(cost_usd, 6),
                attempts=attempts,
                trace=trace if body.include_trace else None,
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            attempts.append(
                AttemptResult(
                    attempt=attempt + 1,
                    step="structured_output",
                    ok=False,
                    message="Structured output failed validation.",
                    validation_error=str(exc),
                )
            )

    raise HTTPException(
        status_code=502,
        detail=f"Model response failed schema validation after retry: {last_error}",
    )
