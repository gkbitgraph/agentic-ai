"""Week 2 API: the Week 1 `/ask` endpoint, grounded in the Northwind Robotics policy corpus.

Week 2 adds POST /ingest (chunk, embed, store in Postgres + pgvector) and GET /search
(retrieval only, so retrieval can be tested before the model is wired in).

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
import openai
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from openai import OpenAI
import psycopg
from pydantic import BaseModel, Field, ValidationError

import rag

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")
load_dotenv(THIS_DIR.parent / ".env")

app = FastAPI(title="Week 2 grounded /ask")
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

# Retrieval settings shared by /ask and /search.
DEFAULT_TOP_K = 5  # chunks given to the model
MAX_TOP_K = 20
RagMode = Literal["off", "naive"]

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
    rag: RagMode = Field(
        default="naive",
        description="off = Week 1 behaviour (answer from training data); naive = retrieve the "
        "top_k chunks and put them in the prompt with a minimal instruction.",
    )
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K,
                       description="How many retrieved chunks go into the prompt.")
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


class RetrievedChunk(BaseModel):
    id: str
    policy_id: str
    doc: str
    section: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: Answer
    rag: str
    retrieved: list[RetrievedChunk] = []  # the chunks the model was given, best first
    embedding_tokens: int = 0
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
            "detail": f"The request didn't finish within {REQUEST_DEADLINE_S:g} seconds, "
            "including retries. OpenAI may be slow or unavailable; try again shortly.",
            "error_type": "DeadlineExceeded",
        },
    )


# --------------------------------------------------------------------------- #
# Retrieval: ingest the corpus, embed, store in Postgres + pgvector, search
# --------------------------------------------------------------------------- #

# The one decision to lock in early: switching embedding models means re-embedding everything.
EMBED_MODEL = "text-embedding-3-small"
EMBED_PRICE_PER_1K = 0.00002  # $0.02 per 1M tokens
EMBED_BATCH = 100
CORPUS_DIR = THIS_DIR / "corpus"
MAX_INGEST_DOC_CHARS = 50_000
MAX_SEARCH_K = MAX_TOP_K

_store: rag.VectorStore | None = None


class DatabaseNotConfigured(Exception):
    pass


def get_store() -> rag.VectorStore:
    global _store
    if _store is None:
        url = os.getenv("DATABASE_URL")
        if not url:
            raise DatabaseNotConfigured()
        _store = rag.VectorStore(url)
    return _store


@app.exception_handler(DatabaseNotConfigured)
def database_not_configured_handler(request: Request, exc: DatabaseNotConfigured) -> JSONResponse:
    return JSONResponse(status_code=500, content={
        "detail": "DATABASE_URL is not set on the API service.",
        "error_type": "DatabaseNotConfigured"})


@app.exception_handler(psycopg.Error)
def database_error_handler(request: Request, exc: psycopg.Error) -> JSONResponse:
    # Connection strings can appear in driver errors, so the message is not passed through.
    return JSONResponse(status_code=503, content={
        "detail": f"The vector database failed ({type(exc).__name__}). Check DATABASE_URL and "
        "that the Neon project is running.",
        "error_type": type(exc).__name__})


def embed_texts(texts: list[str], ctx: CallContext) -> tuple[list[list[float]], int]:
    """Embed in batches through the same timeout/retry harness as chat calls."""
    vectors: list[list[float]] = []
    tokens = 0
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]

        def send(timeout: float):
            return get_client().with_options(timeout=timeout).embeddings.create(
                model=EMBED_MODEL, input=batch)

        result = call_with_backoff(send, ctx, "embed", EMBED_MODEL)
        vectors.extend(d.embedding for d in result.data)
        tokens += result.usage.total_tokens
    return vectors, tokens


class IngestDocument(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_\-]+$",
                      description="Document id, e.g. pto_policy")
    text: str = Field(min_length=1, max_length=MAX_INGEST_DOC_CHARS, description="Markdown text")


class IngestRequest(BaseModel):
    strategy: rag.ChunkStrategy = "heading"
    documents: list[IngestDocument] | None = Field(
        default=None, max_length=50,
        description="Documents to ingest. Leave out to ingest the bundled corpus/ folder.")
    reset: bool = Field(default=True, description="Empty the store first. False replaces only "
                        "the documents sent.")


class IngestResponse(BaseModel):
    strategy: str
    documents: list[str]
    chunks: int
    embedding_model: str
    embedding_tokens: int
    cost_usd: float
    latency_ms: int
    network_retries: list[RetryEvent] = []


@app.post("/ingest")
def ingest(body: IngestRequest | None = None, x_ingest_token: str | None = Header(default=None)
           ) -> IngestResponse:
    # Optional guard for the public URL: if INGEST_TOKEN is set, callers must send it.
    expected = os.getenv("INGEST_TOKEN")
    if expected and x_ingest_token != expected:
        raise HTTPException(status_code=401, detail="Missing or wrong X-Ingest-Token header.")
    body = body or IngestRequest()
    started = time.perf_counter()
    docs = ({d.name: d.text for d in body.documents} if body.documents
            else rag.load_corpus(CORPUS_DIR))
    chunks = [c for name, text in docs.items()
              for c in rag.chunk_document(name, text, body.strategy)]
    if not chunks:
        raise HTTPException(status_code=422, detail="No text to ingest.")
    ctx = CallContext(deadline=Deadline(REQUEST_DEADLINE_S))
    vectors, tokens = embed_texts([c.embed_text for c in chunks], ctx)
    get_store().replace(chunks, vectors, reset=body.reset)
    return IngestResponse(
        strategy=body.strategy, documents=sorted(docs), chunks=len(chunks),
        embedding_model=EMBED_MODEL, embedding_tokens=tokens,
        cost_usd=tokens / 1000 * EMBED_PRICE_PER_1K,
        latency_ms=int((time.perf_counter() - started) * 1000), network_retries=ctx.retries)


class SearchHit(BaseModel):
    id: str
    doc: str
    doc_title: str
    policy_id: str
    category: str
    effective: str
    section: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SearchHit]
    embedding_tokens: int
    latency_ms: int


@app.get("/search")
def search(q: str = Query(min_length=1, max_length=MAX_QUESTION_CHARS),
           k: int = Query(default=5, ge=1, le=MAX_SEARCH_K),
           mode: Literal["vector", "keyword"] = "vector") -> SearchResponse:
    """Retrieval only, no chat model: test that the right chunks come back first."""
    started = time.perf_counter()
    tokens = 0
    if mode == "vector":
        ctx = CallContext(deadline=Deadline(REQUEST_DEADLINE_S))
        (query_vector,), tokens = embed_texts([q], ctx)
        rows = get_store().vector_search(query_vector, k)
    else:
        rows = get_store().keyword_search(q, k)
    return SearchResponse(
        query=q, mode=mode, results=[SearchHit(**r) for r in rows], embedding_tokens=tokens,
        latency_ms=int((time.perf_counter() - started) * 1000))


@app.get("/stats")
def stats() -> dict:
    return {**get_store().stats(), "embedding_model": EMBED_MODEL}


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
    messages: list[dict], model: str, temperature: float, ctx: CallContext, attempt: int,
    step: str,
) -> Answer:
    """Normal path: the given messages, structured output, capped and seeded."""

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


# Naive RAG: the minimal prompt most tutorials start with. No rule about staying inside the
# context, citing it, or refusing when it doesn't hold the answer. Its failures are the point.
NAIVE_RAG_PROMPT = "Answer the user's question using the context below."


def format_context(chunks: list[dict]) -> str:
    """Each chunk labelled with its policy id and section, best match first."""
    return "\n\n".join(
        f"[{c['policy_id'] or c['doc']} §{c['section']}]\n{c['text']}" for c in chunks
    )


def build_messages(question: str, rag_mode: str, chunks: list[dict]) -> list[dict]:
    if rag_mode == "off":
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    return [
        {"role": "system", "content": NAIVE_RAG_PROMPT},
        {"role": "user", "content": f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"},
    ]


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

    # Retrieve first (skipped when rag is off), so every attempt sees the same context.
    chunks: list[dict] = []
    embedding_tokens = 0
    if body.rag != "off":
        (query_vector,), embedding_tokens = embed_texts([body.question], ctx)
        chunks = get_store().vector_search(query_vector, body.top_k)
    messages = build_messages(body.question, body.rag, chunks)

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
                    messages, step_model, body.temperature, ctx, number, step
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
    ) + embedding_tokens / 1000 * EMBED_PRICE_PER_1K

    return AskResponse(
        answer=answer,
        rag=body.rag,
        retrieved=[RetrievedChunk(**{k: c[k] for k in RetrievedChunk.model_fields}) for c in chunks],
        embedding_tokens=embedding_tokens,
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
