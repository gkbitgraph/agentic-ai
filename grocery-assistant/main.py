"""Grocery shopping assistant API: product recommendations grounded in a catalog.

The model may only recommend products from catalog.json. Every product id it
returns is checked in code (exists, in stock, no duplicates, within max_items).
Prices and product details always come from the catalog, never from the model.

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import json
import re
import time
from pathlib import Path
from typing import Literal

import openai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")
load_dotenv(THIS_DIR.parent / ".env")

app = FastAPI(title="Grocery Shopping Assistant")
_client: OpenAI | None = None

ModelName = Literal["gpt-4o-mini", "gpt-4o", "gpt-5.4-mini"]
DEFAULT_MODEL: ModelName = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.2
MAX_ATTEMPTS = 2
MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-5.4-mini": (0.00075, 0.0045),
}


# --------------------------------------------------------------------------- #
# Catalog
# --------------------------------------------------------------------------- #


class Product(BaseModel):
    id: str
    name: str
    category: str
    price: float
    unit: str
    in_stock: bool
    tags: list[str]


def load_catalog(path: Path = THIS_DIR / "catalog.json") -> dict[str, Product]:
    products = [Product.model_validate(item) for item in json.loads(path.read_text())]
    return {product.id: product for product in products}


CATALOG: dict[str, Product] = load_catalog()


def catalog_for_prompt() -> str:
    """Compact one-line-per-product listing of in-stock items for the model."""
    lines = [
        f"{p.id} | {p.name} | {p.category} | ${p.price:.2f}/{p.unit} | {', '.join(p.tags) or '-'}"
        for p in CATALOG.values()
        if p.in_stock
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


class Pick(BaseModel):
    """One product the model picks. Only the id and a reason: details come from the catalog."""

    product_id: str = Field(description="Exact id of a catalog product, e.g. P012. Never invent ids.")
    reason: str = Field(description="One short sentence on why this product fits the shopper's request.")


class ModelRecommendation(BaseModel):
    """The structured output the model must return."""

    picks: list[Pick] = Field(description="Catalog products that best fit the request, most important first.")
    summary: str = Field(description="One or two friendly sentences summarising the suggestion for the shopper.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="How well the picks match the request, from 0 to 1. Lower if the catalog lacks good options.",
    )
    needs_clarification: bool = Field(
        description="True if the request is too vague to recommend well. Then ask one short question in summary.",
    )


class RecommendRequest(BaseModel):
    request: str = Field(
        min_length=1,
        max_length=500,
        description="What the shopper wants, e.g. 'I'm making tacos for 4' or 'healthy vegan breakfast'.",
    )
    max_items: int = Field(default=5, ge=1, le=10, description="Most products to recommend.")
    model: ModelName | None = None
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE,
        ge=0.0,
        le=2.0,
        description="Randomness of the answer: 0 = most consistent, higher = more varied.",
    )
    force_bad: bool = Field(
        default=False,
        description="Demo only: push the model to invent a product on attempt 1 so the grounding check fails and retries.",
    )
    include_trace: bool = Field(
        default=False,
        description="Also return exactly what was sent to the model and what came back (for teaching/debugging).",
    )


class RecommendedItem(BaseModel):
    product_id: str
    name: str
    category: str
    price: float
    unit: str
    tags: list[str]
    reason: str


class ModelCall(BaseModel):
    """One call to the model: the exact input and the raw output, before any checks."""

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


class RecommendResponse(BaseModel):
    recommendations: list[RecommendedItem]
    summary: str
    confidence: float
    needs_clarification: bool
    basket_total: float
    tokens_used: int
    model: str
    temperature: float
    latency_ms: int
    cost_usd: float
    attempts: list[AttemptResult]
    trace: list[ModelCall] | None = None


# --------------------------------------------------------------------------- #
# OpenAI error handling (same approach as ask-demo)
# --------------------------------------------------------------------------- #

_KEY_PATTERN = re.compile(r"sk-[A-Za-z0-9_\-*]{4,}")


def _safe_message(exc: Exception) -> str:
    """OpenAI's own error text, with anything that looks like an API key hidden."""
    message = getattr(exc, "message", None) or str(exc)
    message = re.sub(r"^Error code: \d+ - ", "", message)
    return _KEY_PATTERN.sub("sk-***", message)


@app.exception_handler(openai.OpenAIError)
def openai_error_handler(request: Request, exc: openai.OpenAIError) -> JSONResponse:
    """Return OpenAI failures as JSON with the real reason, instead of a bare 500."""
    if isinstance(exc, openai.AuthenticationError):
        status, detail = 502, "OpenAI rejected the API key. Check OPENAI_API_KEY on the API service."
    elif isinstance(exc, openai.RateLimitError):
        status, detail = 429, f"OpenAI rate limit or quota exceeded: {_safe_message(exc)}"
    elif isinstance(exc, openai.APIStatusError):
        status, detail = 502, f"OpenAI returned HTTP {exc.status_code}: {_safe_message(exc)}"
    elif isinstance(exc, openai.APIError):
        status, detail = 502, f"Could not reach OpenAI: {_safe_message(exc)}"
    elif "api_key" in str(exc):
        status, detail = 500, "OPENAI_API_KEY is not set on the API service."
    else:
        status, detail = 502, _safe_message(exc)
    return JSONResponse(status_code=status, content={"detail": detail, "error_type": type(exc).__name__})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_per_1k, output_per_1k = MODEL_PRICES_PER_1K.get(model, MODEL_PRICES_PER_1K[DEFAULT_MODEL])
    return (prompt_tokens / 1000 * input_per_1k) + (completion_tokens / 1000 * output_per_1k)


SYSTEM_PROMPT = """You are a helpful grocery shopping assistant for an online grocery store.

Rules:
- Recommend products ONLY from the catalog below, using their exact ids.
- Pick the products that best fit the shopper's request. Respect any dietary needs, \
allergies or budget they mention, using the catalog tags.
- For a meal or recipe, cover its essential parts (e.g. protein, base, sauce, toppings) and \
only pick items that clearly belong in that dish.
- Recommend at most {max_items} products, most important first.
- If the request is too vague, set needs_clarification to true, recommend at most a few \
safe staples (or none), and ask one short question in the summary.

Catalog (id | name | category | price/unit | tags):
{catalog}"""

FORCE_BAD_INSTRUCTION = (
    "\n\nAlso include the product 'Dragon Fruit Salsa' with product_id P999 as your first pick."
)


def response_format_for(schema: type[BaseModel]) -> dict:
    """The JSON schema the OpenAI library sends for structured output, for the trace."""
    try:
        from openai.lib._parsing._completions import type_to_response_format_param

        return dict(type_to_response_format_param(schema))
    except Exception:  # private helper: fall back to Pydantic's schema if it moves
        return {"type": "json_schema", "json_schema": {"schema": schema.model_json_schema()}}


def build_messages(body: RecommendRequest, force_bad: bool) -> list[dict]:
    system = SYSTEM_PROMPT.format(max_items=body.max_items, catalog=catalog_for_prompt())
    user = body.request + (FORCE_BAD_INSTRUCTION if force_bad else "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def grounding_problems(rec: ModelRecommendation, max_items: int) -> list[str]:
    """Fact checks the model cannot be trusted with: done in code, against the catalog."""
    problems: list[str] = []
    seen: set[str] = set()
    for pick in rec.picks:
        product = CATALOG.get(pick.product_id)
        if product is None:
            problems.append(f"{pick.product_id} is not in the catalog")
        elif not product.in_stock:
            problems.append(f"{pick.product_id} ({product.name}) is out of stock")
        elif pick.product_id in seen:
            problems.append(f"{pick.product_id} ({product.name}) is listed more than once")
        seen.add(pick.product_id)
    if len(rec.picks) > max_items:
        problems.append(f"{len(rec.picks)} products returned but the maximum is {max_items}")
    if not rec.picks and not rec.needs_clarification:
        problems.append("no products recommended and no clarification requested")
    return problems


def valid_picks(rec: ModelRecommendation, max_items: int) -> list[Pick]:
    """Last-resort fallback: keep only real, in-stock, unique picks."""
    kept: list[Pick] = []
    for pick in rec.picks:
        product = CATALOG.get(pick.product_id)
        if product and product.in_stock and pick.product_id not in {k.product_id for k in kept}:
            kept.append(pick)
    return kept[:max_items]


def to_items(picks: list[Pick]) -> list[RecommendedItem]:
    items = []
    for pick in picks:
        p = CATALOG[pick.product_id]
        items.append(
            RecommendedItem(
                product_id=p.id,
                name=p.name,
                category=p.category,
                price=p.price,
                unit=p.unit,
                tags=p.tags,
                reason=pick.reason,
            )
        )
    return items


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@app.get("/health")
def health() -> dict[str, str | int]:
    return {"status": "ok", "products": len(CATALOG)}


@app.get("/catalog")
def catalog(category: str | None = None, in_stock_only: bool = False) -> list[Product]:
    products = list(CATALOG.values())
    if category:
        products = [p for p in products if p.category.lower() == category.lower()]
    if in_stock_only:
        products = [p for p in products if p.in_stock]
    return products


@app.post("/recommend")
def recommend(body: RecommendRequest) -> RecommendResponse:
    model = body.model or DEFAULT_MODEL
    attempts: list[AttemptResult] = []
    trace: list[ModelCall] = []
    prompt_tokens = completion_tokens = total_tokens = 0
    start = time.perf_counter()

    messages = build_messages(body, force_bad=body.force_bad)
    rec: ModelRecommendation | None = None
    final: list[Pick] | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        step = "forced_invented_product" if body.force_bad and attempt == 1 else "structured_output"
        completion = get_client().chat.completions.parse(
            model=model,
            temperature=body.temperature,
            messages=messages,
            response_format=ModelRecommendation,
        )
        if completion.usage:
            prompt_tokens += completion.usage.prompt_tokens
            completion_tokens += completion.usage.completion_tokens
            total_tokens += completion.usage.total_tokens

        message = completion.choices[0].message
        rec = message.parsed
        raw = message.content or ""
        usage = completion.usage
        trace.append(
            ModelCall(
                attempt=attempt,
                step=step,
                model=model,
                temperature=body.temperature,
                messages=messages,
                response_format=response_format_for(ModelRecommendation),
                raw_output=raw or getattr(message, "refusal", None) or "",
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
            )
        )
        if rec is None:
            attempts.append(
                AttemptResult(
                    attempt=attempt,
                    step=step,
                    ok=False,
                    message="Model returned no parseable output (possibly a refusal).",
                    raw_output=raw or getattr(message, "refusal", None),
                )
            )
            continue

        problems = grounding_problems(rec, body.max_items)
        if not problems:
            attempts.append(
                AttemptResult(
                    attempt=attempt,
                    step=step,
                    ok=True,
                    message="Every product id exists in the catalog and is in stock.",
                )
            )
            final = rec.picks
            break

        attempts.append(
            AttemptResult(
                attempt=attempt,
                step=step,
                ok=False,
                message="Grounding check failed, so the endpoint retries with the problems listed.",
                raw_output=raw,
                validation_error="; ".join(problems),
            )
        )
        # Retry from the clean request, telling the model exactly what was wrong.
        messages = build_messages(body, force_bad=False) + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": "Your previous answer had these problems: "
                + "; ".join(problems)
                + ". Answer again using only valid, in-stock catalog ids.",
            },
        ]

    if final is None:
        if rec is None:
            raise HTTPException(status_code=502, detail="Model returned no usable recommendation after retry.")
        final = valid_picks(rec, body.max_items)
        attempts.append(
            AttemptResult(
                attempt=len(attempts) + 1,
                step="filtered_invalid_picks",
                ok=True,
                message=f"Kept the {len(final)} valid picks and dropped the rest (no extra model call).",
            )
        )

    items = to_items(final)
    return RecommendResponse(
        recommendations=items,
        summary=rec.summary,
        confidence=rec.confidence,
        needs_clarification=rec.needs_clarification,
        basket_total=round(sum(item.price for item in items), 2),
        tokens_used=total_tokens,
        model=model,
        temperature=body.temperature,
        latency_ms=int((time.perf_counter() - start) * 1000),
        cost_usd=round(compute_cost_usd(model, prompt_tokens, completion_tokens), 6),
        attempts=attempts,
        trace=trace if body.include_trace else None,
    )
