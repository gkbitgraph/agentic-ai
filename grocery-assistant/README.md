# Grocery Shopping Assistant

A FastAPI `/recommend` endpoint and a Streamlit page that suggest grocery products for a
shopper's request ("I'm making tacos for 4", "healthy vegan breakfast").

The key idea is **grounding**: the model may only recommend products from
[`catalog.json`](catalog.json), and the code checks every pick before the shopper sees it.

## How it works

1. The API sends the model a system prompt with the in-stock catalog (id, name, category,
   price, tags) and the shopper's request.
2. The model returns structured output: product ids, a reason for each, a summary,
   a confidence score and a `needs_clarification` flag.
3. **Grounding check, in code:** every id must exist, be in stock, appear once, and the list
   must fit `max_items`. If anything fails, the API retries once and tells the model exactly
   what was wrong. If the retry still has bad picks, it keeps only the valid ones.
4. Names, prices and tags in the response come from the catalog, never from the model,
   so the model cannot invent a product or a price.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
test -f .env || cp .env.example .env   # then add OPENAI_API_KEY
```

Terminal 1, the API:

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2, the page:

```bash
streamlit run demo_page.py
```

## API

| Route | What it does |
|-------|--------------|
| `POST /recommend` | Recommend products for a request. |
| `GET /catalog?category=Produce&in_stock_only=true` | Browse the catalog. |
| `GET /health` | Status and product count (no tokens). |
| `GET /docs` | Interactive API docs. |

```bash
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"request": "I am making tacos for 4 people", "max_items": 5, "model": "gpt-4o-mini"}'
```

Request fields: `request` (required), `max_items` (1–10, default 5), `model`
(`gpt-4o-mini`, `gpt-4o`, `gpt-5.4-mini`), `temperature` (0–2, default 0.2) and
`force_bad`. Set `force_bad` to `true` to make the model invent a product on attempt 1,
which shows the grounding check failing and the retry fixing it.

## Smoke test

```bash
python smoke_test.py          # no tokens: server, catalog, schema, and grounding/retry with a fake model
python smoke_test.py --live   # also real /recommend calls (a fraction of a cent)
```

## Cost

The catalog is sent with every request (about 2,600 input tokens). Measured per call:
about $0.0005 on `gpt-4o-mini` and $0.0026 on `gpt-5.4-mini`. A retry roughly doubles it.

## Known limits

- **Dietary needs and allergies are only requested in the prompt, not enforced in code.**
  In testing, "no nuts please" still got a chocolate bar that is not tagged `nut_free`.
  Checking tags in code (like the stock check) is the next step before trusting it.
- The whole catalog goes into every prompt. That is fine for 75 products; a real store
  would retrieve only relevant products first (RAG).
- Prices and stock are sample data.
