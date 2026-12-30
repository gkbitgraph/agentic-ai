"""Streamlit UI for the grocery shopping assistant API.

Run:
  streamlit run demo_page.py
"""

import json
import os

import httpx
import streamlit as st

MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4-mini"]
EXAMPLES = [
    "I'm making tacos for 4 people tonight",
    "Healthy vegan breakfast for the week",
    "Gluten-free pasta dinner under $15",
    "Snacks for a movie night, no nuts please",
]


def call_json(method: str, url: str, payload: dict | None = None) -> tuple[int, dict | list | str]:
    try:
        if method == "POST":
            response = httpx.post(url, json=payload, timeout=120.0)
        else:
            response = httpx.get(url, timeout=60.0)
        try:
            return response.status_code, response.json()
        except json.JSONDecodeError:
            return response.status_code, response.text
    except httpx.ConnectError:
        return 0, {"error": f"Cannot reach {url}. Start the API server first."}
    except httpx.HTTPError as exc:
        return 0, {"error": str(exc)}


def render_curl(base_url: str, payload: dict) -> str:
    return (
        f'curl -s -X POST {base_url.rstrip("/")}/recommend '
        f'-H "Content-Type: application/json" '
        f"-d '{json.dumps(payload)}'"
    )


def show_data(data) -> None:
    if isinstance(data, (dict, list)):
        st.json(data)
    else:
        st.code(str(data), language="text")


def render_error(data) -> bool:
    """Show an error box and return True if the response is an error."""
    if isinstance(data, dict) and ("error" in data or "detail" in data):
        message = data.get("error") or data.get("detail")
        if not isinstance(message, str):  # FastAPI 422 gives a list of field errors
            message = json.dumps(message, indent=2)
        error_type = data.get("error_type")
        st.error(f"**{error_type}:** {message}" if error_type else message)
        return True
    if not isinstance(data, dict):
        st.error(str(data))
        return True
    return False


def render_recommendations(data: dict) -> None:
    if data.get("needs_clarification"):
        st.warning(data.get("summary", ""))
    else:
        st.success(data.get("summary", ""))

    items = data.get("recommendations", [])
    if items:
        st.dataframe(
            [
                {
                    "Product": item["name"],
                    "Price": f"${item['price']:.2f} / {item['unit']}",
                    "Category": item["category"],
                    "Why": item["reason"],
                    "Tags": ", ".join(item["tags"]),
                    "ID": item["product_id"],
                }
                for item in items
            ],
            hide_index=True,
            width="stretch",
        )

    cols = st.columns(5)
    cols[0].metric("Basket", f"${data.get('basket_total', 0):.2f}")
    cols[1].metric("Model", f"{data.get('model', '-')} @ {data.get('temperature', '-')}")
    cols[2].metric("Tokens", str(data.get("tokens_used", "-")))
    cols[3].metric("Latency", f"{data.get('latency_ms', '-')} ms")
    cost = data.get("cost_usd")
    cols[4].metric("Cost", f"${cost:.6f}" if isinstance(cost, (int, float)) else "-")
    st.caption(f"confidence: {data.get('confidence')}")


ROLE_LABELS = {
    "system": "System prompt (includes the catalog)",
    "user": "User message",
    "assistant": "Assistant message (the model's previous answer)",
}


def render_trace(data: dict) -> None:
    """Two collapsed sections: the exact model input, and the raw model output."""
    calls = data.get("trace") or []
    if not calls:
        return

    with st.expander("What went into the model"):
        st.caption(
            "The exact request sent to OpenAI on each call. On a retry you can see the model's "
            "previous answer and the list of problems the API sent back to it."
        )
        for call in calls:
            st.markdown(
                f"**Call {call['attempt']}: {call['step']}**: `{call['model']}`, "
                f"temperature {call['temperature']}"
            )
            for message in call["messages"]:
                st.markdown(f"*{ROLE_LABELS.get(message['role'], message['role'])}*")
                st.code(message["content"], language="text", wrap_lines=True)
            if call.get("response_format"):
                st.markdown("*Response format (JSON schema)*")
                st.json(call["response_format"], expanded=False)

    with st.expander("What came out of the model"):
        st.caption("The raw output on each call, before the catalog check. The model returns ids only.")
        for call in calls:
            st.markdown(
                f"**Call {call['attempt']}: {call['step']}**: "
                f"{call['prompt_tokens']} input + {call['completion_tokens']} output tokens"
            )
            st.code(call["raw_output"] or "(empty)", language="json", wrap_lines=True)


def render_attempts(data: dict) -> None:
    attempts = data.get("attempts", [])
    if not attempts:
        return
    st.markdown("### Attempts")
    for attempt in attempts:
        status = "passed" if attempt.get("ok") else "failed"
        with st.expander(f"Attempt {attempt.get('attempt')}: {attempt.get('step')} ({status})", expanded=True):
            st.write(attempt.get("message"))
            if attempt.get("validation_error"):
                st.markdown("**Grounding problems**")
                st.code(attempt["validation_error"], language="text")
            if attempt.get("raw_output"):
                st.markdown("**Raw model output**")
                st.code(attempt["raw_output"], language="json")


st.set_page_config(page_title="Grocery Shopping Assistant", layout="centered")
st.title("Grocery Shopping Assistant")
st.caption(
    "Tell it what you're shopping for. It recommends products from the store catalog only: "
    "every pick is checked against the catalog, and prices come from the catalog, not the model."
)

base_url = st.sidebar.text_input("API base URL", os.getenv("API_BASE_URL", "http://127.0.0.1:8000"))

example = st.selectbox("Try an example", ["(type your own)"] + EXAMPLES)

with st.form("recommend_form"):
    request_text = st.text_area(
        "What are you shopping for?",
        EXAMPLES[0] if example == "(type your own)" else example,
        height=90,
    )
    col_a, col_b = st.columns(2)
    model = col_a.selectbox("Model", MODELS, index=0)
    max_items = col_b.slider("Max items", min_value=1, max_value=10, value=5)
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
        help="Low = consistent picks. High = more varied picks.",
    )
    force_bad = st.checkbox("Force an invented product on attempt 1 to demo the grounding check + retry")
    submitted = st.form_submit_button("Recommend", type="primary")

payload = {
    "request": request_text,
    "max_items": max_items,
    "model": model,
    "temperature": temperature,
    "force_bad": force_bad,
}

with st.expander("Request (equivalent curl)"):
    st.code(render_curl(base_url, payload), language="bash")

with st.expander("Browse the catalog"):
    if st.button("Load catalog"):
        status, products = call_json("GET", f"{base_url.rstrip('/')}/catalog")
        if status == 200 and isinstance(products, list):
            st.dataframe(products, hide_index=True, width="stretch")
        else:
            render_error(products)

if st.button("Check API health"):
    status, data = call_json("GET", f"{base_url.rstrip('/')}/health")
    st.markdown(f"**HTTP {status}**" if status else "**Not connected**")
    show_data(data)

if submitted:
    with st.spinner("Finding products..."):
        # include_trace powers the two "What went into / came out of the model" sections.
        status, data = call_json(
            "POST", f"{base_url.rstrip('/')}/recommend", {**payload, "include_trace": True}
        )
    st.markdown("### Recommendations")
    st.markdown(f"**HTTP {status}**" if status else "**Request failed**")
    if not render_error(data):
        render_recommendations(data)
        render_attempts(data)
        render_trace(data)
    with st.expander("Raw JSON (API response)"):
        show_data(data)
