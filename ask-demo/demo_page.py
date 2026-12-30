"""Minimal Streamlit UI for the Week 1 v2 `/ask` demo.

Run:
  streamlit run demo_page.py
"""

import json
import os

import httpx
import streamlit as st

MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4-mini", "o3-mini"]  # o3-mini is retired: kept to demo the error


def build_payload(question: str, model: str, temperature: float, force_bad: bool) -> dict:
    return {
        "question": question,
        "model": model,
        "temperature": temperature,
        "force_bad": force_bad,
    }


def render_curl(base_url: str, payload: dict) -> str:
    body = json.dumps(payload)
    return (
        f'curl -s -X POST {base_url.rstrip("/")}/ask '
        f'-H "Content-Type: application/json" '
        f"-d '{body}'"
    )


def call_json(method: str, url: str, payload: dict | None = None) -> tuple[int, dict | str]:
    try:
        if method == "POST":
            response = httpx.post(url, json=payload, timeout=120.0)
        else:
            response = httpx.get(url, timeout=5.0)

        try:
            return response.status_code, response.json()
        except json.JSONDecodeError:
            return response.status_code, response.text
    except httpx.ConnectError:
        return 0, {"error": f"Cannot reach {url}. Start the API server first."}
    except httpx.HTTPError as exc:
        return 0, {"error": str(exc)}


def show_data(data: dict | str) -> None:
    """Show JSON nicely, and plain-text error bodies without a parse error."""
    if isinstance(data, (dict, list)):
        st.json(data)
    else:
        st.code(str(data), language="text")


def render_attempts(data: dict | str) -> None:
    if not isinstance(data, dict):
        return

    attempts = data.get("attempts", [])
    if not attempts:
        return

    st.markdown("### Attempts")
    for attempt in attempts:
        status = "passed" if attempt.get("ok") else "failed"
        title = f"Attempt {attempt.get('attempt')}: {attempt.get('step')} ({status})"
        with st.expander(title, expanded=True):
            st.write(attempt.get("message"))
            if attempt.get("raw_output"):
                st.markdown("**Raw model output**")
                st.code(attempt["raw_output"], language="json")
            if attempt.get("validation_error"):
                st.markdown("**Validation error**")
                st.code(attempt["validation_error"], language="text")


def render_response_summary(data: dict | str) -> None:
    if isinstance(data, dict) and ("error" in data or "detail" in data):
        message = data.get("error") or data.get("detail")
        if not isinstance(message, str):  # FastAPI 422 gives a list of field errors
            message = json.dumps(message, indent=2)
        error_type = data.get("error_type")
        st.error(f"**{error_type}:** {message}" if error_type else message)
        return
    if not isinstance(data, dict):
        st.error(str(data))
        return

    answer = data.get("answer")
    if isinstance(answer, dict):
        st.markdown("### Answer")
        st.write(answer.get("answer", ""))
        st.caption(
            f"confidence: {answer.get('confidence')} | "
            f"sources_needed: {answer.get('sources_needed')}"
        )

    metric_cols = st.columns(4)
    model_label = str(data.get("model", "-"))
    if data.get("temperature") is not None:
        model_label += f" @ {data['temperature']}"
    metric_cols[0].metric("Model", model_label)
    metric_cols[1].metric("Tokens", str(data.get("tokens_used", "-")))
    metric_cols[2].metric("Latency", f"{data.get('latency_ms', '-')} ms")
    cost = data.get("cost_usd")
    cost_text = f"${cost:.6f}" if isinstance(cost, (int, float)) else "-"
    metric_cols[3].metric("Cost", cost_text)


st.set_page_config(page_title="/ask Demo", layout="centered")
st.title("`/ask` Demo")
st.caption(
    "Ask a question and get a structured answer from a FastAPI `/ask` endpoint, "
    "with tokens, latency, cost, and a validation + retry trail."
)

base_url = st.sidebar.text_input(
    "API base URL", os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
)

with st.form("ask_form"):
    question = st.text_area(
        "Question",
        "What is Retrieval-Augmented Generation in one sentence?",
        height=100,
    )
    model = st.selectbox("Model", MODELS, index=0)
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
        help="Low = consistent, to-the-point answers. High = more varied wording.",
    )
    force_bad = st.checkbox(
        "Force a bad first response to demo validation + retry",
        value=False,
    )
    submitted = st.form_submit_button("Ask", type="primary")

payload = build_payload(question, model, temperature, force_bad)

with st.expander("Request (equivalent curl)"):
    st.code(render_curl(base_url, payload), language="bash")

col1, col2 = st.columns(2)
with col1:
    if st.button("Check API health"):
        status, data = call_json("GET", f"{base_url.rstrip('/')}/health")
        st.markdown(f"**HTTP {status}**" if status else "**Not connected**")
        show_data(data)

if submitted:
    with st.spinner("Calling /ask..."):
        status, data = call_json("POST", f"{base_url.rstrip('/')}/ask", payload)
    st.markdown("### Response")
    st.markdown(f"**HTTP {status}**" if status else "**Request failed**")
    render_response_summary(data)
    render_attempts(data)
    with st.expander("Raw JSON"):
        show_data(data)
