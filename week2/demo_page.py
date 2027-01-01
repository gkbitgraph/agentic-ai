"""Minimal Streamlit UI for the Week 1 v2 `/ask` demo.

Run:
  streamlit run demo_page.py
"""

import json
import os

import httpx
import streamlit as st

MODELS = ["gpt-4o-mini", "gpt-4o", "gpt-5.4-mini", "o3-mini"]  # o3-mini is retired: kept to demo the error


def build_payload(question: str, model: str, force_bad: bool) -> dict:
    # No temperature: the API uses its default (DEFAULT_TEMPERATURE in main.py).
    return {
        "question": question,
        "model": model,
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

    retries = data.get("network_retries") or []
    if retries:
        st.markdown("### Network retries")
        for r in retries:
            st.caption(
                f"{r.get('step')} on {r.get('model')}: {r.get('error_type')} → "
                f"retry {r.get('retry')} after {r.get('wait_s')} s backoff"
            )

    attempts = data.get("attempts", [])
    if not attempts:
        return

    st.markdown("### Attempts")
    for attempt in attempts:
        status = "passed" if attempt.get("ok") else "failed"
        title = f"Attempt {attempt.get('attempt')}: {attempt.get('step')} ({status})"
        with st.expander(title, expanded=not attempt.get("ok")):
            st.write(attempt.get("message"))
            if attempt.get("raw_output"):
                st.markdown("**Raw model output**")
                st.code(attempt["raw_output"], language="json")
            if attempt.get("validation_error"):
                st.markdown("**Validation error**")
                st.code(attempt["validation_error"], language="text")


ROLE_LABELS = {"system": "System prompt", "user": "User message", "assistant": "Assistant message"}


def render_trace(data: dict | str) -> None:
    """Two collapsed sections: the exact model input, and the raw model output."""
    if not isinstance(data, dict) or not data.get("trace"):
        return
    calls = data["trace"]

    with st.expander("What went into the model"):
        st.caption(
            "The exact request sent to OpenAI on each call: messages, settings and the JSON "
            "schema. The schema's field descriptions are instructions the model reads too."
        )
        for call in calls:
            st.markdown(
                f"**Call {call['attempt']}: {call['step']}**: `{call['model']}`, "
                f"temperature {call['temperature']}, seed {call.get('seed', '-')}, "
                f"max {call.get('max_output_tokens', '-')} output tokens"
            )
            for message in call["messages"]:
                st.markdown(f"*{ROLE_LABELS.get(message['role'], message['role'])}*")
                st.code(message["content"], language="text", wrap_lines=True)
            if call.get("response_format"):
                st.markdown("*Response format (JSON schema)*")
                st.json(call["response_format"], expanded=False)
            else:
                st.markdown("*Response format:* none (free-form text, so nothing forces valid JSON)")

    with st.expander("What came out of the model"):
        st.caption("The raw text the model returned on each call, before Pydantic validated it.")
        for call in calls:
            st.markdown(
                f"**Call {call['attempt']}: {call['step']}**: "
                f"{call['prompt_tokens']} input + {call['completion_tokens']} output tokens"
            )
            st.code(call["raw_output"] or "(empty)", language="json", wrap_lines=True)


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

    fallback = data.get("fallback")
    if fallback == "safe_answer":
        st.warning("Every model attempt failed, so the API returned a safe low-confidence answer.")
    elif fallback:
        st.warning(f"The requested model failed twice; answered by fallback **{fallback.removeprefix('model:')}**.")

    answer = data.get("answer")
    if isinstance(answer, dict):
        st.markdown("### Answer")
        st.write(answer.get("answer", ""))
        st.caption(
            f"confidence: {answer.get('confidence')} | "
            f"sources_needed: {answer.get('sources_needed')}"
        )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Model", str(data.get("model", "-")))
    metric_cols[1].metric("Tokens", str(data.get("tokens_used", "-")))
    metric_cols[2].metric("Latency", f"{data.get('latency_ms', '-')} ms")
    cost = data.get("cost_usd")
    cost_text = f"${cost:.6f}" if isinstance(cost, (int, float)) else "-"
    metric_cols[3].metric("Cost", cost_text)

    budget = data.get("budget")
    if isinstance(budget, dict):
        calls = budget.get("calls", 0)
        st.caption(
            f"Token budget: used {budget.get('output_tokens_used')} output tokens over "
            f"{calls} call{'s' if calls != 1 else ''} (max {budget.get('max_output_tokens_per_call')} "
            f"per call) · question limit {budget.get('max_question_chars')} characters · "
            f"seed {data.get('seed', '-')}"
        )
    retries = data.get("network_retries") or []
    if retries:
        st.info(f"OpenAI had {len(retries)} transient error(s); recovered with retry and backoff.")


st.set_page_config(page_title="/ask Demo", layout="wide")
st.title("`/ask` Demo")
st.caption(
    "Ask a question and get a structured answer from a FastAPI `/ask` endpoint, "
    "with tokens, latency, cost, and a validation + retry trail."
)

base_url = st.sidebar.text_input(
    "API base URL", os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
)

# Left: ask and read the answer. Right: what happened under the hood.
left, right = st.columns([3, 2], gap="large")

with left:
    with st.form("ask_form"):
        question = st.text_area(
            "Question",
            "What is Retrieval-Augmented Generation in one sentence?",
            height=100,
            max_chars=1000,  # matches the API's MAX_QUESTION_CHARS
        )
        model = st.selectbox("Model", MODELS, index=0)
        force_bad = st.checkbox(
            "Force a bad first response to demo validation + retry",
            value=False,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    payload = build_payload(question, model, force_bad)

    with st.expander("Request (equivalent curl)"):
        st.code(render_curl(base_url, payload), language="bash")

    if st.button("Check API health"):
        status, data = call_json("GET", f"{base_url.rstrip('/')}/health")
        st.markdown(f"**HTTP {status}**" if status else "**Not connected**")
        show_data(data)

data = None
if submitted:
    with left:
        with st.spinner("Calling /ask..."):
            # include_trace powers the "What went into / came out of the model" sections.
            status, data = call_json(
                "POST", f"{base_url.rstrip('/')}/ask", {**payload, "include_trace": True}
            )
        st.markdown("### Response")
        st.markdown(f"**HTTP {status}**" if status else "**Request failed**")
        render_response_summary(data)

with right:
    st.markdown("### Under the hood")
    if data is None:
        st.caption("Ask a question to see the attempts, the exact model input and output, and the raw API response.")
    else:
        render_attempts(data)
        render_trace(data)
        with st.expander("Raw JSON (API response)"):
            show_data(data)
