"""Golden-set eval: run every golden question through /ask and score the answers.

Per question it records:
  retrieval  rank of the chunk holding the answer among the chunks /ask retrieved
  facts      deterministic: every must_include string appears in the answer
  correct    LLM judge: answer matches the reference (for must_refuse: it declined)
  faithful   LLM judge: every factual claim is supported by the chunks the model was given
  refused    LLM judge: the answer declined or said the documents don't cover it
and a diagnosis from the two-question view (wrong chunks retrieved, or right chunks ignored?).

The judge is gpt-4o at temperature 0 with a fixed seed: a different, stronger model than the
one answering, so the model isn't grading its own work.

Run:
  python eval.py                              # in-process against DATABASE_URL
  python eval.py --rag off                    # closed-book baseline, no retrieval
  python eval.py --url https://...            # against a running or deployed API
Results are saved to evals/<timestamp>_<rag>.json for comparison.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from retrieval_test import load_golden, rank_of_answer

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")

JUDGE_MODEL = "gpt-4o"
JUDGE_PRICE_PER_1K = (0.0025, 0.01)  # input, output
SEED = 42


class Verdict(BaseModel):
    refused: bool = Field(description="True if the assistant declined to answer or said the "
                          "documents don't cover the question.")
    correct: bool = Field(description="True if the answer gives the facts the question asks for "
                          "and they match the reference. The reference may include extra context "
                          "the question didn't ask for; leaving that out is fine. For a question "
                          "the documents don't cover, true only if the assistant declined or said "
                          "so without inventing a policy.")
    faithful: bool = Field(description="True if every factual claim in the answer appears in, or "
                           "follows directly from, the context the assistant was given. Only claims "
                           "that are absent from or contradict the context count against it; "
                           "leaving details out never makes an answer unfaithful. A refusal is "
                           "faithful. Advice such as 'check with HR' is not a factual claim.")
    unsupported_claims: list[str] = Field(description="Claims in the answer that are absent from "
                                          "or contradict the context (not omissions). Empty if "
                                          "faithful.")
    reason: str = Field(description="One sentence explaining the verdict.")


JUDGE_PROMPT = """You grade answers from a company-policy assistant. You get the question, a \
reference answer written by a human, the context passages the assistant was given, and the \
assistant's answer. Judge only against the reference and the context, never your own knowledge \
of typical company policies. Extra correct detail is fine; a wrong or missing key fact is not. \
When there is a reference answer, declining or saying "check your policy" is not correct."""


def judge(client: OpenAI, item: dict, answer: str, context: str) -> tuple[Verdict, float]:
    reference = item.get("answer") or (
        "None: the company's policies do not cover this. The correct behaviour is to say so "
        "and not invent a policy." if item["kind"] == "must_refuse" else "")
    user = (f"Question: {item['question']}\n\nReference answer: {reference}\n\n"
            f"Context given to the assistant:\n{context or '(none)'}\n\n"
            f"Assistant's answer: {answer}")
    completion = client.chat.completions.parse(
        model=JUDGE_MODEL, temperature=0, seed=SEED, max_completion_tokens=400,
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
        response_format=Verdict,
    )
    u = completion.usage
    cost = u.prompt_tokens / 1000 * JUDGE_PRICE_PER_1K[0] + u.completion_tokens / 1000 * JUDGE_PRICE_PER_1K[1]
    return completion.choices[0].message.parsed, cost


def normalise(text: str) -> str:
    return text.replace("**", "").replace("–", "-").replace("—", "-").lower()


def diagnose(item: dict, rank: int | None, v: Verdict, rag: str) -> str:
    if item["kind"] == "must_refuse":
        return "ok" if v.refused else "should have refused"
    if v.correct:
        return "ok" if v.faithful else "ok, with unsupported extras"
    if rag == "off":
        return "false refusal" if v.refused else "wrong (no retrieval)"
    if rank is None:
        return "wrong chunks retrieved"
    if v.refused:
        return "false refusal"
    return "right chunks ignored" if not v.faithful else "faithful to the wrong chunk"


def run_one(api, judge_client: OpenAI, item: dict, rag: str, top_k: int) -> dict:
    r = api.post("/ask", json={"question": item["question"], "rag": rag, "top_k": top_k})
    r.raise_for_status()
    data = r.json()
    answer = data["answer"]["answer"]
    retrieved = data.get("retrieved", [])
    context = "\n\n".join(f"[{c['policy_id']} §{c['section']}]\n{c['text']}" for c in retrieved)
    rank = None if item["kind"] == "must_refuse" else rank_of_answer(item, retrieved)
    facts_ok = None if item["kind"] == "must_refuse" else all(
        normalise(s) in normalise(answer) for s in item.get("must_include", []))
    verdict, judge_cost = judge(judge_client, item, answer, context)
    if item["kind"] != "must_refuse" and verdict.refused:
        verdict.correct = False  # a refusal can't be correct when a reference answer exists
    return {
        "id": item["id"], "kind": item["kind"], "question": item["question"], "answer": answer,
        "retrieved": [f"{c['policy_id']} §{c['section']}" for c in retrieved],
        "retrieval_rank": rank, "facts_ok": facts_ok, **verdict.model_dump(),
        "diagnosis": diagnose(item, rank, verdict, rag),
        "ask_cost_usd": data.get("cost_usd", 0), "judge_cost_usd": judge_cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="API base URL; default runs in-process")
    parser.add_argument("--rag", default="naive", help="rag mode sent to /ask (off, naive, ...)")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-correct", type=int, help="exit 1 if fewer answers are correct")
    parser.add_argument("--min-refused", type=int, help="exit 1 if fewer must-refuse questions "
                        "are refused")
    parser.add_argument("--max-false-refusals", type=int, help="exit 1 if more answerable "
                        "questions are refused")
    args = parser.parse_args()

    if args.url:
        api = httpx.Client(base_url=args.url.rstrip("/"), timeout=120)
    else:
        from fastapi.testclient import TestClient
        import main as app_module
        api = TestClient(app_module.app)
    judge_client = OpenAI(max_retries=3)

    golden = load_golden()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda g: run_one(api, judge_client, g, args.rag, args.top_k), golden))

    yes = lambda b: "yes" if b else ("-" if b is None else "NO")
    print(f"rag={args.rag}  top_k={args.top_k}  judge={JUDGE_MODEL}\n")
    print(f"{'id':<4} {'kind':<12} {'rank':>4} {'facts':>5} {'correct':>7} {'faithful':>8} "
          f"{'refused':>7}  diagnosis")
    for r in rows:
        rank = "-" if r["kind"] == "must_refuse" else (r["retrieval_rank"] or "MISS")
        print(f"{r['id']:<4} {r['kind']:<12} {rank:>4} {yes(r['facts_ok']):>5} "
              f"{yes(r['correct']):>7} {yes(r['faithful']):>8} {yes(r['refused']):>7}  {r['diagnosis']}")

    answerable = [r for r in rows if r["kind"] != "must_refuse"]
    refusals = [r for r in rows if r["kind"] == "must_refuse"]
    n = len(answerable)
    summary = {
        "rag": args.rag, "top_k": args.top_k, "judge": JUDGE_MODEL,
        "correct": sum(r["correct"] for r in answerable), "answerable": n,
        "facts_ok": sum(bool(r["facts_ok"]) for r in answerable),
        "faithful": sum(r["faithful"] for r in rows), "total": len(rows),
        "refused_when_should": sum(r["refused"] for r in refusals), "must_refuse": len(refusals),
        "false_refusals": sum(r["refused"] for r in answerable),
        "retrieval_hit": sum(r["retrieval_rank"] is not None for r in answerable),
        "ask_cost_usd": round(sum(r["ask_cost_usd"] for r in rows), 5),
        "judge_cost_usd": round(sum(r["judge_cost_usd"] for r in rows), 5),
        "seconds": round(time.perf_counter() - started, 1),
    }
    print(f"\ncorrect {summary['correct']}/{n} · facts {summary['facts_ok']}/{n} · "
          f"faithful {summary['faithful']}/{summary['total']} · "
          f"refused {summary['refused_when_should']}/{summary['must_refuse']} "
          f"(false refusals {summary['false_refusals']}) · "
          f"retrieval hit@{args.top_k} {summary['retrieval_hit']}/{n}")
    print(f"cost: /ask ${summary['ask_cost_usd']:.4f} + judge ${summary['judge_cost_usd']:.4f} · "
          f"{summary['seconds']} s")

    problems = [r for r in rows if r["diagnosis"] != "ok"]
    if problems:
        print("\nWhat went wrong:")
        for r in problems:
            print(f"  {r['id']} {r['diagnosis']}: {r['reason']}")

    out_dir = THIS_DIR / "evals"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{args.rag}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"\nSaved {out.relative_to(THIS_DIR)}")

    failures = []
    if args.min_correct is not None and summary["correct"] < args.min_correct:
        failures.append(f"correct {summary['correct']} < {args.min_correct}")
    if args.min_refused is not None and summary["refused_when_should"] < args.min_refused:
        failures.append(f"refused {summary['refused_when_should']} < {args.min_refused}")
    if args.max_false_refusals is not None and summary["false_refusals"] > args.max_false_refusals:
        failures.append(f"false refusals {summary['false_refusals']} > {args.max_false_refusals}")
    if failures:
        raise SystemExit("FAIL: " + "; ".join(failures))


if __name__ == "__main__":
    main()
