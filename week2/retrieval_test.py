"""Retrieval test: does /search bring back the chunk that holds the answer? No chat model.

This is the first half of the two-question diagnosis ("wrong chunks retrieved?"). A question
counts as a hit@k if one of the top k chunks comes from an expected document and contains
the golden fact; a question with "needs" counts only when every listed fact is retrieved. must_refuse questions have no right chunk; their top score is shown so a
refusal threshold can be chosen.

Run:
  python retrieval_test.py                      # in-process against DATABASE_URL
  python retrieval_test.py --mode keyword
  python retrieval_test.py --url https://...    # against a running API
"""

import argparse
import json
from pathlib import Path

import httpx

GOLDEN = Path(__file__).resolve().parent / "golden.jsonl"


def load_golden() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]


def clean(text: str) -> str:
    return text.replace("**", "").lower()


def rank_of_answer(item: dict, results: list[dict]) -> int | None:
    """1-based rank of the first chunk that holds the answer, or None. An empty fact means any
    chunk from an expected document counts (used for the policy-id question)."""
    if item.get("needs"):  # every (doc, fact) pair must be retrieved; rank = the worst of them
        ranks = [rank_of_answer({"docs": [doc], "fact": fact}, results) for doc, fact in item["needs"]]
        return None if None in ranks else max(ranks)
    fact = clean(item["fact"])
    for i, hit in enumerate(results, start=1):
        if hit["doc"] in item["docs"] and fact in clean(hit["text"]):
            return i
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", help="API base URL; default runs in-process")
    parser.add_argument("--mode", default="vector", choices=["vector", "keyword"])
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--min-hit1", type=int, help="exit 1 if fewer questions hit at rank 1")
    parser.add_argument("--min-hitk", type=int, help="exit 1 if fewer questions hit in the top k")
    args = parser.parse_args()

    if args.url:
        client = httpx.Client(base_url=args.url.rstrip("/"), timeout=90)
    else:
        from fastapi.testclient import TestClient
        import main as api
        client = TestClient(api.app)

    golden = load_golden()
    answerable = [g for g in golden if g["kind"] != "must_refuse"]
    ranks: dict[str, int | None] = {}
    print(f"mode={args.mode}  k={args.k}\n")
    print(f"{'id':<4} {'kind':<12} {'rank':>4}  {'top score':>9}  top chunk")
    for item in golden:
        r = client.get("/search", params={"q": item["question"], "k": args.k, "mode": args.mode})
        r.raise_for_status()
        results = r.json()["results"]
        top = results[0] if results else None
        top_text = f"{top['doc']} > {top['section']}" if top else "(nothing)"
        top_score = f"{top['score']:.3f}" if top else "-"
        if item["kind"] == "must_refuse":
            print(f"{item['id']:<4} {item['kind']:<12} {'-':>4}  {top_score:>9}  {top_text}")
            continue
        rank = rank_of_answer(item, results)
        ranks[item["id"]] = rank
        flag = rank if rank else "MISS"
        print(f"{item['id']:<4} {item['kind']:<12} {flag:>4}  {top_score:>9}  {top_text}")

    n = len(answerable)
    hit1 = sum(1 for r in ranks.values() if r == 1)
    hitk = sum(1 for r in ranks.values() if r)
    mrr = sum(1 / r for r in ranks.values() if r) / n
    print(f"\nhit@1 {hit1}/{n}   hit@{args.k} {hitk}/{n}   MRR {mrr:.3f}")

    failures = []
    if args.min_hit1 is not None and hit1 < args.min_hit1:
        failures.append(f"hit@1 {hit1} < {args.min_hit1}")
    if args.min_hitk is not None and hitk < args.min_hitk:
        failures.append(f"hit@{args.k} {hitk} < {args.min_hitk}")
    if failures:
        raise SystemExit("FAIL: " + "; ".join(failures))


if __name__ == "__main__":
    main()
