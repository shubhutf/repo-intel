"""Every headline number with a 95% bootstrap interval, and the paired tests behind each "better".

No model and no LLM: reads the saved results in eval/results/. Usage:

    uv run python eval/report.py dev

A number like 82.1% means little without how much it could move on other issues: with 117
issues, one issue is 0.85 points. So each result gets an interval (bootstrap, 10,000 draws),
and each comparison is made on the same issues (paired), with:
  - the difference and its interval (resampling the issues for both methods together), and
  - the exact McNemar p-value: of the issues where the two methods disagree, is the split
    more uneven than coin flips would give?
"""

import argparse
import json
from pathlib import Path

from repo_intel.evaluation import bootstrap_ci, mcnemar_exact

RESULTS = Path(__file__).parent / "results"
KS = ["1", "3", "5", "10"]

RETRIEVAL = {  # result file stem (without _<split>) -> label
    "bm25file-all": "Whole-file BM25, all .py files (SWE-bench paper style)",
    "bm25file-notests": "Whole-file BM25, test files skipped",
    "dense": "Dense only (baseline)",
    "dense@bge-small-repo-intel": "Dense only, fine-tuned bge-small",
    "bm25": "BM25 only",
    "hybrid": "Hybrid (BM25 + dense)",
    "hybrid+bm25win+noex": "Hybrid + BM25 windows + skip examples (production)",
    "hybrid+bm25win+noex@bge-small-repo-intel": "Production, fine-tuned bge-small",
    "hybrid+bm25win+noex+text": "Production + docs/configs ranked together with code (rejected)",
    "hybrid+bm25win+noex+docslist": "Production + separate docs/config list (top 3 docs shown)",
}
PLANS = {
    "plans_gemini-3.5-flash-lite": "One-shot plan, 1 chunk per file",
    "plans_gemini-3.5-flash-lite_3perfile": "One-shot plan, 3 chunks per file",
    "agent_gemini-3.5-flash-lite": "Agent (4 tool steps)",
}
PAIRS = [  # (new, old): is new better than old, on the same issues?
    ("hybrid+bm25win+noex", "bm25file-all"),
    ("hybrid+bm25win+noex", "bm25file-notests"),
    ("hybrid+bm25win+noex", "dense"),
    ("hybrid+bm25win+noex", "bm25"),
    ("dense@bge-small-repo-intel", "dense"),
    ("hybrid+bm25win+noex@bge-small-repo-intel", "hybrid+bm25win+noex"),
    ("agent_gemini-3.5-flash-lite", "plans_gemini-3.5-flash-lite_3perfile"),
    ("hybrid+bm25win+noex+text", "hybrid+bm25win+noex"),
    ("hybrid+bm25win+noex+docslist", "hybrid+bm25win+noex"),
]


def load(stem: str, split: str) -> dict[str, dict] | None:
    path = RESULTS / f"{stem}_{split}.jsonl"
    if not path.exists():
        return None
    return {r["instance_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def metrics(record: dict, py_only: bool = False) -> dict[str, float]:
    """The per-issue scores of one result line (1.0 / 0.0 for right / wrong).
    py_only adds recall on the .py gold files alone (for the mined set, whose fixes also touch
    docs and configs, which are not indexed)."""
    if "recall" in record:  # retrieval run
        scores = {f"file R@{k}": record["recall"][k] for k in KS}
        py_ranks = [rank for file, rank in record.get("gold_ranks", {}).items() if file.endswith(".py")]
        if py_only and py_ranks:  # issues whose fix touches no .py file have no .py answer
            scores.update({f"file R@{k} .py only": sum(r is not None and r <= int(k) for r in py_ranks) / len(py_ranks)
                           for k in KS})
        doc_gold = [f for f in record.get("gold_files", []) if not f.endswith(".py")]
        if "doc_ranks" in record and doc_gold:  # docs list: is each gold docs/config file in its top 3?
            scores["docs/config gold in docs list"] = sum(record["doc_ranks"].get(f, 99) <= 3 for f in doc_gold) / len(doc_gold)
        if record.get("function_recall") is not None:  # fixes that only add code have no function answer
            scores.update({f"function R@{k}": record["function_recall"][k] for k in KS})
        return scores
    scores = {"first file right": float(record["llm_first_right"])}
    if record["gold_functions"]:
        scores["first function right"] = float(bool(record["llm_first_function_right"]))
    return scores


def table(records: dict[str, dict], py_only: bool = False) -> dict[str, list[float]]:
    columns: dict[str, list[float]] = {}
    for record in records.values():
        for name, value in metrics(record, py_only).items():
            columns.setdefault(name, []).append(value)
    return columns


def fmt(mean, low, high, signed=False):
    sign = "+" if signed else ""
    return f"{100 * mean:{sign}.1f} [{100 * low:{sign}.1f}, {100 * high:{sign}.1f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test", "gsoc"])
    split = parser.parse_args().split

    print(f"## {split} split: mean % [95% bootstrap interval]\n")
    for group in (RETRIEVAL, PLANS):
        for stem, label in group.items():
            records = load(stem, split)
            if records is None:
                continue
            print(f"{label} (n={len(records)})")
            for name, values in table(records, split == "gsoc").items():
                print(f"  {name:<22} {fmt(*bootstrap_ci(values))}  (n={len(values)})")
        print()

    print("## Paired comparisons (same issues): difference in points [95% interval], wins/losses, McNemar p\n")
    for new, old in PAIRS:
        a, b = load(new, split), load(old, split)
        if a is None or b is None:
            continue
        common = sorted(a.keys() & b.keys())
        print(f"{PLANS.get(new) or RETRIEVAL[new]}  vs  {PLANS.get(old) or RETRIEVAL[old]} (n={len(common)})")
        for name in table({i: a[i] for i in common}):
            ids = [i for i in common if name in metrics(a[i]) and name in metrics(b[i])]
            if not ids:  # e.g. whole-file BM25 has no function ranking
                continue
            new_scores = [metrics(a[i])[name] for i in ids]
            old_scores = [metrics(b[i])[name] for i in ids]
            # McNemar needs right/wrong: recall@k is 0/1 for single-file fixes, and counted as
            # "right" only when every gold file is found otherwise.
            wins = sum(x == 1 and y < 1 for x, y in zip(new_scores, old_scores))
            losses = sum(y == 1 and x < 1 for x, y in zip(new_scores, old_scores))
            print(f"  {name:<22} {fmt(*bootstrap_ci(new_scores, old_scores), signed=True)}  "
                  f"won {wins}, lost {losses}, p = {mcnemar_exact(wins, losses):.3g}")
        print()


if __name__ == "__main__":
    main()
