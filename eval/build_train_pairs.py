"""Training data for fine-tuning the embedding model: (issue, the function its fix changed, look-alikes).

Usage:  uv run python eval/build_train_pairs.py data/swebench/train/swe_train.parquet [--per-repo 150]

Source: SWE-bench's *train* split (19,008 issues, 35 repos). None of its repos is one of the 12
eval repos, so nothing about the dev/test issues leaks into training (checked below, and the
script refuses to run if that ever changes).

For each issue (at most --per-repo per repo, so pandas' 5,049 issues don't dominate):
  1. download each changed .py file at the base commit (raw.githubusercontent.com, one small
     request per file, no clone; test files skipped like in search),
  2. chunk it exactly like the index does, and find the gold chunks with the same
     `gold_chunks` the eval uses,
  3. write one line: the issue text, each gold chunk (positive), and up to 7 other chunks of
     the same files (hard negatives: same file, same vocabulary, but not what the fix changed).
Chunk text is `chunk_text(chunk)` (path + name + code), exactly what the index embeds.

Output: data/swebench/train/pairs.jsonl (resumes: issues already written are skipped).
"""

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from repo_intel.chunker import chunk_file, is_test_file
from repo_intel.embedder import chunk_text
from repo_intel.evaluation import gold_chunks, parse_changed_files

EVAL_REPOS = {"django/django", "sympy/sympy", "astropy/astropy", "matplotlib/matplotlib", "mwaskom/seaborn",
              "pallets/flask", "psf/requests", "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest",
              "scikit-learn/scikit-learn", "sphinx-doc/sphinx"}
OUTPUT = Path("data/swebench/train/pairs.jsonl")
HARD_NEGATIVES = 7
MAX_FILE_BYTES = 400_000  # skip generated giants; they'd be one huge module chunk anyway


def fetch(http: httpx.Client, repo: str, commit: str, path: str) -> bytes | None:
    for attempt in range(4):
        try:
            response = http.get(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}")
            if response.status_code == 200:
                return response.content
            if response.status_code == 404:
                return None
        except httpx.HTTPError:
            pass
        time.sleep(2 ** attempt)
    return None


def build_example(http: httpx.Client, row: dict) -> dict | None:
    changed, _ = parse_changed_files(row["patch"])
    paths = [p for p in changed if p.endswith(".py") and not is_test_file(p)]
    chunks = []
    for path in paths:
        data = fetch(http, row["repo"], row["base_commit"], path)
        if data is not None and len(data) <= MAX_FILE_BYTES:
            chunks += chunk_file(data, path)
    gold = gold_chunks(row["patch"], chunks)
    if not gold:
        return None  # only new code, or files we couldn't read: no positive to learn from
    others = [c for c in chunks if c not in gold and c.kind != "module"]
    negatives = random.Random(row["instance_id"]).sample(others, min(HARD_NEGATIVES, len(others)))
    return {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "query": row["problem_statement"],
        "positives": [chunk_text(c) for c in gold],
        "negatives": [chunk_text(c) for c in negatives],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("--per-repo", type=int, default=150)
    parser.add_argument("--limit", type=int, help="only this many issues in total (a quick test)")
    args = parser.parse_args()

    rows = pq.read_table(args.parquet, columns=["repo", "instance_id", "base_commit", "patch",
                                                "problem_statement"]).to_pylist()
    if {r["repo"] for r in rows} & EVAL_REPOS:
        raise SystemExit("training data shares a repo with the eval set: refusing (leakage)")
    by_repo = defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)
    picked = []
    for repo, repo_rows in sorted(by_repo.items()):
        picked += random.Random(repo).sample(repo_rows, min(args.per_repo, len(repo_rows)))
    picked = picked[:args.limit] if args.limit else picked

    done = set()
    if OUTPUT.exists():
        done = {json.loads(line)["instance_id"] for line in OUTPUT.read_text(encoding="utf-8").splitlines()}
    todo = [r for r in picked if r["instance_id"] not in done]
    print(f"{len(picked)} issues picked from {len(by_repo)} repos, {len(done)} already done", flush=True)

    start, written, skipped = time.perf_counter(), 0, 0
    with httpx.Client(timeout=60, follow_redirects=True) as http, ThreadPoolExecutor(8) as pool, \
            OUTPUT.open("a", encoding="utf-8") as out:
        for n, example in enumerate(pool.map(lambda r: build_example(http, r), todo), 1):
            if example is None:
                skipped += 1
            else:
                out.write(json.dumps(example) + "\n")
                written += 1
            if n % 100 == 0:
                out.flush()
                print(f"{n}/{len(todo)}: {written} written, {skipped} skipped, "
                      f"{time.perf_counter() - start:.0f}s", flush=True)
    print(f"done: {written} written, {skipped} skipped (no gold function) in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
