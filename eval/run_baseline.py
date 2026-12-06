"""Baseline eval: plain dense search on every instance of a split, at its base commit.

Usage:
  uv run python eval/run_baseline.py data/swebench/swe_lite_test.parquet dev --dry-run
  uv run python eval/run_baseline.py data/swebench/swe_lite_test.parquet dev

For each instance: check out the repo at base_commit (already fetched by fetch_repos.py),
chunk its source files (test files skipped), embed them (cached: unchanged code is never
embedded twice, even across commits), search with the issue text only, and record where
the gold files rank. One JSON line per instance goes to eval/results/, so a stopped run
resumes where it left off.

--dry-run only checks out and chunks, and counts how many distinct chunks would need
embedding (source vs test files). That tells us the cost before we pay it.
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

from fetch_repos import SPLIT_FILE, checkout, repo_dir  # same folder, so importable when run as a script
from repo_intel.chunker import chunk_repo, is_test_file
from repo_intel.embedder import Embedder, chunk_text
from repo_intel.evaluation import gold_chunks, load_swebench, recall_at_k
from repo_intel.search import search_chunks, search_files

KS = (1, 3, 5, 10)
RESULTS_DIR = Path(__file__).parent / "results"
SECONDS_PER_CHUNK = 0.064  # bge-small on this laptop's CPU, measured on Day 2


def instances_by_repo(parquet: str, split: str):
    """Instances of the split grouped by repo, smallest repo first (problems show up early)."""
    wanted = set(json.loads(SPLIT_FILE.read_text())[split])
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted:
            by_repo[instance.repo].append(instance)
    return sorted(by_repo.items(), key=lambda kv: len(kv[1]))


def dry_run(groups):
    seen = {"source": set(), "tests": set()}
    for repo, instances in groups:
        path = repo_dir(repo)
        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            t = time.perf_counter()
            checkout(path, instance.base_commit)
            new = {"source": 0, "tests": 0}
            for chunk in chunk_repo(path):
                side = "tests" if is_test_file(chunk.file_path) else "source"
                text = chunk_text(chunk)
                if text not in seen[side]:
                    seen[side].add(text)
                    new[side] += 1
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: "
                  f"+{new['source']} source, +{new['tests']} test chunks ({time.perf_counter() - t:.0f}s)", flush=True)
        print(f"[{repo}] totals so far: {len(seen['source'])} source, {len(seen['tests'])} test chunks", flush=True)
    for side, texts in seen.items():
        hours = len(texts) * SECONDS_PER_CHUNK / 3600
        print(f"distinct {side} chunks: {len(texts)} (~{hours:.1f} h to embed)", flush=True)


def evaluate(groups, results_file: Path):
    done = set()
    if results_file.exists():
        done = {json.loads(line)["instance_id"] for line in results_file.read_text().splitlines()}
    embedder = Embedder()

    for repo, instances in groups:
        path = repo_dir(repo)
        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            if instance.instance_id in done:
                continue
            t = time.perf_counter()
            checkout(path, instance.base_commit)
            chunks = [c for c in chunk_repo(path) if not is_test_file(c.file_path)]
            new_chunks = len(chunks) - embedder.count_cached(chunks)
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: "
                  f"{len(chunks)} chunks, {new_chunks} to embed", flush=True)

            vectors = embedder.embed_chunks(chunks)
            query = embedder.embed_query(instance.problem_statement)
            ranking = [hit.file_path for hit in search_files(query, chunks, vectors, k=len(chunks))]
            # Rank of each gold file in the full ranking (1 = top), None if it wasn't indexed.
            gold_ranks = {f: ranking.index(f) + 1 if f in ranking else None for f in instance.gold_files}

            # Function level: where do the chunks the fix edits rank among all chunks?
            chunk_rank = {id(hit.chunk): rank for rank, hit in enumerate(search_chunks(query, chunks, vectors, len(chunks)), 1)}
            gold = gold_chunks(instance.patch, chunks)
            gold_chunk_ranks = {f"{c.file_path}::{c.name}": chunk_rank[id(c)] for c in gold}
            record = {
                "instance_id": instance.instance_id,
                "repo": repo,
                "gold_files": instance.gold_files,
                "gold_ranks": gold_ranks,
                "top_10": ranking[:10],
                "recall": {k: recall_at_k(ranking, instance.gold_files, k) for k in KS},
                "gold_chunk_ranks": gold_chunk_ranks,
                # None when the fix only adds new code: no existing chunk can be the answer.
                "function_recall": {k: sum(r <= k for r in gold_chunk_ranks.values()) / len(gold) for k in KS}
                if gold else None,
                "chunks": len(chunks),
                "files": len(ranking),
                "new_chunks": new_chunks,
            }
            with results_file.open("a") as out:
                out.write(json.dumps(record) + "\n")
            print(f"    gold rank {list(gold_ranks.values())} of {len(ranking)} files, "
                  f"function rank {list(gold_chunk_ranks.values())} of {len(chunks)} chunks "
                  f"({time.perf_counter() - t:.0f}s)", flush=True)


def summarize(results_file: Path):
    """Mean recall@k over all instances, then per repo: file level, then function level."""
    records = [json.loads(line) for line in results_file.read_text().splitlines()]
    for level, field in [("FILE", "recall"), ("FUNCTION", "function_recall")]:
        # Function level skips fixes that only add new code: no existing chunk is the answer.
        scored = [r for r in records if r[field] is not None]
        groups = {"ALL": scored}
        for record in scored:
            groups.setdefault(record["repo"], []).append(record)

        print(f"\n{level + ' level':<26} {'n':>4} " + " ".join(f"{'R@' + str(k):>6}" for k in KS))
        for name, group in groups.items():
            means = [sum(r[field][str(k)] for r in group) / len(group) for k in KS]
            print(f"{name:<26} {len(group):>4} " + " ".join(f"{m:>6.1%}" for m in means))
        if len(scored) < len(records):
            print(f"({len(records) - len(scored)} instances only add new code: no function-level answer)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-only", action="store_true", help="just print the tables from saved results")
    parser.add_argument("--repos", nargs="*", help="only these repos, e.g. psf/requests")
    args = parser.parse_args()
    # Our own progress lines (e.g. "embedded 2048/9000 new chunks"); other libraries only on warnings.
    logging.basicConfig(level=logging.WARNING, format="    %(message)s")
    logging.getLogger("repo_intel").setLevel(logging.INFO)

    groups = instances_by_repo(args.parquet, args.split)
    if args.repos:
        groups = [(repo, instances) for repo, instances in groups if repo in args.repos]
    if args.dry_run:
        dry_run(groups)
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    results_file = RESULTS_DIR / f"baseline_{args.split}.jsonl"
    if not args.summary_only:
        evaluate(groups, results_file)
    summarize(results_file)


if __name__ == "__main__":
    main()
