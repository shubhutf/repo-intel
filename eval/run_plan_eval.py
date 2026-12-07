"""Generate plans for dev issues and score the LLM's file picks against the real fix.

Usage:
  uv run python eval/run_plan_eval.py data/swebench/swe_lite_test.parquet dev --limit 5

The question: is the LLM's first file right more often than search's first file?
Same snapshots and search as run_eval.py (hybrid, the production pipeline); the LLM
sees the best chunk of each of search's top 10 files. Each call uses one request of
the provider's daily quota, so --limit picks instances spread evenly over the split.
Results: one JSON line per instance in eval/results/plans_<model>_<split>.jsonl;
a stopped run resumes where it left off.
"""

import argparse
import json
import time

from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher
from repo_intel.llm import LLMClient, LLMError, load_config
from repo_intel.plan import generate_plan
from repo_intel.search import rank_files
from run_eval import RESULTS_DIR, instances_by_repo
from snapshot_chunks import load_snapshot


def spread(items: list, limit: int | None) -> list:
    """limit items spread evenly over the list (all of them if limit is None)."""
    if limit is None or limit >= len(items):
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="only this many instances, spread over the split")
    args = parser.parse_args()

    config = load_config()
    client = LLMClient(config)
    results_file = RESULTS_DIR / f"plans_{config.model.replace('/', '_')}_{args.split}.jsonl"
    done = set()
    if results_file.exists():
        done = {json.loads(line)["instance_id"] for line in results_file.read_text().splitlines()}

    groups = instances_by_repo(args.parquet, args.split)
    everything = sorted((i for _, instances in groups for i in instances), key=lambda i: i.instance_id)
    chosen = [i for i in spread(everything, args.limit) if i.instance_id not in done]
    print(f"{len(chosen)} instances to plan ({len(done)} already done), model {config.model}")

    searcher = Searcher(Embedder())
    snapshots = {}
    for instance in chosen:
        if instance.repo not in snapshots:
            snapshots[instance.repo] = load_snapshot(instance.repo)
        chunks, scores = searcher.search(snapshots[instance.repo][instance.instance_id], instance.problem_statement)
        search_files = [hit.file_path for hit in rank_files(chunks, scores, 10)]

        start = time.perf_counter()
        try:
            plan = generate_plan(client, instance.problem_statement, chunks, scores)
        except LLMError as error:
            print(f"{instance.instance_id}: FAILED: {error}")
            continue
        seconds = time.perf_counter() - start

        gold = set(instance.gold_files)
        llm_files = [f.path for f in plan.files]
        record = {
            "instance_id": instance.instance_id,
            "gold_files": instance.gold_files,
            "search_top_10": search_files,
            "gold_in_context": bool(gold & set(search_files)),
            "search_first_right": bool(search_files) and search_files[0] in gold,
            "llm_files": llm_files,
            "llm_first_right": bool(llm_files) and llm_files[0] in gold,
            "llm_any_right": bool(gold & set(llm_files)),
            "hallucinations": plan.hallucinations,
            "summary": plan.summary,
            "functions": {f.path: f.functions for f in plan.files},
            "steps": plan.steps,
            "seconds": round(seconds, 1),
        }
        with results_file.open("a") as out:
            out.write(json.dumps(record) + "\n")
        print(f"{instance.instance_id}: gold {instance.gold_files} | search #1 {search_files[:1]} "
              f"| LLM {llm_files} | made up {plan.hallucinations} ({seconds:.1f}s)", flush=True)

    summarize(results_file)


def summarize(results_file):
    records = [json.loads(line) for line in results_file.read_text().splitlines()]
    n = len(records)
    if not n:
        return
    def pct(key):
        return f"{100 * sum(r[key] for r in records) / n:.1f}%"
    print(f"\n{n} plans: search #1 right {pct('search_first_right')}, LLM #1 right {pct('llm_first_right')}, "
          f"LLM names a gold file {pct('llm_any_right')}, gold file was in the context {pct('gold_in_context')}, "
          f"plans with a made-up name {100 * sum(bool(r['hallucinations']) for r in records) / n:.1f}%")


if __name__ == "__main__":
    main()
