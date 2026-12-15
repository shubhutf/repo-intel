"""Generate plans for dev issues and score the LLM's file picks against the real fix.

Usage:
  uv run python eval/run_plan_eval.py data/swebench/swe_lite_test.parquet dev --limit 5
  uv run python eval/run_plan_eval.py eval/gsoc_issues.parquet gsoc --docs-list

The question: is the LLM's first file right more often than search's first file?
Same snapshots and search as run_eval.py (hybrid, the production pipeline); the LLM
sees the best chunk of each of search's top 10 files. Each call uses one request of
the provider's daily quota, so --limit picks instances spread evenly over the split.
--docs-list also shows the LLM the separate docs/config list (the best window of each of
the top 3 docs files), as the plan command does; a fix's docs/config files then count too.
Results: one JSON line per instance in eval/results/plans_<model>_<split>.jsonl;
a stopped run resumes where it left off.
"""

import argparse
import json
import time

from fetch_repos import SPLITS
from run_eval import RESULTS_DIR, done_ids, instances_by_repo
from snapshot_chunks import load_snapshot

from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher
from repo_intel.evaluation import gold_chunks
from repo_intel.llm import LLMClient, LLMError, load_config
from repo_intel.plan import CHUNKS_PER_FILE, generate_plan, name_matches
from repo_intel.search import rank_chunks, rank_files


def spread(items: list, limit: int | None) -> list:
    """limit items spread evenly over the list (all of them if limit is None)."""
    if limit is None or limit >= len(items):
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--limit", type=int, help="only this many instances, spread over the split")
    parser.add_argument("--per-file", type=int, default=CHUNKS_PER_FILE, help="chunks shown per top file")
    parser.add_argument("--docs-list", action="store_true", help="also show the LLM the docs/config list")
    args = parser.parse_args()

    config = load_config()
    client = LLMClient(config)
    per_file = "" if args.per_file == 1 else f"_{args.per_file}perfile"  # 1 = the Day 11 file name
    docs_list = "+docslist" if args.docs_list else ""
    results_file = RESULTS_DIR / f"plans_{config.model.replace('/', '_')}{per_file}{docs_list}_{args.split}.jsonl"
    done = done_ids(results_file)

    groups = instances_by_repo(args.parquet, args.split)
    everything = sorted((i for _, instances in groups for i in instances), key=lambda i: i.instance_id)
    chosen = [i for i in spread(everything, args.limit) if i.instance_id not in done]
    print(f"{len(chosen)} instances to plan ({len(done)} already done), model {config.model}")

    searcher = Searcher(Embedder())
    snapshots = {}
    for instance in chosen:
        if instance.repo not in snapshots:
            snapshots[instance.repo] = load_snapshot(instance.repo)
        all_chunks = snapshots[instance.repo][instance.instance_id]
        docs = searcher.search_docs(all_chunks, instance.problem_statement) if args.docs_list else None
        chunks, scores = searcher.search(all_chunks, instance.problem_statement)
        search_files = [hit.file_path for hit in rank_files(chunks, scores, 10)]
        search_first_chunk = rank_chunks(chunks, scores, 1)[0].chunk

        start = time.perf_counter()
        try:
            plan = generate_plan(client, instance.problem_statement, chunks, scores, per_file=args.per_file, docs=docs)
        except LLMError as error:
            print(f"{instance.instance_id}: FAILED: {error}")
            continue
        seconds = time.perf_counter() - start

        gold = set(instance.gold_files)
        gold_functions = gold_chunks(instance.patch, all_chunks)  # [] when the fix only adds new code
        llm_files = [f.path for f in plan.files]
        gold_docs = sorted(f for f in gold if not f.endswith(".py"))
        named = [(f.path, name) for f in plan.files for name in f.functions]  # in the LLM's order
        hits = [any(_is(c, path, name) for c in gold_functions) for path, name in named]
        record = {
            "instance_id": instance.instance_id,
            "gold_files": instance.gold_files,
            "search_top_10": search_files,
            "gold_in_context": bool(gold & set(search_files)),
            "search_first_right": bool(search_files) and search_files[0] in gold,
            "llm_files": llm_files,
            "llm_first_right": bool(llm_files) and llm_files[0] in gold,
            "llm_any_right": bool(gold & set(llm_files)),
            "gold_functions": [f"{c.file_path}::{c.name}" for c in gold_functions],
            "gold_function_in_context": any(c in plan.context for c in gold_functions),
            "gold_docs": gold_docs,  # docs/config files the fix changed (SWE-bench: none)
            "gold_doc_in_context": any(c.file_path in gold_docs for c in plan.context),
            "llm_names_gold_doc": bool(set(gold_docs) & set(llm_files)),
            "llm_names_a_doc": any(not f.endswith(".py") for f in llm_files),
            "search_first_function_right": search_first_chunk in gold_functions,
            "llm_first_function_right": bool(hits) and hits[0],
            "llm_any_function_right": any(hits),
            "hallucinations": plan.hallucinations,
            "new_functions": plan.new_functions,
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


def _is(chunk, path: str, llm_name: str) -> bool:
    """Does the function the LLM named (path + name) refer to this chunk?"""
    return chunk.file_path == path and name_matches(llm_name, chunk.name)


def summarize(results_file):
    records = [json.loads(line) for line in results_file.read_text().splitlines()]
    if not records:
        return

    def pct(key, rows):
        return f"{100 * sum(r[key] for r in rows) / len(rows):.1f}%"

    print(f"\n{len(records)} plans. Files: search #1 right {pct('search_first_right', records)}, "
          f"LLM #1 right {pct('llm_first_right', records)}, LLM names a gold file {pct('llm_any_right', records)}, "
          f"gold file in the context {pct('gold_in_context', records)}, plans with a made-up name "
          f"{100 * sum(bool(r['hallucinations']) for r in records) / len(records):.1f}%")
    # Function level: only fixes that edit an existing function (as in run_eval.py).
    with_gold = [r for r in records if r.get("gold_functions")]
    if with_gold and "llm_first_function_right" in with_gold[0]:
        print(f"Functions ({len(with_gold)} fixes that edit existing code): search #1 right "
              f"{pct('search_first_function_right', with_gold)}, LLM #1 right {pct('llm_first_function_right', with_gold)}, "
              f"LLM names a gold function {pct('llm_any_function_right', with_gold)}, "
              f"gold function in the context {pct('gold_function_in_context', with_gold)}")
    with_docs = [r for r in records if r.get("gold_docs")]
    if "llm_names_a_doc" in records[0]:
        print(f"Docs: plans naming a docs/config file {pct('llm_names_a_doc', records)}"
              + (f"; {len(with_docs)} fixes that change one: LLM names it {pct('llm_names_gold_doc', with_docs)}, "
                 f"shown to the LLM {pct('gold_doc_in_context', with_docs)}" if with_docs else ""))


if __name__ == "__main__":
    main()
