"""Run the agent on dev issues and score it exactly like the one-shot plans (run_plan_eval.py).

Usage:
  uv run python eval/run_agent_eval.py data/swebench/swe_lite_test.parquet dev --ids django__django-11099 ...
  uv run python eval/run_agent_eval.py data/swebench/swe_lite_test.parquet dev --limit 30

Same saved chunks and search as the other evals. The agent reads files at the issue's base commit
straight from git (GitFiles), so nothing is checked out. One issue costs up to MAX_STEPS + 2 LLM
calls (the free tier allows 500 a day), so pick issues with --ids or --limit.
Results: eval/results/agent_<model>_<split>.jsonl (resumes where it left off).
"""

import argparse
import json
import logging

from fetch_repos import repo_dir
from run_eval import RESULTS_DIR, instances_by_repo
from run_plan_eval import _is, spread
from snapshot_chunks import load_snapshot

from repo_intel.agent import AgentTools, GitFiles, run_agent
from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher
from repo_intel.evaluation import gold_chunks
from repo_intel.llm import LLMClient, LLMError, load_config
from repo_intel.search import rank_chunks, rank_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--ids", nargs="*", help="only these instances")
    parser.add_argument("--limit", type=int, help="only this many instances, spread over the split")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="    %(message)s")
    logging.getLogger("repo_intel.agent").setLevel(logging.INFO)  # one line per tool call

    config = load_config()
    client = LLMClient(config)
    results_file = RESULTS_DIR / f"agent_{config.model.replace('/', '_')}_{args.split}.jsonl"
    done = set()
    if results_file.exists():
        done = {json.loads(line)["instance_id"] for line in results_file.read_text().splitlines()}

    everything = sorted((i for _, group in instances_by_repo(args.parquet, args.split) for i in group),
                        key=lambda i: i.instance_id)
    chosen = [i for i in everything if i.instance_id in args.ids] if args.ids else spread(everything, args.limit)
    chosen = [i for i in chosen if i.instance_id not in done]
    print(f"{len(chosen)} instances ({len(done)} already done), model {config.model}")

    searcher = Searcher(Embedder())
    snapshots = {}
    for instance in chosen:
        if instance.repo not in snapshots:
            snapshots[instance.repo] = load_snapshot(instance.repo)
        all_chunks = snapshots[instance.repo][instance.instance_id]
        chunks, scores = searcher.search(all_chunks, instance.problem_statement)
        search_files = [hit.file_path for hit in rank_files(chunks, scores, 10)]
        search_first_chunk = rank_chunks(chunks, scores, 1)[0].chunk

        tools = AgentTools(GitFiles(repo_dir(instance.repo), instance.base_commit), all_chunks, searcher)
        print(f"\n{instance.instance_id} (gold {instance.gold_files})", flush=True)
        try:
            result = run_agent(client, instance.problem_statement, tools)
        except LLMError as error:
            print(f"  FAILED: {error}")
            continue

        gold = set(instance.gold_files)
        gold_functions = gold_chunks(instance.patch, all_chunks)
        plan = result.plan
        llm_files = [f.path for f in plan.files]
        named = [(f.path, name) for f in plan.files for name in f.functions]
        hits = [any(_is(c, path, name) for c in gold_functions) for path, name in named]
        record = {
            "instance_id": instance.instance_id,
            "gold_files": instance.gold_files,
            "search_top_10": search_files,
            "search_first_right": bool(search_files) and search_files[0] in gold,
            "gold_seen": bool(gold & result.seen_files),  # did the agent ever look at a gold file?
            "llm_files": llm_files,
            "llm_first_right": bool(llm_files) and llm_files[0] in gold,
            "llm_any_right": bool(gold & set(llm_files)),
            "gold_functions": [f"{c.file_path}::{c.name}" for c in gold_functions],
            "search_first_function_right": search_first_chunk in gold_functions,
            "llm_first_function_right": bool(hits) and hits[0],
            "llm_any_function_right": any(hits),
            "hallucinations": plan.hallucinations,
            "new_functions": plan.new_functions,
            "tool_calls": result.steps,
            "llm_calls": result.llm_calls,
            "summary": plan.summary,
            "functions": {f.path: f.functions for f in plan.files},
            "steps": plan.steps,
            "seconds": round(result.seconds, 1),
        }
        with results_file.open("a") as out:
            out.write(json.dumps(record) + "\n")
        print(f"  -> LLM {llm_files} {named[:2]} | first file right: {record['llm_first_right']}, "
              f"first function right: {record['llm_first_function_right']} | {result.llm_calls} calls, "
              f"{result.seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
