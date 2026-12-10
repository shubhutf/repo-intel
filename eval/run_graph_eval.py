"""Does following imports and calls from the top files find the fix that search ranks too low?

Usage:  uv run python eval/run_graph_eval.py data/swebench/swe_lite_test.parquet dev

Runs the production search once per instance, then re-orders its file ranking with the code
graph (repo_intel.graph) in a few ways and scores each one. Variant "graph-S-N":
  seeds  = the top S files of the search
  window = search ranks S+1 .. N
  inside the window, files linked to a seed (import either way, or an unambiguous call) move
  ahead of files that aren't; each group keeps its search order. Ranks 1..S and N+1.. don't move.
So the graph never adds a file the search didn't already rank in the top N, and never touches
the top S. N = 10 can only re-order the top 10 (R@10 can't change).

Results: eval/results/graph-S-N_<split>.jsonl (file level only), compare with
`eval/report.py <split>` against the production run (hybrid+bm25win+noex).
"""

import argparse
import json
import time

import numpy as np
from run_eval import KS, RESULTS_DIR, instances_by_repo
from snapshot_chunks import load_snapshot

from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher
from repo_intel.graph import LinkCache, linked_files

VARIANTS = [(1, 10), (3, 10), (1, 20), (3, 20), (3, 30)]


def file_ranking(chunks, scores: np.ndarray) -> list[str]:
    best: dict[str, float] = {}
    for chunk, score in zip(chunks, scores):
        best[chunk.file_path] = max(score, best.get(chunk.file_path, -np.inf))
    return sorted(best, key=best.get, reverse=True)


def graph_rerank(ranking: list[str], linked: set[str], seeds: int, window: int) -> list[str]:
    middle = ranking[seeds:window]
    promoted = [f for f in middle if f in linked] + [f for f in middle if f not in linked]
    return ranking[:seeds] + promoted + ranking[window:]


def record(instance, ranking: list[str]) -> dict:
    position = {f: i + 1 for i, f in enumerate(ranking)}
    gold_ranks = {f: position.get(f) for f in instance.gold_files}
    values = list(gold_ranks.values())
    return {
        "instance_id": instance.instance_id,
        "repo": instance.repo,
        "gold_files": instance.gold_files,
        "gold_ranks": gold_ranks,
        "top_10": ranking[:10],
        "recall": {k: sum(r is not None and r <= k for r in values) / len(values) for k in KS},
        "function_recall": None,  # the graph re-orders files only
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("split", choices=["dev", "test"])
    args = parser.parse_args()

    names = ["graph-base"] + [f"graph-{s}-{n}" for s, n in VARIANTS]
    outputs = {name: RESULTS_DIR / f"{name}_{args.split}.jsonl" for name in names}
    for path in outputs.values():
        path.unlink(missing_ok=True)  # cheap to recompute; no resume

    embedder = Embedder()
    for repo, instances in instances_by_repo(args.parquet, args.split):
        snapshot = load_snapshot(repo)
        searcher, cache = Searcher(embedder), LinkCache()  # production settings
        for instance in sorted(instances, key=lambda i: i.instance_id):
            t = time.perf_counter()
            chunks, scores = searcher.search(snapshot[instance.instance_id], instance.problem_statement)
            ranking = file_ranking(chunks, scores)
            rankings = {"graph-base": ranking}
            for seeds in sorted({s for s, _ in VARIANTS}):
                linked = linked_files(chunks, ranking[:seeds], cache)
                for s, n in VARIANTS:
                    if s == seeds:
                        rankings[f"graph-{s}-{n}"] = graph_rerank(ranking, linked, s, n)
            for name, r in rankings.items():
                with outputs[name].open("a") as out:
                    out.write(json.dumps(record(instance, r)) + "\n")
            gold = instance.gold_files[0]
            ranks = {name: (r.index(gold) + 1 if gold in r else None) for name, r in rankings.items()}
            print(f"[{repo}] {instance.instance_id}: {ranks} ({time.perf_counter() - t:.1f}s)", flush=True)

    for name, path in outputs.items():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        print(f"{name:<14}" + " ".join(f"R@{k} {np.mean([r['recall'][str(k)] for r in rows]):6.1%}" for k in KS))


if __name__ == "__main__":
    main()
