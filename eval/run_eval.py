"""Score a retrieval method on every instance of a split: where do the gold files and functions rank?

Usage:
  uv run python eval/run_eval.py data/swebench/swe_lite_test.parquet dev --method hybrid
  uv run python eval/run_eval.py data/swebench/swe_lite_test.parquet dev --method hybrid --summary-only

Methods:
  dense   embeddings only (the Day 6 baseline)
  bm25    keyword search only
  hybrid  both, combined with Reciprocal Rank Fusion
  rerank  hybrid, then a cross-encoder (--reranker) re-sorts hybrid's top 100 chunks

Reads the chunks saved by snapshot_chunks.py (no checkouts) and the chunk vectors in
the embedding cache, so a full run takes minutes. The query is the issue text only.
Results: one JSON line per instance in eval/results/<method>_<split>.jsonl; a stopped
run resumes where it left off.
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from fetch_repos import SPLIT_FILE
from repo_intel.bm25 import BM25, tokenize
from repo_intel.chunker import is_example_file, named_in, split_into_windows
from repo_intel.embedder import Embedder, chunk_text
from repo_intel.evaluation import gold_chunks, load_swebench
from repo_intel.rerank import Reranker, rerank
from repo_intel.search import reciprocal_rank_fusion
from snapshot_chunks import load_snapshot

KS = (1, 3, 5, 10)
METHODS = ("dense", "bm25", "hybrid", "rerank")
RERANKERS = {  # short name (used in result file names) -> Hugging Face model
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "bge": "BAAI/bge-reranker-base",
}
RESULTS_DIR = Path(__file__).parent / "results"


def instances_by_repo(parquet: str, split: str):
    """Instances of the split grouped by repo, smallest repo first."""
    wanted = set(json.loads(SPLIT_FILE.read_text())[split])
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted:
            by_repo[instance.repo].append(instance)
    return sorted(by_repo.items(), key=lambda kv: len(kv[1]))


def worst_rank(score: float, all_scores: np.ndarray) -> int:
    """Rank counting every tie against us: 1 + how many others score at least as high.
    If the gold file ties with 5,000 files at score 0, it ranks 5,001st, not 1st."""
    return int((all_scores >= score).sum())


def score_instance(instance, chunks, scores: np.ndarray) -> dict:
    """Where the gold files and gold chunks rank, given one score per chunk."""
    best_by_file: dict[str, float] = {}
    for chunk, score in zip(chunks, scores):
        best_by_file[chunk.file_path] = max(score, best_by_file.get(chunk.file_path, -np.inf))
    file_scores = np.array(list(best_by_file.values()))

    gold_ranks = {
        f: worst_rank(best_by_file[f], file_scores) if f in best_by_file else None for f in instance.gold_files
    }
    gold = gold_chunks(instance.patch, chunks)
    position = {id(chunk): i for i, chunk in enumerate(chunks)}
    gold_chunk_ranks = {f"{c.file_path}::{c.name}": worst_rank(scores[position[id(c)]], scores) for c in gold}

    def recall(rank_values, k):
        return sum(r is not None and r <= k for r in rank_values) / len(rank_values)

    return {
        "instance_id": instance.instance_id,
        "repo": instance.repo,
        "gold_files": instance.gold_files,
        "gold_ranks": gold_ranks,
        "top_10": sorted(best_by_file, key=best_by_file.get, reverse=True)[:10],
        "recall": {k: recall(list(gold_ranks.values()), k) for k in KS},
        "gold_chunk_ranks": gold_chunk_ranks,
        # None when the fix only adds new code: no existing chunk can be the answer.
        "function_recall": {k: recall(list(gold_chunk_ranks.values()), k) for k in KS} if gold else None,
        "chunks": len(chunks),
        "files": len(best_by_file),
    }


def evaluate(groups, method: str, results_file: Path, reranker: Reranker | None = None, bm25_windows: bool = False,
             skip_examples: bool = False):
    done = set()
    if results_file.exists():
        done = {json.loads(line)["instance_id"] for line in results_file.read_text().splitlines()}
    embedder = Embedder() if method in ("dense", "hybrid", "rerank") else None

    for repo, instances in groups:
        snapshot = load_snapshot(repo)
        # chunk id -> one word list per BM25 document (the chunk itself, or each of its windows).
        # Versions share chunks, so each chunk is tokenized once.
        tokens: dict[int, list[list[str]]] = {}
        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            if instance.instance_id in done:
                continue
            t = time.perf_counter()
            chunks = snapshot[instance.instance_id]
            if skip_examples:  # example/tutorial/doc scripts are decoys, unless the issue names the file
                chunks = [c for c in chunks
                          if not is_example_file(c.file_path) or named_in(instance.problem_statement, c.file_path)]

            if embedder is not None:
                missing = len(chunks) - embedder.count_cached(chunks)
                if missing:
                    print(f"    note: {missing} chunks not in the embedding cache, embedding them now", flush=True)
                dense = embedder.embed_chunks(chunks) @ embedder.embed_query(instance.problem_statement)
            if method in ("bm25", "hybrid", "rerank"):
                for chunk in chunks:
                    if id(chunk) not in tokens:
                        pieces = split_into_windows(chunk) if bm25_windows else [chunk]
                        tokens[id(chunk)] = [tokenize(chunk_text(piece)) for piece in pieces]
                documents, owner = [], []  # owner[i] = which chunk BM25 document i came from
                for i, chunk in enumerate(chunks):
                    documents.extend(tokens[id(chunk)])
                    owner.extend([i] * len(tokens[id(chunk)]))
                document_scores = BM25(documents).scores(tokenize(instance.problem_statement))
                bm25 = np.full(len(chunks), -np.inf)
                np.maximum.at(bm25, np.array(owner), document_scores)  # a chunk scores as its best window

            scores = {"dense": lambda: dense, "bm25": lambda: bm25,
                      "hybrid": lambda: reciprocal_rank_fusion(dense, bm25),
                      "rerank": lambda: rerank(reciprocal_rank_fusion(dense, bm25), chunks,
                                               instance.problem_statement, reranker)}[method]()
            record = score_instance(instance, chunks, scores)
            with results_file.open("a") as out:
                out.write(json.dumps(record) + "\n")
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: file rank "
                  f"{list(record['gold_ranks'].values())}, function rank {list(record['gold_chunk_ranks'].values())} "
                  f"({time.perf_counter() - t:.1f}s)", flush=True)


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
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--reranker", choices=RERANKERS, help="which cross-encoder, for --method rerank")
    parser.add_argument("--bm25-windows", action="store_true", help="BM25 scores long chunks by their best window")
    parser.add_argument("--skip-examples", action="store_true", help="drop examples/tutorials/docs unless the issue names them")
    parser.add_argument("--summary-only", action="store_true", help="just print the tables from saved results")
    parser.add_argument("--repos", nargs="*", help="only these repos, e.g. psf/requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="    %(message)s")
    logging.getLogger("repo_intel").setLevel(logging.INFO)

    RESULTS_DIR.mkdir(exist_ok=True)
    if (args.method == "rerank") != (args.reranker is not None):
        parser.error("--reranker goes with --method rerank, and only with it")
    name = (f"rerank-{args.reranker}" if args.reranker else args.method) + ("+bm25win" if args.bm25_windows else "") + ("+noex" if args.skip_examples else "")
    results_file = RESULTS_DIR / f"{name}_{args.split}.jsonl"
    reranker = Reranker(RERANKERS[args.reranker]) if args.reranker else None
    if not args.summary_only:
        groups = instances_by_repo(args.parquet, args.split)
        if args.repos:
            groups = [(repo, instances) for repo, instances in groups if repo in args.repos]
        evaluate(groups, args.method, results_file, reranker, args.bm25_windows, args.skip_examples)
    summarize(results_file)


if __name__ == "__main__":
    main()
