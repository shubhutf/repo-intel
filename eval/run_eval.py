"""Score a retrieval method on every instance of a split: where do the gold files and functions rank?

Usage:
  uv run python eval/run_eval.py data/swebench/swe_lite_test.parquet dev --method hybrid
  uv run python eval/run_eval.py data/swebench/swe_lite_test.parquet dev --method hybrid --summary-only

Methods:
  dense   embeddings only (the Day 6 baseline)
  bm25    keyword search only
  hybrid  both, combined with Reciprocal Rank Fusion
  rerank  hybrid, then a cross-encoder (--reranker) re-sorts hybrid's top 100 chunks

Every method runs through repo_intel.engine.Searcher, the same code as `repo-intel search`.
By default that includes BM25 windows and skipping example scripts; --no-bm25-windows and
--keep-examples switch them off (result files are named after what is on, e.g.
hybrid+bm25win+noex_dev.jsonl is the production pipeline).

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
from fetch_repos import SPLITS, split_ids
from snapshot_chunks import load_snapshot

from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher
from repo_intel.evaluation import gold_chunks, load_swebench
from repo_intel.rerank import Reranker, rerank
from repo_intel.search import DOC_FILES_SHOWN

KS = (1, 3, 5, 10)
METHODS = ("dense", "bm25", "hybrid", "rerank")
RERANKERS = {  # short name (used in result file names) -> Hugging Face model
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "bge": "BAAI/bge-reranker-base",
}
RESULTS_DIR = Path(__file__).parent / "results"


def instances_by_repo(parquet: str, split: str):
    """Instances of the split grouped by repo, smallest repo first."""
    wanted = split_ids(split)
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted:
            by_repo[instance.repo].append(instance)
    return sorted(by_repo.items(), key=lambda kv: len(kv[1]))


def done_ids(results_file: Path) -> set[str]:
    """Instances already in a results file, so a stopped run resumes. A run killed mid-write can
    leave a cut-off last line (or zero bytes, seen on Windows/OneDrive). Such lines are dropped and
    the file is rewritten without them, so the next result starts on a clean line; that instance
    simply runs again."""
    if not results_file.exists():
        return set()
    lines = results_file.read_text(encoding="utf-8").splitlines()
    good = []
    for line in lines:
        try:
            json.loads(line)["instance_id"]
            good.append(line)
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    if len(good) < len(lines):
        print(f"warning: dropped {len(lines) - len(good)} broken line(s) from {results_file.name} "
              "(a run was stopped mid-write?)")
        results_file.write_text("".join(line + "\n" for line in good), encoding="utf-8")
    return {json.loads(line)["instance_id"] for line in good}

def worst_rank(score: float, all_scores: np.ndarray) -> int:
    """Rank counting every tie against us: 1 + how many others score at least as high.
    If the gold file ties with 5,000 files at score 0, it ranks 5,001st, not 1st."""
    return int((all_scores >= score).sum())


def best_score_by_file(chunks, scores: np.ndarray) -> dict[str, float]:
    best: dict[str, float] = {}
    for chunk, score in zip(chunks, scores):
        best[chunk.file_path] = max(score, best.get(chunk.file_path, -np.inf))
    return best


def score_instance(instance, chunks, scores: np.ndarray, docs=None) -> dict:
    """Where the gold files and gold chunks rank, given one score per chunk.

    `docs`: (doc chunks, scores) from Searcher.search_docs, the separate docs/config list. A gold
    docs file then counts as found at every k if it is in the DOC_FILES_SHOWN files of that list,
    which is what a user sees (top k code files + a short docs list). Code gold files are ranked
    in the code list only, exactly as before."""
    best_by_file = best_score_by_file(chunks, scores)
    file_scores = np.array(list(best_by_file.values()))

    gold_ranks = {
        f: worst_rank(best_by_file[f], file_scores) if f in best_by_file else None for f in instance.gold_files
    }
    doc_ranks = {}
    if docs is not None:
        doc_best = best_score_by_file(*docs)
        doc_scores = np.array(list(doc_best.values()))
        doc_ranks = {f: worst_rank(doc_best[f], doc_scores) for f in instance.gold_files if f in doc_best}
    gold = gold_chunks(instance.patch, chunks)
    position = {id(chunk): i for i, chunk in enumerate(chunks)}
    gold_chunk_ranks = {f"{c.file_path}::{c.name}": worst_rank(scores[position[id(c)]], scores) for c in gold}

    def recall(rank_values, k):
        return sum(r is not None and r <= k for r in rank_values) / len(rank_values)

    def file_recall(k):  # a gold file is found in the code list's top k, or in the short docs list
        found = [(gold_ranks[f] is not None and gold_ranks[f] <= k)
                 or doc_ranks.get(f, DOC_FILES_SHOWN + 1) <= DOC_FILES_SHOWN for f in instance.gold_files]
        return sum(found) / len(found)

    return {
        "instance_id": instance.instance_id,
        "repo": instance.repo,
        "gold_files": instance.gold_files,
        "gold_ranks": gold_ranks,
        "top_10": sorted(best_by_file, key=best_by_file.get, reverse=True)[:10],
        "recall": {k: file_recall(k) for k in KS},
        "doc_ranks": doc_ranks,  # rank of each gold docs/config file in the docs list (when searched)
        "gold_chunk_ranks": gold_chunk_ranks,
        # None when the fix only adds new code: no existing chunk can be the answer.
        "function_recall": {k: recall(list(gold_chunk_ranks.values()), k) for k in KS} if gold else None,
        "chunks": len(chunks),
        "files": len(best_by_file),
    }


def evaluate(groups, method: str, results_file: Path, reranker: Reranker | None = None, bm25_windows: bool = True,
             skip_examples: bool = True, model: str | None = None, docs_list: bool = False):
    done = done_ids(results_file)
    uses_dense = method in ("dense", "hybrid", "rerank")
    embedder = (Embedder(model_name=model) if model else Embedder()) if uses_dense else None

    for repo, instances in groups:
        snapshot = load_snapshot(repo)
        # The same search the CLI runs (rerank = hybrid, then re-sorted). One Searcher per repo:
        # versions share chunks, so its token cache lets each chunk be tokenized once.
        searcher = Searcher(embedder, "hybrid" if method == "rerank" else method, bm25_windows, skip_examples)
        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            if instance.instance_id in done:
                continue
            t = time.perf_counter()
            chunks = snapshot[instance.instance_id]
            if embedder is not None:
                missing = len(chunks) - embedder.count_cached(chunks)
                if missing:
                    print(f"    note: {missing} chunks not in the embedding cache, embedding them now", flush=True)
            docs = searcher.search_docs(chunks, instance.problem_statement) if docs_list else None
            chunks, scores = searcher.search(chunks, instance.problem_statement)
            if method == "rerank":
                scores = rerank(scores, chunks, instance.problem_statement, reranker)
            record = score_instance(instance, chunks, scores, docs)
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
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--reranker", choices=RERANKERS, help="which cross-encoder, for --method rerank")
    # The production pipeline has both of these on; switch one off to measure what it is worth.
    parser.add_argument("--no-bm25-windows", dest="bm25_windows", action="store_false",
                        help="BM25 reads each chunk whole instead of by its best window")
    parser.add_argument("--keep-examples", dest="skip_examples", action="store_false",
                        help="search examples/tutorials/docs too, even when the issue doesn't name them")
    parser.add_argument("--summary-only", action="store_true", help="just print the tables from saved results")
    parser.add_argument("--repos", nargs="*", help="only these repos, e.g. psf/requests")
    parser.add_argument("--docs-list", action="store_true",
                        help="also search docs/configs as a separate list; a gold docs file counts if it is "
                        f"in its top {DOC_FILES_SHOWN} (needs snapshots made with INDEX_VERSION 3)")
    parser.add_argument("--tag", help="added to the result file name, for runs whose snapshots changed "
                        "(e.g. 'text': docs and configs indexed, INDEX_VERSION 3)")
    parser.add_argument("--model", help="another embedding model (e.g. a fine-tuned one: data/models/<name>)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="    %(message)s")
    logging.getLogger("repo_intel").setLevel(logging.INFO)

    RESULTS_DIR.mkdir(exist_ok=True)
    if (args.method == "rerank") != (args.reranker is not None):
        parser.error("--reranker goes with --method rerank, and only with it")
    uses_bm25 = args.method != "dense"
    name = ((f"rerank-{args.reranker}" if args.reranker else args.method)
            + ("+bm25win" if args.bm25_windows and uses_bm25 else "") + ("+noex" if args.skip_examples else ""))
    if args.model:  # e.g. dense@bge-small-repo-intel_dev.jsonl
        name += "@" + Path(args.model).name
    if args.docs_list:
        name += "+docslist"
    if args.tag:
        name += "+" + args.tag
    results_file = RESULTS_DIR / f"{name}_{args.split}.jsonl"
    reranker = Reranker(RERANKERS[args.reranker]) if args.reranker else None
    if not args.summary_only:
        groups = instances_by_repo(args.parquet, args.split)
        if args.repos:
            groups = [(repo, instances) for repo, instances in groups if repo in args.repos]
        evaluate(groups, args.method, results_file, reranker, args.bm25_windows, args.skip_examples, args.model,
                 args.docs_list)
    summarize(results_file)


if __name__ == "__main__":
    main()
