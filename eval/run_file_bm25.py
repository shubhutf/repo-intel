"""The standard baseline: BM25 over whole files, the way the SWE-bench paper retrieves code.

Usage:  uv run python eval/run_file_bm25.py data/swebench/swe_lite_test.parquet dev

Our search ranks functions and classes (AST chunks) and mixes keyword and meaning (hybrid).
The SWE-bench paper's retriever is simpler: every file is one document, ranked by BM25 on the
issue text. Reproducing it on our split says how much of our number comes from our own ideas
and how much any keyword search would get.

Close to the paper's setup, not identical (no Java/Lucene here):
  - documents: every .py file at the instance's base commit, read straight from git;
  - plain words (lowercased letters, digits, underscores; no splitting of identifiers,
    our code-aware tokenizer is one of *our* ideas), common English words dropped, no stemming;
  - Pyserini's default BM25 settings, k1 = 0.9, b = 0.4.
Two variants: all .py files (what a plain retriever sees), and without test files (the same
files our search sees, so only the ranking method differs).

Results: eval/results/bm25file-all_<split>.jsonl and bm25file-notests_<split>.jsonl,
read by eval/report.py like every other run.
"""

import argparse
import json
import os
import re
import subprocess
import time

import numpy as np
from fetch_repos import repo_dir
from run_eval import KS, RESULTS_DIR, instances_by_repo, worst_rank

from repo_intel.bm25 import BM25, STOPWORDS
from repo_intel.chunker import is_test_file

PLAIN_WORD = re.compile(r"[A-Za-z0-9_]+")
K1, B = 0.9, 0.4  # Pyserini's defaults
GIT_ENV = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}  # never download: every .py file was fetched at checkout


def plain_tokens(text: str) -> list[str]:
    return [w for w in (m.lower() for m in PLAIN_WORD.findall(text)) if w not in STOPWORDS and not w.isdigit()]


def python_files_at(path, commit: str) -> dict[str, str]:
    """Every .py file of the repo at one commit: path -> text, read from git without a checkout."""
    listing = subprocess.run(["git", "-C", str(path), "ls-tree", "-r", "--name-only", commit],
                             capture_output=True, text=True, check=True, env=GIT_ENV).stdout.splitlines()
    names = [name for name in listing if name.endswith(".py")]
    request = "".join(f"{commit}:{name}\n" for name in names).encode()
    out = subprocess.run(["git", "-C", str(path), "cat-file", "--batch"], input=request,
                         capture_output=True, check=True, env=GIT_ENV).stdout
    files, position = {}, 0
    for name in names:  # each answer: "<hash> blob <size>\n<bytes>\n", or "<what> missing\n"
        end = out.index(b"\n", position)
        header = out[position:end].split()
        position = end + 1
        if header[-1] == b"missing":
            continue
        size = int(header[2])
        files[name] = out[position:position + size].decode("utf-8", errors="replace")
        position += size + 1
    return files


def score(instance, names: list[str], scores: np.ndarray) -> dict:
    by_name = dict(zip(names, scores))
    gold_ranks = {f: worst_rank(by_name[f], scores) if f in by_name else None for f in instance.gold_files}
    ranked = [names[i] for i in np.argsort(-scores, kind="stable")[:10]]
    return {
        "instance_id": instance.instance_id,
        "repo": instance.repo,
        "gold_files": instance.gold_files,
        "gold_ranks": gold_ranks,
        "top_10": ranked,
        "recall": {k: sum(r is not None and r <= k for r in gold_ranks.values()) / len(gold_ranks) for k in KS},
        "function_recall": None,  # whole files: there is no function ranking
        "files": len(names),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet")
    parser.add_argument("split", choices=["dev", "test"])
    args = parser.parse_args()

    outputs = {variant: RESULTS_DIR / f"bm25file-{variant}_{args.split}.jsonl" for variant in ("all", "notests")}
    for output in outputs.values():
        output.unlink(missing_ok=True)  # minutes to run, so always from scratch
    start = time.perf_counter()
    for repo, instances in instances_by_repo(args.parquet, args.split):
        for instance in instances:
            files = python_files_at(repo_dir(repo), instance.base_commit)
            query = plain_tokens(instance.problem_statement)
            for variant, output in outputs.items():
                names = sorted(name for name in files if variant == "all" or not is_test_file(name))
                scores = BM25([plain_tokens(files[n]) for n in names], k1=K1, b=B).scores(query)
                record = score(instance, names, scores)
                with output.open("a") as out:
                    out.write(json.dumps(record) + "\n")
            print(f"{instance.instance_id}: {len(files)} .py files, gold rank (all files) {record_rank(outputs['all'])}",
                  flush=True)
    print(f"done in {time.perf_counter() - start:.0f}s")


def record_rank(output) -> str:
    """The last instance's gold ranks, for the progress line."""
    last = json.loads(output.read_text().splitlines()[-1])
    return ", ".join(str(r) for r in last["gold_ranks"].values())


if __name__ == "__main__":
    main()
