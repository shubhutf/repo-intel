"""Save the production search's full file ranking for every instance of a split, once.

Usage:  uv run python eval/save_rankings.py eval/multidev_issues.parquet multidev

Ideas that re-order or extend the file ranking (co-change) can then be tried in seconds, all on
exactly the same search results. Output: data/cache/rankings_<split>.jsonl, one line per instance
with two rankings, best first: "code" and "docs" (the separate docs/config list).
"""

import json
import sys
from pathlib import Path

from run_eval import done_ids, instances_by_repo
from snapshot_chunks import load_snapshot

from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher
from repo_intel.search import rank_files


def rankings_file(split: str) -> Path:
    return Path("data/cache") / f"rankings_{split}.jsonl"


def main():
    parquet, split = sys.argv[1:]
    out_file = rankings_file(split)
    done = done_ids(out_file)
    embedder = Embedder()
    for repo, instances in instances_by_repo(parquet, split):
        snapshot = load_snapshot(repo)
        searcher = Searcher(embedder)  # production settings
        for instance in instances:
            if instance.instance_id in done:
                continue
            chunks, issue = snapshot[instance.instance_id], instance.problem_statement
            lists = {"code": searcher.search(chunks, issue), "docs": searcher.search_docs(chunks, issue)}
            record = {"instance_id": instance.instance_id, "repo": repo, "base_commit": instance.base_commit,
                      "gold_files": instance.gold_files,
                      **{name: [hit.file_path for hit in rank_files(*found, len(chunks))] for name, found in lists.items()}}
            with out_file.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record) + "\n")
        print(f"[{repo}] saved", flush=True)


if __name__ == "__main__":
    main()
