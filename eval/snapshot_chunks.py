"""Check out every instance once and save its source chunks, so experiments don't redo it.

Usage:  uv run python eval/snapshot_chunks.py data/swebench/swe_lite_test.parquet dev

Checking out 117 commits and chunking them takes ~45 minutes; reading the saved
chunks back takes seconds. Every retrieval experiment (dense, BM25, hybrid,
reranking...) then starts from exactly the same chunks.

One file per repo in data/cache/snapshots/. Consecutive commits share most of their
code, so each distinct chunk is stored once and every instance keeps a list of
indices into that store. A chunk counts as "the same" only if its path, name, kind,
line numbers and code all match: line numbers matter for function-level scoring.
"""

import gzip
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

from fetch_repos import SPLIT_FILE, checkout, repo_dir
from repo_intel.chunker import Chunk, chunk_repo, is_test_file
from repo_intel.evaluation import load_swebench

SNAPSHOT_DIR = Path("data/cache/snapshots")


def snapshot_path(repo: str) -> Path:
    return SNAPSHOT_DIR / (repo.replace("/", "__") + ".pkl.gz")


def load_snapshot(repo: str) -> dict[str, list[Chunk]]:
    """instance_id -> its source chunks, for every saved instance of this repo."""
    with gzip.open(snapshot_path(repo), "rb") as file:
        data = pickle.load(file)
    store = data["chunks"]
    return {instance_id: [store[i] for i in indices] for instance_id, indices in data["instances"].items()}


def main():
    parquet, split = sys.argv[1:3]
    wanted = set(json.loads(SPLIT_FILE.read_text())[split])
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted:
            by_repo[instance.repo].append(instance)

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for repo, instances in sorted(by_repo.items(), key=lambda kv: len(kv[1])):
        if snapshot_path(repo).exists():
            print(f"[{repo}] already saved, skipping", flush=True)
            continue
        start = time.perf_counter()
        store: list[Chunk] = []
        index_of: dict[tuple, int] = {}  # chunk identity -> position in store
        saved: dict[str, list[int]] = {}
        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            checkout(repo_dir(repo), instance.base_commit)
            indices = []
            for chunk in chunk_repo(repo_dir(repo)):
                if is_test_file(chunk.file_path):
                    continue
                identity = (chunk.file_path, chunk.name, chunk.kind, chunk.start_line, chunk.end_line, chunk.code)
                if identity not in index_of:
                    index_of[identity] = len(store)
                    store.append(chunk)
                indices.append(index_of[identity])
            saved[instance.instance_id] = indices
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: {len(indices)} chunks", flush=True)

        # Write to a temp file, then rename: a crash mid-write leaves no half-written snapshot.
        temp = snapshot_path(repo).with_suffix(".tmp")
        with gzip.open(temp, "wb") as file:
            pickle.dump({"chunks": store, "instances": saved}, file)
        temp.replace(snapshot_path(repo))
        print(f"[{repo}] saved {len(store)} distinct chunks in {time.perf_counter() - start:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
