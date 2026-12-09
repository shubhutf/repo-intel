"""Check out every instance once and save its source chunks, so experiments don't redo it.

Usage:  uv run python eval/snapshot_chunks.py data/swebench/swe_lite_test.parquet dev

Checking out 117 commits and chunking them takes ~45 minutes; reading the saved
chunks back takes seconds. Every retrieval experiment (dense, BM25, hybrid,
reranking...) then starts from exactly the same chunks.

One file per repo and split in data/cache/snapshots/. Consecutive commits share most of their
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

from repo_intel.chunker import Chunk
from repo_intel.engine import index_repo
from repo_intel.evaluation import load_swebench

SNAPSHOT_DIR = Path("data/cache/snapshots")


def snapshot_path(repo: str, split: str) -> Path:
    """One file per repo and split (dev files keep their original name, from before the test split)."""
    suffix = "" if split == "dev" else f"__{split}"
    return SNAPSHOT_DIR / (repo.replace("/", "__") + suffix + ".pkl.gz")


def load_snapshot(repo: str) -> dict[str, list[Chunk]]:
    """instance_id -> its source chunks, for every saved instance of this repo (any split)."""
    instances = {}
    for split in ("dev", "test"):
        if not snapshot_path(repo, split).exists():
            continue
        with gzip.open(snapshot_path(repo, split), "rb") as file:
            data = pickle.load(file)
        store = data["chunks"]
        instances.update({i: [store[n] for n in indices] for i, indices in data["instances"].items()})
    return instances


def main():
    parquet, split = sys.argv[1:3]
    wanted = set(json.loads(SPLIT_FILE.read_text())[split])
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted:
            by_repo[instance.repo].append(instance)

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for repo, instances in sorted(by_repo.items(), key=lambda kv: len(kv[1])):
        if snapshot_path(repo, split).exists():
            print(f"[{repo}] already saved, skipping", flush=True)
            continue
        start = time.perf_counter()
        store: list[Chunk] = []
        index_of: dict[tuple, int] = {}  # chunk identity -> position in store
        saved: dict[str, list[int]] = {}
        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            checkout(repo_dir(repo), instance.base_commit)
            indices = []
            for chunk in index_repo(repo_dir(repo)):  # the same chunks the CLI searches
                identity = (chunk.file_path, chunk.name, chunk.kind, chunk.start_line, chunk.end_line, chunk.code)
                if identity not in index_of:
                    index_of[identity] = len(store)
                    store.append(chunk)
                indices.append(index_of[identity])
            saved[instance.instance_id] = indices
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: {len(indices)} chunks", flush=True)

        # Write to a temp file, then rename: a crash mid-write leaves no half-written snapshot.
        temp = snapshot_path(repo, split).with_suffix(".tmp")
        with gzip.open(temp, "wb") as file:
            pickle.dump({"chunks": store, "instances": saved}, file)
        temp.replace(snapshot_path(repo, split))
        print(f"[{repo}] saved {len(store)} distinct chunks in {time.perf_counter() - start:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
