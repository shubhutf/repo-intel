import argparse
import logging
import time
from collections import Counter

from repo_intel.chunker import chunk_repo


def main() -> None:
    parser = argparse.ArgumentParser(prog="repo-intel")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("chunk", help="print chunk statistics for a repo").add_argument("path")
    commands.add_parser("embed", help="embed every chunk of a repo (cached)").add_argument("path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    chunks = chunk_repo(args.path)

    if args.command == "chunk":
        print_chunk_stats(chunks)
    elif args.command == "embed":
        embed(chunks)


def print_chunk_stats(chunks):
    files = {chunk.file_path for chunk in chunks}
    print(f"{len(chunks)} chunks from {len(files)} files")
    for kind, count in Counter(chunk.kind for chunk in chunks).most_common():
        print(f"  {kind:<9} {count}")

    print("\nLongest chunks (lines):")
    # Count lines of the chunk's code, not end_line - start_line: a module chunk's
    # range can span functions in between that aren't part of its code.
    longest = sorted(chunks, key=lambda c: len(c.code.splitlines()), reverse=True)[:5]
    for chunk in longest:
        print(f"  {len(chunk.code.splitlines()):>5}  {chunk.kind:<9} {chunk.file_path}::{chunk.name}")


def embed(chunks):
    from repo_intel.embedder import Embedder  # imported here so `chunk` doesn't pay for loading torch

    embedder = Embedder()
    print(f"{len(chunks)} chunks, {embedder.count_cached(chunks)} already cached, model {embedder.model_name}")

    start = time.perf_counter()
    vectors = embedder.embed_chunks(chunks)
    print(f"done in {time.perf_counter() - start:.1f}s -> matrix {vectors.shape}")
