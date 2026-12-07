import argparse
import logging
import time
from collections import Counter

from repo_intel.engine import index_repo


def main() -> None:
    parser = argparse.ArgumentParser(prog="repo-intel")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("chunk", help="print chunk statistics for a repo").add_argument("path")
    commands.add_parser("embed", help="embed every chunk of a repo (cached)").add_argument("path")
    search_parser = commands.add_parser("search", help="find the code most relevant to a query")
    search_parser.add_argument("path")
    search_parser.add_argument("query")
    search_parser.add_argument("-k", type=int, default=10, help="number of results (default 10)")
    plan_parser = commands.add_parser("plan", help="write an implementation plan for an issue (needs .env)")
    plan_parser.add_argument("path")
    plan_parser.add_argument("issue", help="a GitHub issue link, a text file, or the issue text itself")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("repo_intel").setLevel(logging.INFO)  # our own progress lines (index, embedding)
    if args.command == "plan":  # check the cheap things (issue, LLM settings) before the slow indexing
        from repo_intel.issues import read_issue
        from repo_intel.llm import LLMClient, load_config

        issue = read_issue(args.issue)
        client = LLMClient(load_config())
    chunks = index_repo(args.path)  # test files skipped, the same chunks the eval scores

    if args.command == "chunk":
        print_chunk_stats(chunks)
    elif args.command == "embed":
        embed(chunks)
    elif args.command == "search":
        search(chunks, args.query, args.k)
    elif args.command == "plan":
        plan(chunks, issue, client)


def plan(chunks, issue, client):
    from repo_intel.embedder import Embedder
    from repo_intel.engine import Searcher
    from repo_intel.plan import format_plan, generate_plan

    print(f"Issue: {issue.splitlines()[0] if issue else '(empty)'}\n")
    searched, scores = Searcher(Embedder()).search(chunks, issue)  # the same pipeline the eval scores
    start = time.perf_counter()
    result = generate_plan(client, issue, searched, scores)
    print(format_plan(result, chunks))
    print(f"\n({len(result.context)} snippets from search shown to {client.config.model}, "
          f"plan in {time.perf_counter() - start:.1f}s)")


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


def search(chunks, query, k):
    from repo_intel.embedder import Embedder
    from repo_intel.engine import Searcher
    from repo_intel.search import rank_chunks, rank_files

    searcher = Searcher(Embedder())  # the production pipeline: hybrid, BM25 windows, examples skipped
    # Embed (cached after the first run) and load the model before the timer, so we time only the search.
    searcher.embedder.embed_chunks(chunks)
    searcher.embedder.model

    start = time.perf_counter()
    searched, scores = searcher.search(chunks, query)
    file_hits = rank_files(searched, scores, k)
    chunk_hits = rank_chunks(searched, scores, k)
    search_ms = 1000 * (time.perf_counter() - start)

    # Scores are fused rank scores (Reciprocal Rank Fusion), only meaningful for ordering.
    print(f"Top {k} files ({len(searched)} chunks searched in {search_ms:.0f} ms):")
    for rank, hit in enumerate(file_hits, 1):
        print(f"  {rank:>2}. {hit.score:.4f}  {hit.file_path}  (best: {hit.best_chunk.name})")

    print(f"\nTop {k} chunks:")
    for rank, hit in enumerate(chunk_hits, 1):
        c = hit.chunk
        print(f"  {rank:>2}. {hit.score:.4f}  {c.file_path}:{c.start_line}-{c.end_line}  {c.kind} {c.name}")
