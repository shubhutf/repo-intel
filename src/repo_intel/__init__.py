import logging
import sys
from collections import Counter

from repo_intel.chunker import chunk_repo


def main() -> None:
    """Usage: repo-intel <path-to-repo>  (prints chunk statistics for a quick sanity check)"""
    if len(sys.argv) != 2:
        print("Usage: repo-intel <path-to-repo>")
        sys.exit(1)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    chunks = chunk_repo(sys.argv[1])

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
