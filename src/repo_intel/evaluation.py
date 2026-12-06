"""Evaluation data and metrics: issues with known answers, a fixed dev/test split, recall@k.

Ground truth: for each GitHub issue, the files changed by the merged PR that fixed it.
The repo must be indexed at the PR's *base commit* (the code before the fix); indexing
today's code would leak the answer into the search index.
"""

import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from repo_intel.chunker import Chunk

# "diff --git a/path b/path" starts each file's section of a unified diff.
DIFF_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$")
# "@@ -12,7 +12,9 @@" starts a hunk: the old file's lines from 12 on (7 of them) are shown.
HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


@dataclass
class EvalInstance:
    instance_id: str  # e.g. "django__django-11099"
    repo: str  # e.g. "django/django"
    base_commit: str  # the commit the fix was made on: index the repo at exactly this commit
    problem_statement: str  # the issue text: the only input search is allowed to see
    gold_files: list[str]  # files the fix changed that already existed at base_commit
    new_files: list[str]  # files the fix created: impossible to retrieve, reported separately
    patch: str = ""  # the gold fix as a unified diff, for function-level scoring


def parse_changed_files(patch: str) -> tuple[list[str], list[str]]:
    """Split the files in a unified diff into (existing files changed, newly created files)."""
    changed, created = [], []
    lines = patch.splitlines()
    for i, line in enumerate(lines):
        match = DIFF_HEADER.match(line)
        if not match:
            continue
        old_path = match.group(1)
        # A new file's header is followed by "new file mode ..." before the next header.
        is_new = i + 1 < len(lines) and lines[i + 1].startswith("new file mode")
        (created if is_new else changed).append(old_path)
    return changed, created


def changed_positions(patch: str) -> dict[str, list[float]]:
    """Where in each OLD file (the code we index) the fix makes changes.

    A changed or removed line gives its line number, e.g. 42. Blank lines are ignored.
    Added lines sit *between* two old lines, so they get a half position: 41.5 means
    "inserted between old lines 41 and 42". That lets us tell an edit inside a function
    (both neighbours inside it) from brand-new code between functions.
    """
    positions = defaultdict(list)
    file, old_line = None, None
    for line in patch.splitlines():
        if match := DIFF_HEADER.match(line):
            file, old_line = match.group(1), None  # no hunk yet: skip the ---/+++ lines
        elif match := HUNK_HEADER.match(line):
            old_line = int(match.group(1))
        elif old_line is None:
            continue
        elif line.startswith("+"):
            positions[file].append(old_line - 0.5)
        elif line.startswith("-"):
            if line[1:].strip():
                positions[file].append(old_line)
            old_line += 1
        elif line.startswith(" ") or line == "":
            old_line += 1  # context line: unchanged, but it moves us one old line down
    return dict(positions)


def gold_chunks(patch: str, chunks: list[Chunk]) -> list[Chunk]:
    """The chunks the fix edits: for each changed position, the smallest function, method or
    class that contains it (both neighbours, for an insertion). A changed top-level line that
    is in no function or class belongs to the file's module chunk. An insertion outside every
    function/class is new code, which no existing chunk can be credited for.
    """
    by_file = defaultdict(list)
    for chunk in chunks:
        by_file[chunk.file_path].append(chunk)

    found = []
    for file, positions in changed_positions(patch).items():
        for position in positions:
            first, last = math.floor(position), math.ceil(position)  # equal for a whole line
            containers = [
                c for c in by_file.get(file, []) if c.kind != "module" and c.start_line <= first and last <= c.end_line
            ]
            if containers:
                owner = min(containers, key=lambda c: c.end_line - c.start_line)
            elif first == last:
                owner = next((c for c in by_file.get(file, []) if c.kind == "module"), None)
            else:
                owner = None
            if owner is not None and owner not in found:
                found.append(owner)
    return found


def load_swebench(parquet_path: str | Path) -> list[EvalInstance]:
    """Load SWE-bench (or SWE-bench Lite) instances from its parquet file.

    We read only the gold `patch` (the source fix). SWE-bench keeps test changes in a
    separate `test_patch`, which we ignore: the question is where the fix goes. We also
    ignore `hints_text` (issue comments), which can mention the fix and leak the answer.
    """
    import pyarrow.parquet as pq  # dev-only dependency, only needed for evaluation

    instances = []
    for row in pq.read_table(parquet_path).to_pylist():
        gold, new = parse_changed_files(row["patch"])
        instances.append(
            EvalInstance(row["instance_id"], row["repo"], row["base_commit"], row["problem_statement"], gold, new, row["patch"])
        )
    return instances


def split_of(instance_id: str, dev_fraction: float = 1 / 3) -> str:
    """Assign an instance to "dev" or "test" from a hash of its id.

    A hash (not random.shuffle) means the split never changes: not with a new seed, not
    with a different row order, not when instances are added. Each instance's side is fixed.
    """
    bucket = int(hashlib.sha256(instance_id.encode()).hexdigest(), 16) % 1000
    return "dev" if bucket < dev_fraction * 1000 else "test"


def recall_at_k(ranked_files: list[str], gold_files: list[str], k: int) -> float:
    """Fraction of the gold files that appear in the top k of the ranking."""
    if not gold_files:
        raise ValueError("recall is undefined without gold files")
    top_k = set(ranked_files[:k])
    return sum(f in top_k for f in gold_files) / len(gold_files)
