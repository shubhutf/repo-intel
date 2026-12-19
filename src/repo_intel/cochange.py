"""Files that tend to change together, learned from a repo's own commit history.

A fix often needs several files, and search finds the one whose words match the issue. Its
partners (the other half of a pair, the docs page, the second backend) may share no words with
the issue at all, but past commits show that they change together.

Not used by the search: it helped on the tuning set and failed on the test set (EXPERIMENTS.md, 2026-12-19).

  read_history(root, commit)  -> for each past change, the files it touched
  partners(history, seeds)    -> files that changed together with the seeds, with a score each
"""

import subprocess
from collections import Counter
from pathlib import Path

MAX_FILES = 30  # a change of more files than this (reformatting, a mass rename) links everything to everything
SMOOTHING = 5  # acts like 5 extra changes without a partner, so a file changed only once or twice can't score 100%


def read_history(root: str | Path, commit: str = "HEAD") -> list[list[str]]:
    """The files of every change up to and including `commit`, newest first. Nothing later is
    read, so the eval can ask for the history as it was before a fix.

    One change = one commit on the main line (--first-parent), compared with the one before it.
    So a merged pull request counts as one change, whether it was squashed or merged.
    --no-renames: detecting renames needs file contents, which partial clones don't have."""
    output = subprocess.run(
        ["git", "-c", "core.quotepath=false", "log", "--first-parent", "--diff-merges=first-parent",
         "--no-renames", "--name-only", "--format=%x00", commit, "--"],
        cwd=root, capture_output=True, encoding="utf-8", errors="replace", check=True).stdout
    changes = ([line for line in block.split("\n") if line] for block in output.split("\0"))
    return [files for files in changes if files]


def partners(history: list[list[str]], seeds: list[str]) -> dict[str, float]:
    """Score of every file that changed together with a seed: of the seed's past changes, the
    share that also touched the file. A change of n files counts 1/(n-1) towards each partner,
    because two files changed on their own say more than two among 25. With several seeds (best first) the shares are added up,
    the n-th seed counting 1/n, so a file that goes with two seeds beats one that goes with one."""
    changes = Counter()  # seed -> how many changes touched it
    together = {seed: Counter() for seed in seeds}  # seed -> file -> changes that touched both, small ones counting more
    for files in history:
        if len(files) > MAX_FILES:
            continue
        for seed in together.keys() & set(files):
            changes[seed] += 1
            for file in files:
                if file != seed:
                    together[seed][file] += 1 / (len(files) - 1)
    scores = Counter()
    for n, seed in enumerate(seeds, 1):
        for file, count in together[seed].items():
            scores[file] += count / (changes[seed] + SMOOTHING) / n
    return dict(scores)
