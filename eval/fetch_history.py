"""Download the commit history of each repo in an eval split, for the co-change experiment.

Usage:  uv run python eval/fetch_history.py eval/multidev_issues.parquet multidev [repo ...]

fetch_repos.py downloads single commits, which have no past. This makes a second, bare copy in
data/history/<repo>.git with every commit and folder listing but no file contents
(--filter=blob:none): enough to ask "which files did this commit change", much smaller than a
full clone. The eval checkouts are not touched.

Each instance's base commit is then checked: it must be in the history with a past of its own,
because co-change may only look at commits made before the fix.
"""

import shutil
import sys
import time
from pathlib import Path

from fetch_repos import _make_writable_and_retry, folder_mb, git, with_retries
from run_eval import instances_by_repo

HISTORY_DIR = Path("data/history")
CLONE_TIMEOUT = 3600  # seconds: one big download, unlike the small steps of fetch_repos.py


def history_dir(repo: str) -> Path:
    return HISTORY_DIR / (repo.replace("/", "__") + ".git")


def clone_history(repo: str) -> Path:
    path = history_dir(repo)
    if path.exists():
        return path
    temp = path.with_name(path.name + ".partial")  # renamed only when the clone succeeded

    def clone():
        if temp.exists():
            shutil.rmtree(temp, onexc=_make_writable_and_retry)
        git("clone", "--quiet", "--bare", "--filter=blob:none", f"https://github.com/{repo}.git", str(temp),
            timeout=CLONE_TIMEOUT)

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    with_retries(clone, f"history of {repo}")
    temp.rename(path)
    return path


def has_commit(path: Path, commit: str) -> bool:
    try:
        git("merge-base", "--is-ancestor", commit, "HEAD", cwd=path)
        return True
    except RuntimeError:
        return False


def fetch_past(path: Path, commit: str):
    """Download one commit together with everything before it."""
    with_retries(lambda: git("fetch", "--quiet", "--filter=blob:none", "origin", commit, cwd=path), f"fetch {commit[:10]}")


def main():
    parquet, split, *only_repos = sys.argv[1:]
    for repo, instances in instances_by_repo(parquet, split):
        if only_repos and repo not in only_repos:
            continue
        start = time.perf_counter()
        print(f"[{repo}] starting", flush=True)
        path = clone_history(repo)
        # A fix made on a release branch has a base commit outside the main branch's history.
        for instance in instances:
            if not has_commit(path, instance.base_commit):
                fetch_past(path, instance.base_commit)
        pasts = [int(git("rev-list", "--count", "--first-parent", i.base_commit, cwd=path)) for i in instances]
        print(f"[{repo}] DONE in {time.perf_counter() - start:.0f}s, {folder_mb(path):.0f} MB, "
              f"{min(pasts)}-{max(pasts)} mainline commits before the fixes", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
