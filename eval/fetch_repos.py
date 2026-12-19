"""Download each SWE-bench repo once and check out every base commit an eval split needs.

Usage:  uv run python eval/fetch_repos.py data/swebench/swe_lite_test.parquet dev [repo ...]

Built for a slow, flaky connection:
- No full clone: each needed commit is fetched on its own (--depth=1), and with
  --filter=blob:none, so only its folder listing comes down, no file contents.
  Contents are fetched when the commit is checked out. A dropped connection only
  loses one small piece, which is retried.
- Sparse checkout of the file kinds the engine indexes (.py, plus docs and configs since
  INDEX_VERSION 3): images and data files are never downloaded, and search sees exactly the
  files a user's search would.
- core.autocrlf=false: keep files byte-for-byte as in the repo (no Windows line-ending
  conversion), so chunk text, and therefore cache keys, are the same on any machine.

Each checkout verifies that the gold files exist at the base commit. A missing gold
file means a broken instance, and we want to know before evaluating, not during.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from repo_intel.chunker import TEXT_EXTENSIONS
from repo_intel.evaluation import load_swebench

REPOS_DIR = Path("data/repos")
SPLIT_FILE = Path(__file__).parent / "swebench_lite_split.json"
MINED_SPLITS = ("gsoc", "multidev")  # each in its own <name>_split.json, written by mine_issues.py
SPLITS = ("dev", "test", *MINED_SPLITS)
SPARSE_PATTERNS = ["*.py", *sorted(f"*{extension}" for extension in TEXT_EXTENSIONS)]


def split_ids(split: str) -> set[str]:
    """Instance ids of a split: dev/test of SWE-bench Lite, or a set mined from real repos."""
    file = Path(__file__).parent / f"{split}_split.json" if split in MINED_SPLITS else SPLIT_FILE
    return set(json.loads(file.read_text())[split])


RETRY_WAITS = [10, 30, 60, 120, 180]  # seconds between attempts on a flaky connection


STEP_TIMEOUT = 600  # seconds: a git step that takes longer is assumed stuck, killed and retried


def git(*args: str, cwd: Path | None = None, timeout: int = STEP_TIMEOUT) -> str:
    # http.version=HTTP/1.1: the default HTTP/2 tends to drop long transfers on a weak link.
    # lowSpeedLimit/Time: abort a transfer that stays under 1 KB/s for 60 s. Without these,
    # git waits forever on a silent connection (one sphinx checkout hung for 75 minutes).
    command = [
        "git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1",
        "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60", *args,
    ]
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                                timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"git {' '.join(args)} timed out after {timeout}s")
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def with_retries(action, description: str):
    """Run a network action; on failure wait and try again (the connection drops sometimes)."""
    for attempt, wait in enumerate([0, *RETRY_WAITS], 1):
        if wait:
            print(f"    retry {attempt - 1}/{len(RETRY_WAITS)} for {description} in {wait}s", flush=True)
            time.sleep(wait)
        try:
            return action()
        except RuntimeError as error:
            last_error = error
            print(f"    network error on {description}: {str(error).splitlines()[-1]}", flush=True)
    raise last_error


def repo_dir(repo: str) -> Path:
    return REPOS_DIR / repo.replace("/", "__")


def init_repo(repo: str) -> Path:
    """An empty local repo pointing at GitHub, set up for partial + sparse checkouts.

    We don't clone the whole history: on a weak connection one big download keeps dying
    near the end and restarting from zero. Instead each needed commit is fetched on its
    own (see fetch_commit), so a dropped connection only loses one small piece.
    Repos fully cloned by an earlier version of this script are reused as they are.
    """
    path = repo_dir(repo)
    if (path / ".git").exists():
        # Repos set up when only .py was indexed get the new patterns; the next checkout downloads them.
        with_retries(lambda: git("sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS, cwd=path), "sparse-checkout")
        return path
    temp = path.with_name(path.name + ".partial")  # renamed only when setup succeeded
    if temp.exists():
        shutil.rmtree(temp, onexc=_make_writable_and_retry)
    temp.mkdir(parents=True)
    git("init", "--quiet", cwd=temp)
    git("remote", "add", "origin", f"https://github.com/{repo}.git", cwd=temp)
    # Mark GitHub as a "promisor": missing file contents may be fetched from it on checkout.
    git("config", "remote.origin.promisor", "true", cwd=temp)
    git("config", "remote.origin.partialclonefilter", "blob:none", cwd=temp)
    git("sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS, cwd=temp)
    temp.rename(path)
    return path


def fetch_commit(path: Path, commit: str):
    """Download one commit and its folder listing, no file contents (a no-op if we have it)."""
    with_retries(
        lambda: git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", commit, cwd=path),
        f"fetch {commit[:10]}",
    )


def checkout(path: Path, commit: str):
    """Switch to the commit. Git downloads the files it doesn't have yet, in one batch."""
    with_retries(lambda: git("checkout", "--quiet", "--detach", "--force", commit, cwd=path), f"checkout {commit[:10]}")


def exists_in_commit(path: Path, commit: str, file: str) -> bool:
    """Is the file in the commit? Asks git, not the disk: the sparse checkout only puts .py files
    on disk, but gold files of the mined set can be docs or configs."""
    return bool(git("ls-tree", "--name-only", commit, "--", file, cwd=path).strip())


def _make_writable_and_retry(func, path, _exc):
    """Git marks some files read-only, which stops shutil.rmtree on Windows."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def folder_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main():
    parquet, split_name, *only_repos = sys.argv[1:]
    wanted = split_ids(split_name)
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted and (not only_repos or instance.repo in only_repos):
            by_repo[instance.repo].append(instance)

    # Smallest repos first: if something is broken, it shows up in minutes, not after django.
    for repo, instances in sorted(by_repo.items(), key=lambda kv: len(kv[1])):
        start = time.perf_counter()
        print(f"[{repo}] starting ({len(instances)} {split_name} instances)", flush=True)
        path = init_repo(repo)

        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            t = time.perf_counter()
            fetch_commit(path, instance.base_commit)
            checkout(path, instance.base_commit)
            missing = [f for f in instance.gold_files if not exists_in_commit(path, instance.base_commit, f)]
            py_files = sum(1 for _ in path.rglob("*.py"))
            status = f"MISSING GOLD {missing}" if missing else "ok"
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: {status} "
                  f"({py_files} .py files, {time.perf_counter() - t:.0f}s)", flush=True)

        print(f"[{repo}] DONE in {time.perf_counter() - start:.0f}s, .git now {folder_mb(path / '.git'):.0f} MB", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
