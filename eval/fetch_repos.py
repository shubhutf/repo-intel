"""Download each SWE-bench repo once and check out every base commit an eval split needs.

Usage:  uv run python eval/fetch_repos.py data/swebench/swe_lite_test.parquet dev [repo ...]

Built for a slow connection:
- Partial clone (--filter=blob:none): download the history (commits + folder listings)
  but no file contents. Contents are fetched only when a commit is checked out.
- Sparse checkout of *.py only: docs, images and data files are never downloaded.
  The chunker only reads .py files, so search sees exactly the same code.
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

from repo_intel.evaluation import load_swebench

REPOS_DIR = Path("data/repos")
SPLIT_FILE = Path(__file__).parent / "swebench_lite_split.json"


RETRY_WAITS = [10, 30, 60, 120, 180]  # seconds between attempts on a flaky connection


def git(*args: str, cwd: Path | None = None) -> str:
    # http.version=HTTP/1.1: the default HTTP/2 tends to drop long transfers on a weak link.
    result = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "-c", "http.version=HTTP/1.1", *args],
        cwd=cwd, capture_output=True, text=True,
    )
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


def clone(repo: str) -> Path:
    """Partial, sparse clone. Does nothing if the repo is already there.

    Clones into a temp folder and renames it at the end, so a clone that dies halfway
    never leaves a broken folder that later looks finished.
    """
    path = repo_dir(repo)
    if (path / ".git").exists():
        return path
    temp = path.with_name(path.name + ".partial")
    if temp.exists():
        shutil.rmtree(temp, onexc=_make_writable_and_retry)
    temp.parent.mkdir(parents=True, exist_ok=True)

    def do_clone():
        if temp.exists():
            shutil.rmtree(temp, onexc=_make_writable_and_retry)
        git("clone", "--filter=blob:none", "--no-checkout", "--quiet", f"https://github.com/{repo}.git", str(temp))

    with_retries(do_clone, f"clone {repo}")
    git("sparse-checkout", "set", "--no-cone", "*.py", cwd=temp)
    temp.rename(path)
    return path


def checkout(path: Path, commit: str):
    with_retries(lambda: git("checkout", "--quiet", "--detach", "--force", commit, cwd=path), f"checkout {commit[:10]}")


def _make_writable_and_retry(func, path, _exc):
    """Git marks some files read-only, which stops shutil.rmtree on Windows."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def folder_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main():
    parquet, split_name, *only_repos = sys.argv[1:]
    wanted = set(json.loads(SPLIT_FILE.read_text())[split_name])
    by_repo = defaultdict(list)
    for instance in load_swebench(parquet):
        if instance.instance_id in wanted and (not only_repos or instance.repo in only_repos):
            by_repo[instance.repo].append(instance)

    # Smallest repos first: if something is broken, it shows up in minutes, not after django.
    for repo, instances in sorted(by_repo.items(), key=lambda kv: len(kv[1])):
        start = time.perf_counter()
        print(f"[{repo}] cloning ({len(instances)} {split_name} instances)...", flush=True)
        path = clone(repo)
        print(f"[{repo}] cloned in {time.perf_counter() - start:.0f}s, {folder_mb(path / '.git'):.0f} MB", flush=True)

        for n, instance in enumerate(sorted(instances, key=lambda i: i.instance_id), 1):
            t = time.perf_counter()
            checkout(path, instance.base_commit)
            missing = [f for f in instance.gold_files if not (path / f).exists()]
            py_files = sum(1 for _ in path.rglob("*.py"))
            status = f"MISSING GOLD {missing}" if missing else "ok"
            print(f"[{repo}] {n}/{len(instances)} {instance.instance_id}: {status} "
                  f"({py_files} .py files, {time.perf_counter() - t:.0f}s)", flush=True)

        print(f"[{repo}] DONE in {time.perf_counter() - start:.0f}s, .git now {folder_mb(path / '.git'):.0f} MB", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
