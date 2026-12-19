"""Build an eval set from real repos: closed issues whose fix was one merged PR.

Usage:
  uv run python eval/mine_issues.py gsoc pydata/xarray mesa/mesa networkx/networkx
  uv run python eval/mine_issues.py multidev dask/dask geopandas/geopandas holoviz/panel pydantic/pydantic \
      pymc-devs/pymc statsmodels/statsmodels --min-files 2 --max-files 10 --max-per-repo 30

Needs GITHUB_TOKEN in .env (a fine-grained token with read-only access to public repos):
GitHub's GraphQL API, which knows which issues a PR closes, only works with a token.

Why a second set: SWE-bench Lite only has single-file fixes and strips every non-Python
change from its gold patches. Real fixes often touch several files, some of them not .py
(docs, configs, JS). This set keeps them, so we can report recall on all changed files
and on .py files only.

Rules (each one guards against a wrong or leaked answer):
- The PR is merged and was opened in 2024 or later: after SWE-bench was collected and after
  the embedding model was trained, so neither has seen these fixes.
- The PR closes exactly one issue of the same repo, and that issue is closed by no other
  kept PR: one question, one answer.
- The issue was opened before the PR, so its text can't describe a fix that already exists.
- Index at the merge commit's first parent (the code right before the fix landed), and the
  gold patch is exactly the diff from there to the merge commit.
- Test files are dropped from the gold patch (kept in test_patch), as in SWE-bench.
- Changelog files (whats-new.rst, HISTORY.md, ...) are dropped and counted: nearly every PR
  touches them, and they say nothing about where the fix goes. Generated files (lock files,
  bundled dist/ folders) are dropped for the same reason: nobody edits them by hand.

Output: eval/<name>_issues.parquet (same columns as SWE-bench, so the whole eval harness
reads it) and eval/<name>_split.json, which puts every instance in the <name> split. Both are
committed: re-mining later would pick newer PRs, so the saved file pins the exact set, and
the script refuses to overwrite one.

Two sets:
- gsoc: for testing only, never tune anything on it.
- multidev: fixes that change 2-10 existing files, at least 2 of them of a kind the engine
  indexes (not e.g. Rust), from other repos than gsoc and SWE-bench Lite. This is the one to
  tune multi-file ideas on. Over 10 files is a refactor, and can't fit in a top 10.
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from repo_intel.chunker import CHANGELOG, is_test_file, is_text_file
from repo_intel.evaluation import DIFF_HEADER, parse_changed_files

SINCE = "2024-01-01"
# Release notes the engine's CHANGELOG pattern misses (statsmodels, panel), and generated files.
# Neither occurs in the gsoc set, which was mined before this pattern existed.
NOT_THE_FIX = re.compile(r"/release/version|(^|/)releases\.md$|upcoming_changes/|\.lock$|/dist/")

PRS_QUERY = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: MERGED, first: 50, after: $after, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number createdAt
        mergeCommit { oid parents(first: 1) { nodes { oid } } }
        closingIssuesReferences(first: 5) {
          nodes { number title body createdAt repository { nameWithOwner } }
        }
      }
    }
  }
}
"""


def request(client: httpx.Client, method: str, url: str, **kwargs) -> httpx.Response:
    """One API call, retried on network errors and server hiccups (the connection is flaky)."""
    for wait in [0, 10, 30, 60, 120]:
        time.sleep(wait)
        try:
            response = client.request(method, url, **kwargs)
        except httpx.TransportError as error:
            print(f"    network error, retrying: {error}", flush=True)
            continue
        if response.status_code < 500:
            response.raise_for_status()
            return response
        print(f"    GitHub returned {response.status_code}, retrying", flush=True)
    raise RuntimeError(f"giving up on {url}")


def merged_prs(client: httpx.Client, repo: str):
    """Merged PRs of the repo, newest first, until they are older than SINCE."""
    owner, name = repo.split("/")
    after = None
    while True:
        body = {"query": PRS_QUERY, "variables": {"owner": owner, "name": name, "after": after}}
        data = request(client, "POST", "https://api.github.com/graphql", json=body).json()
        if "errors" in data:
            raise RuntimeError(f"GraphQL error for {repo}: {data['errors']}")
        page = data["data"]["repository"]["pullRequests"]
        for pr in page["nodes"]:
            if pr["createdAt"] < SINCE:
                return
            yield pr
        if not page["pageInfo"]["hasNextPage"]:
            return
        after = page["pageInfo"]["endCursor"]


def split_diff(diff: str) -> list[tuple[str, str]]:
    """A unified diff as (file path, that file's section of the diff) pairs."""
    sections = []
    for line in diff.splitlines(keepends=True):
        if match := DIFF_HEADER.match(line.rstrip("\n")):
            sections.append([match.group(1), line])
        elif sections:
            sections[-1][1] += line
    return [(path, text) for path, text in sections]


def is_changelog(path: str) -> bool:
    return not path.endswith(".py") and bool(CHANGELOG.search(path) or NOT_THE_FIX.search(path))


def mine_repo(client: httpx.Client, repo: str, max_rows: int = 100, min_files: int = 1,
              max_files: int | None = None) -> list[dict]:
    """The repo's most recent fixes, at most max_rows, with min_files to max_files existing files changed."""
    candidates, closers = [], {}  # closers: issue number -> how many merged PRs close it
    for pr in merged_prs(client, repo):
        issues = [i for i in pr["closingIssuesReferences"]["nodes"] if i["repository"]["nameWithOwner"] == repo]
        for issue in issues:
            closers[issue["number"]] = closers.get(issue["number"], 0) + 1
        if len(issues) == 1 and pr["mergeCommit"]:
            candidates.append((pr, issues[0]))
    print(f"[{repo}] {len(candidates)} merged PRs since {SINCE} close exactly one issue", flush=True)

    rows, skipped = [], {"issue closed by several PRs": 0, "issue opened after the PR": 0,
                         "empty issue text": 0, "no source change": 0, "too few files": 0, "too many files": 0}
    for pr, issue in candidates:
        if len(rows) == max_rows:
            break
        if closers[issue["number"]] > 1:
            skipped["issue closed by several PRs"] += 1
            continue
        if issue["createdAt"] > pr["createdAt"]:
            skipped["issue opened after the PR"] += 1
            continue
        if not (issue["body"] or "").strip():
            skipped["empty issue text"] += 1
            continue
        merge = pr["mergeCommit"]["oid"]
        base = pr["mergeCommit"]["parents"]["nodes"][0]["oid"]
        diff = request(client, "GET", f"https://api.github.com/repos/{repo}/compare/{base}...{merge}",
                       headers={"Accept": "application/vnd.github.diff"}).text
        source, tests, changelogs = [], [], []
        for path, text in split_diff(diff):
            if is_test_file(path):
                tests.append(text)
            elif is_changelog(path):
                changelogs.append(path)
            else:
                source.append(text)
        if not source:
            skipped["no source change"] += 1
            continue
        changed, _ = parse_changed_files("".join(source))  # new files don't count: search can't find them
        searchable = [f for f in changed if f.endswith(".py") or is_text_file(f)]
        if min_files > 1 and len(searchable) < min_files:
            skipped["too few files"] += 1
            continue
        if max_files and len(changed) > max_files:
            skipped["too many files"] += 1
            continue
        rows.append({
            "instance_id": f"{repo.replace('/', '__')}-{pr['number']}",
            "repo": repo,
            "base_commit": base,
            "problem_statement": f"{issue['title']}\n{issue['body']}",
            "patch": "".join(source),
            "test_patch": "".join(tests),
            "changelog_files": changelogs,
            "pr_number": pr["number"],
            "issue_number": issue["number"],
            "created_at": pr["createdAt"],
        })
    print(f"[{repo}] kept {len(rows)}; skipped: {skipped}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="name of the set, e.g. gsoc: also its split name")
    parser.add_argument("repos", nargs="+", help="GitHub repos, e.g. dask/dask")
    parser.add_argument("--min-files", type=int, default=1, help="keep fixes that change at least this many existing files the engine indexes")
    parser.add_argument("--max-files", type=int, help="keep fixes that change at most this many existing files")
    parser.add_argument("--max-per-repo", type=int, default=100, help="most recent first")
    args = parser.parse_args()

    out_file = Path(__file__).parent / f"{args.name}_issues.parquet"
    split_file = Path(__file__).parent / f"{args.name}_split.json"
    if out_file.exists():
        sys.exit(f"{out_file} already exists. Re-mining would change the set and break every number measured on it.")
    load_dotenv()
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        sys.exit("GITHUB_TOKEN is missing: add a read-only GitHub token to .env first.")
    import pyarrow as pa  # dev-only dependency, only needed for evaluation
    import pyarrow.parquet as pq

    rows = []
    with httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=60, follow_redirects=True) as client:
        for repo in args.repos:
            rows += mine_repo(client, repo, args.max_per_repo, args.min_files, args.max_files)

    pq.write_table(pa.Table.from_pylist(rows), out_file)
    split_file.write_text(json.dumps({args.name: sorted(r["instance_id"] for r in rows)}, indent=1) + "\n")
    print(f"saved {len(rows)} instances to {out_file} and {split_file}")


if __name__ == "__main__":
    main()
