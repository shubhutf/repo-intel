"""Turn what the user typed into issue text: a GitHub issue link, a text file, or the text itself."""

import re
from pathlib import Path

import httpx

ISSUE_URL = re.compile(r"^https?://github\.com/([^/\s]+)/([^/\s]+)/issues/(\d+)/?(?:[?#].*)?$")


class IssueError(RuntimeError):
    """The issue could not be read."""


def read_issue(arg: str, transport: httpx.BaseTransport | None = None) -> str:
    """Issue text, as "title" + newline + "body" (the same shape as SWE-bench problem statements)."""
    match = ISSUE_URL.match(arg.strip())
    if match:
        return _fetch_github_issue(*match.groups(), transport=transport)
    if len(arg) < 260 and Path(arg).is_file():  # long text can't be a path (and would error on Windows)
        return Path(arg).read_text(encoding="utf-8")
    return arg


def _fetch_github_issue(owner: str, repo: str, number: str, transport=None) -> str:
    """Public issues need no token (GitHub allows 60 such requests per hour per IP)."""
    url = f"https://api.github.com/repos/{owner}/{repo}/issues/{number}"
    with httpx.Client(timeout=30, transport=transport) as http:
        response = http.get(url, headers={"Accept": "application/vnd.github+json"})
    if response.status_code != 200:
        raise IssueError(f"Could not fetch {owner}/{repo}#{number}: HTTP {response.status_code}")
    issue = response.json()
    return f"{issue['title']}\n{issue.get('body') or ''}".strip()
