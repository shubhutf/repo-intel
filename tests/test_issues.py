"""Reading the issue: GitHub link (fake server), text file, or plain text."""

import httpx
import pytest

from repo_intel.issues import IssueError, read_issue


def github(status=200, payload=None, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(str(request.url))
        return httpx.Response(status, json=payload or {})
    return httpx.MockTransport(handler)


def test_github_link_fetches_title_and_body():
    seen = []
    transport = github(payload={"title": "Crash on empty list", "body": "Steps: ..."}, seen=seen)
    text = read_issue("https://github.com/psf/requests/issues/6700#issuecomment-1", transport)
    assert text == "Crash on empty list\nSteps: ..."
    assert seen == ["https://api.github.com/repos/psf/requests/issues/6700"]


def test_issue_without_body_is_just_the_title():
    assert read_issue("https://github.com/a/b/issues/1", github(payload={"title": "T", "body": None})) == "T"


def test_missing_issue_is_a_clear_error():
    with pytest.raises(IssueError, match="a/b#9: HTTP 404"):
        read_issue("https://github.com/a/b/issues/9", github(status=404))


def test_text_file_and_plain_text(tmp_path):
    issue_file = tmp_path / "issue.txt"
    issue_file.write_text("From a file", encoding="utf-8")
    assert read_issue(str(issue_file)) == "From a file"
    assert read_issue("Pasted issue text\nwith two lines") == "Pasted issue text\nwith two lines"
    assert read_issue("https://github.com/a/b/pull/3") == "https://github.com/a/b/pull/3"  # not an issue link
