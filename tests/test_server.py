"""MCP server tests: the two tools, their errors, and what an assistant sees. No real model, no real LLM."""

import asyncio
import json
import threading
import time

import httpx
import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from repo_intel import server as server_module
from repo_intel.embedder import Embedder
from repo_intel.llm import LLMClient, LLMConfig
from repo_intel.server import RepoIntel


class FakeModel:
    """Deterministic vectors: how often a text mentions 'save', 'load' and anything else."""

    def encode(self, texts, **kwargs):
        vectors = np.array([[t.count("save"), t.count("load"), 1.0] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def fake_llm(reply: dict) -> LLMClient:
    """An LLM that always gives the same JSON plan (the fire drill from test_llm.py)."""

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    return LLMClient(LLMConfig("https://llm.example/", "fake-model", "k"), transport=httpx.MockTransport(handler))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "storage.py").write_text(
        "def save_file(path):\n    write(path)\n\n\ndef load_file(path):\n    return read(path)\n"
    )
    (root / "pkg" / "views.py").write_text("def index():\n    return 'home'\n")
    return root


def make_state(tmp_path, llm=None) -> RepoIntel:
    embedder = Embedder(model=FakeModel(), cache_dir=tmp_path / "cache")
    return RepoIntel(embedder=embedder, llm_client=llm, index_dir=tmp_path / "index")


def test_search_code_ranks_the_matching_function_first_with_line_numbers(tmp_path, repo):
    result = make_state(tmp_path).search_code(str(repo), "saving a file is broken: save fails", k=2)
    assert result.splitlines()[1] == " 1. pkg/storage.py  (best match: save_file, lines 1-2)"
    assert "1. pkg/storage.py:1-2  function save_file" in result


def test_search_sees_edits_made_since_the_last_call(tmp_path, repo):
    state = make_state(tmp_path)
    state.search_code(str(repo), "save")
    (repo / "pkg" / "backup.py").write_text("def save_backup():\n    save(save(save()))\n")
    assert "pkg/backup.py" in state.search_code(str(repo), "save save", k=1)


def test_a_wrong_folder_is_a_clear_error_not_a_crash(tmp_path):
    with pytest.raises(ToolError, match="Not a folder"):
        make_state(tmp_path).search_code(str(tmp_path / "nope"), "save")


def test_plan_for_issue_returns_the_checked_plan(tmp_path, repo):
    llm = fake_llm({
        "summary": "Saving fails.",
        "files": [
            {"path": "pkg/storage.py", "functions": ["save_file"], "reason": "it writes the file"},
            {"path": "pkg/made_up.py", "functions": ["ghost"], "reason": "invented"},
        ],
        "steps": ["Fix save_file."],
    })
    result = make_state(tmp_path, llm).plan_for_issue(str(repo), "save_file crashes when saving")
    assert "`save_file` (lines 1-2)" in result  # line numbers looked up in the index
    assert "pkg/made_up.py**  (WARNING: no such file)" in result  # the hallucination check still runs
    assert "1. Fix save_file." in result


def test_plan_for_issue_with_agent_explores_then_shows_its_steps(tmp_path, repo):
    replies = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "pkg/storage.py", "start": 1, "end": 2})}}]},
        {"role": "assistant", "content": json.dumps({
            "summary": "Saving fails.",
            "files": [{"path": "pkg/storage.py", "functions": ["save_file"], "reason": "it writes the file"}],
            "steps": ["Fix save_file."]})},
    ]
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": replies[len(seen) - 1]}]})

    llm = LLMClient(LLMConfig("https://llm.example/", "fake-model", "k"), transport=httpx.MockTransport(handler))
    state = make_state(tmp_path, llm)
    result = state.plan_for_issue(str(repo), "save_file crashes when saving", agent=True)
    assert "`save_file` (lines 1-2)" in result  # the same checked plan as one-shot
    assert "**Agent:** 1 tool steps, 2 LLM calls" in result
    assert '1. `read_file({"path": "pkg/storage.py", "start": 1, "end": 2}) -> 1: def save_file(path):`' in result
    assert "tools" in seen[0]  # the agent sends its tool list; one-shot doesn't
    assert not state._lock.locked()  # the lock is free again after the agent's searches


def test_missing_llm_settings_are_a_clear_error(tmp_path, repo, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(ToolError, match="LLM_API_KEY"):
        make_state(tmp_path).plan_for_issue(str(repo), "save fails")


class SlowModel(FakeModel):
    """Embeds only after the test says go, so we can look at the server while it is busy."""

    def __init__(self):
        self.go = threading.Event()

    def encode(self, texts, **kwargs):
        if len(texts) > 1:  # chunks wait; a one-text call is a search query
            self.go.wait(timeout=10)
        return super().encode(texts, **kwargs)


def test_a_big_new_repo_is_indexed_in_the_background_with_progress(tmp_path, repo):
    model = SlowModel()
    state = RepoIntel(embedder=Embedder(model=model, cache_dir=tmp_path / "cache"), index_dir=tmp_path / "index",
                      inline_embed_limit=1)  # this repo's 3 functions count as "big"
    with pytest.raises(ToolError, match="First time searching repo: indexing 3 functions in the background"):
        state.search_code(str(repo), "save")
    with pytest.raises(ToolError, match=r"Still indexing repo: 0/3 functions \(0%\)"):
        state.search_code(str(repo), "save")  # answers at once, even while the job is busy

    model.go.set()
    for _ in range(100):  # wait for the background job to finish
        if all(job.finished for job in state._jobs.values()):
            break
        time.sleep(0.05)
    assert "pkg/storage.py" in state.search_code(str(repo), "save")
    assert (tmp_path / "cache").exists()  # the vectors were saved for the next start


def test_a_failed_background_job_is_reported_then_retried(tmp_path, repo):
    class BrokenModel:
        def encode(self, texts, **kwargs):
            raise RuntimeError("out of memory")

    state = RepoIntel(embedder=Embedder(model=BrokenModel(), cache_dir=tmp_path / "cache"),
                      index_dir=tmp_path / "index", inline_embed_limit=1)
    with pytest.raises(ToolError, match="First time"):
        state.search_code(str(repo), "save")
    for _ in range(100):
        if all(job.finished for job in state._jobs.values()):
            break
        time.sleep(0.05)
    with pytest.raises(ToolError, match="Indexing repo failed: out of memory. Call again to retry"):
        state.search_code(str(repo), "save")
    with pytest.raises(ToolError, match="First time"):  # the retry starts a new job
        state.search_code(str(repo), "save")


def test_the_assistant_sees_both_tools_with_their_descriptions():
    tools = {tool.name: tool for tool in asyncio.run(server_module.server.list_tools())}
    assert set(tools) == {"search_code", "plan_for_issue"}
    assert "line numbers" in tools["search_code"].description
    assert set(tools["plan_for_issue"].input_schema["required"]) == {"repo_path", "issue"}
    assert "agent" in tools["plan_for_issue"].input_schema["properties"]  # optional, off by default


def test_a_tool_call_through_the_mcp_layer(tmp_path, repo, monkeypatch):
    monkeypatch.setattr(server_module, "state", make_state(tmp_path))
    result = asyncio.run(server_module.server.call_tool("search_code", {"repo_path": str(repo), "query": "save"}))
    assert not result.is_error
    assert "pkg/storage.py" in result.content[0].text
