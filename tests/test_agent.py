"""Agent tests: each tool, and the loop driven by a scripted fake LLM (no real model, no real LLM)."""

import json
import subprocess

import httpx
import numpy as np
import pytest

from repo_intel.agent import MAX_READ_LINES, AgentTools, FolderFiles, GitFiles, run_agent
from repo_intel.embedder import Embedder
from repo_intel.engine import Searcher, index_repo
from repo_intel.llm import LLMClient, LLMConfig, LLMError


class FakeModel:
    """Deterministic vectors: how often a text mentions 'save', 'load' and anything else."""

    def encode(self, texts, **kwargs):
        vectors = np.array([[t.count("save"), t.count("load"), 1.0] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "storage.py").write_text(
        "def save_file(path):\n    write(path)\n\n\ndef write(path):\n    open(path, 'w')\n"
    )
    (root / "pkg" / "cli.py").write_text("from pkg.storage import save_file\n\n\ndef main():\n    save_file('x')\n")
    (root / "README.md").write_text("# pkg\nCall save_file(path) to save a file.\n")
    return root


@pytest.fixture
def tools(tmp_path, repo):
    chunks = index_repo(repo, tmp_path / "index")
    searcher = Searcher(Embedder(model=FakeModel(), cache_dir=tmp_path / "cache"))
    return AgentTools(FolderFiles(repo), chunks, searcher)


def scripted_llm(replies: list[dict], seen: list[dict]) -> LLMClient:
    """A fake LLM that gives these messages in order, and records every request it gets."""

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": replies[len(seen) - 1]}]})

    return LLMClient(LLMConfig("https://llm.example/", "fake", "k"), transport=httpx.MockTransport(handler))


def tool_call(name, arguments, call_id="c1"):
    return {"role": "assistant", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


PLAN = {"summary": "save breaks", "files": [{"path": "pkg/storage.py", "functions": ["write"], "reason": "opens badly"}],
        "steps": ["Fix write."]}


# ---- the tools ----

def test_search_code_uses_the_shared_pipeline_and_remembers_what_it_showed(tools):
    result = tools.search_code("save save")
    assert result.startswith("Top 10 files:")
    assert "pkg/storage.py" in result
    assert "pkg/storage.py" in tools.seen_files


def test_read_file_numbers_lines_and_stays_inside_the_repo(tools):
    assert tools.read_file("pkg/storage.py", 5, 6) == "5: def write(path):\n6:     open(path, 'w')\n(file has 6 lines; showing 5-6)"
    assert tools.read_file("../outside.py").startswith("Error: no such file")
    assert tools.read_file("pkg/nope.py").startswith("Error: no such file")


def test_read_file_shows_at_most_a_page(tmp_path):
    root = tmp_path / "big"
    root.mkdir()
    (root / "long.py").write_text("x = 1\n" * 500)
    result = AgentTools(FolderFiles(root), [], None).read_file("long.py")
    assert result.splitlines()[-2].startswith(f"{MAX_READ_LINES}: ")
    assert result.endswith(f"(file has 500 lines; showing 1-{MAX_READ_LINES})")


def test_find_references_lists_callers_not_the_definition(tools):
    result = tools.find_references("save_file")
    assert "pkg/cli.py:4-5  function main:  save_file('x')" in result
    assert "function save_file" not in result
    assert tools.find_references("storage.write").startswith("1 uses of 'write'")  # dotted names work too
    assert tools.find_references("nothing_uses_this") == "No uses of 'nothing_uses_this' found."


def test_find_references_skips_docs(tools):
    assert "README.md" not in tools.find_references("save_file")  # the README mentions it, but it is not a caller


def test_the_agent_starts_from_the_code_and_the_docs_list(tools):
    seen = []
    run_agent(scripted_llm([{"role": "assistant", "content": json.dumps(PLAN)}], seen), "Saving a file fails", tools)
    first_question = seen[0]["messages"][1]["content"]
    assert "## Docs and config files found by search" in first_question and "README.md" in first_question


def test_list_directory(tools):
    assert tools.list_directory("") == "README.md\npkg/"
    assert tools.list_directory("pkg") == "cli.py\nstorage.py"
    assert tools.list_directory("nope").startswith("Error")


def test_mistakes_go_back_to_the_llm_as_text(tools):
    assert tools.run("delete_repo", {}) == "Error: there is no tool called 'delete_repo'."
    assert tools.run("read_file", {"file": "x"}).startswith("Error: bad arguments for read_file")


def test_git_files_read_a_commit_without_checking_it_out(tmp_path):
    root = tmp_path / "g"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("old = 1\n")

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "first")
    first = git("rev-parse", "HEAD")
    (root / "pkg" / "a.py").write_text("new = 2\n")  # the working copy moves on; the commit doesn't
    files = GitFiles(root, first)
    assert files.read("pkg/a.py") == "old = 1\n"
    assert files.read("pkg/missing.py") is None
    assert files.list("") == ["pkg/"]
    assert files.list("pkg") == ["a.py"]


# ---- the loop ----

def test_the_agent_calls_tools_sends_results_back_then_plans(tools):
    seen = []
    llm = scripted_llm([tool_call("search_code", {"query": "save"}),
                        tool_call("read_file", {"path": "pkg/storage.py", "start": 5, "end": 6}, "c2"),
                        {"role": "assistant", "content": json.dumps(PLAN)}], seen)
    result = run_agent(llm, "Saving a file fails", tools)

    assert result.llm_calls == 3
    assert [s.split("(")[0] for s in result.steps] == ["search_code", "read_file"]
    last_request = seen[-1]["messages"]
    assert last_request[-1] == {"role": "tool", "tool_call_id": "c2", "name": "read_file",
                                "content": "5: def write(path):\n6:     open(path, 'w')\n(file has 6 lines; showing 5-6)"
                                           "\n\n[2 tool steps left]"}
    assert [f.path for f in result.plan.files] == ["pkg/storage.py"]
    assert result.plan.hallucinations == []  # checked against the index like a one-shot plan


def test_the_agent_starts_with_what_one_shot_sees_and_can_answer_at_once(tools):
    seen = []
    llm = scripted_llm([{"role": "assistant", "content": json.dumps(PLAN)}], seen)
    result = run_agent(llm, "Saving a file fails: save save", tools)
    first_question = seen[0]["messages"][1]["content"]
    assert first_question.startswith("## Issue\nSaving a file fails")
    assert "## Code snippets found by search" in first_question
    assert "pkg/storage.py :: save_file" in first_question  # the snippets one-shot would show
    assert result.llm_calls == 1 and result.steps == []
    assert any(c.name == "save_file" for c in result.plan.context)


def test_out_of_steps_forces_an_answer_without_tools(tools):
    seen = []
    replies = [tool_call("search_code", {"query": "save"}, f"c{i}") for i in range(3)]
    llm = scripted_llm(replies + [{"role": "assistant", "content": json.dumps(PLAN)}], seen)
    result = run_agent(llm, "Saving fails", tools, max_steps=3)
    assert result.llm_calls == 4
    assert seen[-1]["tool_choice"] == "none"
    assert seen[-1]["messages"][-1]["content"].startswith("You are out of steps")


def test_broken_json_arguments_and_answers_are_retried(tools):
    seen = []
    bad_call = {"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "search_code", "arguments": "{not json"}}]}
    llm = scripted_llm([bad_call, {"role": "assistant", "content": "I think it is storage.py"},
                        {"role": "assistant", "content": json.dumps(PLAN)}], seen)
    result = run_agent(llm, "Saving fails", tools)
    assert seen[1]["messages"][-1]["content"] == "Error: arguments must be a JSON object.\n\n[3 tool steps left]"
    assert seen[2]["messages"][-1]["content"].startswith("That was not valid JSON")
    assert result.llm_calls == 3 and result.plan.files[0].path == "pkg/storage.py"


def test_an_answer_that_stays_broken_is_an_error(tools):
    llm = scripted_llm([{"role": "assistant", "content": "no idea"}] * 2, [])
    with pytest.raises(LLMError):
        run_agent(llm, "Saving fails", tools)
