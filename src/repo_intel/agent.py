"""The agent: instead of one search and one LLM call, the LLM explores the repo with tools.

One-shot (plan.py) shows the LLM the code that one search found. When the fix is somewhere that
search ranked low (Day 12: the gold function was shown for only 67% of dev issues), the LLM has no
way to look further. Here it can: it asks for tools, our code runs them and returns the text, and
this repeats until it gives its plan or runs out of steps.

  LLM -> "call search_code('apart wrong result')"  -> we run it -> results go back to the LLM
  LLM -> "call read_file('sympy/polys/partfrac.py', 1, 80)"  -> ...
  LLM -> final answer: the same JSON plan as plan.py, checked by the same hallucination check

The LLM never runs anything itself: it only asks, and the code below decides what happens.
"""

import json
import logging
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from repo_intel.chunker import SKIP_DIRS, Chunk
from repo_intel.engine import Searcher
from repo_intel.llm import LLMClient, LLMError
from repo_intel.plan import Plan, build_messages, check_plan, parse_plan, select_context, select_doc_context
from repo_intel.search import format_results

logger = logging.getLogger(__name__)

MAX_STEPS = 4  # LLM calls that may ask for tools; then one more must answer (cost: 5 calls max). Day 17: was 8
MAX_RESULT_CHARS = 6_000  # per tool result (~1.5K tokens): the history is resent on every step
MAX_READ_LINES = 150
MAX_REFERENCES = 20

AGENT_PROMPT = """You help a developer who is new to a codebase fix a GitHub issue.
Find which files and functions need to change. You get the issue and the code a search engine
found for it (the most likely places, but some are unrelated). If that code already shows what
needs to change, answer right away. If not, explore the repository with tools:
- search_code: hybrid search over all functions and classes (try other words: error messages,
  function names, concepts).
- read_file: read lines of a file, to check what the code really does.
- find_references: where a function or class name is used (follow calls up or down).
- list_directory: see what a folder contains.
Test files are not indexed: do not look for tests, find the code that needs fixing.
Docs and config snippets (if any) come after the code: add such a file to your answer only if the
fix must change it too (with "functions": []), after the code files.
The place where a bug shows up is often not where it is caused: follow the calls.
Every tool step costs time and you have a limited number (shown after each result).
Answer as soon as you have read the code you would change.

When you are done, reply (with no tool call) with JSON only, in this shape:
{
  "summary": "one sentence: what is wrong",
  "files": [
    {"path": "path/from/the/repo.py", "functions": ["Class.method"], "reason": "why this needs a change"}
  ],
  "steps": ["step 1", "step 2"]
}
Rules: only name files and functions you saw in the snippets or tool results, named exactly as shown there.
Order files from most to least likely. Usually 1-2 files are enough. Steps must be concrete."""

FINAL_NUDGE = "You are out of steps. Give your final answer now, as the JSON described at the start."

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_code",
        "description": "Search the repository's functions and classes. Returns the top 10 files and top 10 "
                       "functions with line numbers.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "words describing what to find"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": f"Read lines start..end of a file (at most {MAX_READ_LINES} lines per call), with line numbers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "path from the repository root"},
            "start": {"type": "integer", "description": "first line (default 1)"},
            "end": {"type": "integer", "description": "last line"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "find_references",
        "description": f"Functions and classes whose code uses a name (up to {MAX_REFERENCES}), with the matching line.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "a function, method or class name, e.g. 'apart' or 'Poly.factor'"}},
            "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "list_directory",
        "description": "List the files and folders in a folder of the repository.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "folder path from the repository root ('' for the root)"}},
            "required": []}}},
]


class FolderFiles:
    """Files of a repo on disk (real use)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def read(self, path: str) -> str | None:
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root) or not target.is_file():  # no escaping the repo with "../"
            return None
        return target.read_text(encoding="utf-8", errors="replace")

    def list(self, path: str) -> list[str] | None:
        folder = (self.root / path).resolve()
        if not folder.is_relative_to(self.root) or not folder.is_dir():
            return None
        return sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir()
                      if not p.name.startswith(".") and p.name not in SKIP_DIRS)


class GitFiles:
    """Files of a repo at one commit, read from git without checking it out (the eval: 117 commits)."""

    def __init__(self, repo_dir: str | Path, commit: str):
        self.repo_dir, self.commit = str(repo_dir), commit

    def read(self, path: str) -> str | None:
        result = self._git("show", f"{self.commit}:{path.strip('/')}")
        return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else None

    def list(self, path: str) -> list[str] | None:
        result = self._git("ls-tree", f"{self.commit}:{path.strip('/')}")
        if result.returncode != 0:
            return None
        entries = []
        for line in result.stdout.decode("utf-8", errors="replace").splitlines():
            info, name = line.split("\t", 1)  # "<mode> <type> <hash>\t<name>"
            entries.append(name + ("/" if info.split()[1] == "tree" else ""))
        return sorted(entries)

    def _git(self, *args):
        return subprocess.run(["git", "-C", self.repo_dir, *args], capture_output=True, timeout=60, check=False)


class AgentTools:
    """What the LLM may ask for. Every result is plain text, kept short (it is resent every step)."""

    def __init__(self, files, chunks: list[Chunk], searcher: Searcher):
        self.files, self.chunks, self.searcher = files, chunks, searcher
        self.seen_files: set[str] = set()  # files the agent saw in search results or read

    def run(self, name: str, arguments: dict) -> str:
        """Run one tool call. Mistakes (unknown tool, bad arguments) go back to the LLM as text to fix."""
        tool = {"search_code": self.search_code, "read_file": self.read_file,
                "find_references": self.find_references, "list_directory": self.list_directory}.get(name)
        if tool is None:
            return f"Error: there is no tool called {name!r}."
        try:
            result = tool(**arguments)
        except TypeError as error:  # missing or unexpected arguments
            return f"Error: bad arguments for {name}: {error}"
        return result if len(result) <= MAX_RESULT_CHARS else result[:MAX_RESULT_CHARS] + "\n... (cut)"

    def search_code(self, query: str) -> str:
        searched, scores = self.searcher.search(self.chunks, query)  # the same pipeline as everywhere else
        top = np.argsort(-scores, kind="stable")[:30]
        self.seen_files.update(searched[i].file_path for i in top)
        return format_results(searched, scores, k=10)

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> str:
        text = self.files.read(path)
        if text is None:
            return f"Error: no such file: {path}"
        self.seen_files.add(path.strip("/"))
        lines = text.splitlines()
        start = max(1, int(start))
        end = min(len(lines), int(end) if end else start + MAX_READ_LINES - 1, start + MAX_READ_LINES - 1)
        body = "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, end + 1))
        more = f"\n(file has {len(lines)} lines; showing {start}-{end})" if end < len(lines) or start > 1 else ""
        return (body or "(no lines in that range)") + more

    def find_references(self, name: str) -> str:
        short = name.strip().removesuffix("()").split(".")[-1]
        if not short.isidentifier():
            return f"Error: {name!r} is not a name."
        pattern = re.compile(rf"\b{re.escape(short)}\b")
        hits = []
        for chunk in self.chunks:
            if chunk.kind in ("class", "text") or chunk.name.split(".")[-1] == short:  # skip skeletons, docs and the definition itself
                continue
            line = next((line.strip() for line in chunk.code.splitlines() if pattern.search(line)), None)
            if line is not None:
                hits.append(f"{chunk.file_path}:{chunk.start_line}-{chunk.end_line}  {chunk.kind} {chunk.name}:  {line[:120]}")
        if not hits:
            return f"No uses of {short!r} found."
        more = f"\n... and {len(hits) - MAX_REFERENCES} more" if len(hits) > MAX_REFERENCES else ""
        return f"{len(hits)} uses of {short!r}:\n" + "\n".join(hits[:MAX_REFERENCES]) + more

    def list_directory(self, path: str = "") -> str:
        entries = self.files.list(path)
        if entries is None:
            return f"Error: no such folder: {path}"
        return "\n".join(entries) or "(empty folder)"


@dataclass
class AgentResult:
    plan: Plan
    steps: list[str] = field(default_factory=list)  # one line per tool call, for logs and the eval
    llm_calls: int = 0
    seen_files: set[str] = field(default_factory=set)
    seconds: float = 0.0


def format_steps(result: AgentResult) -> str:
    """What the agent did, shown under its plan, so the user can see how it got there."""
    lines = [f"**Agent:** {len(result.steps)} tool steps, {result.llm_calls} LLM calls, {result.seconds:.0f} s"]
    lines += [f"{n}. `{step}`" for n, step in enumerate(result.steps, 1)]
    return "\n".join(lines)


def run_agent(client: LLMClient, issue: str, tools: AgentTools, max_steps: int = MAX_STEPS) -> AgentResult:
    """Let the LLM explore with tools, then return its plan (checked like a one-shot plan)."""
    start = time.perf_counter()
    # Start where one-shot starts (Day 17): the issue plus the code search found for it, built by
    # the same plan.py functions. If that is enough, the agent answers in one call, like one-shot;
    # it only explores when it isn't. (Day 16, starting from the issue alone: every run used all steps.)
    searched, scores = tools.searcher.search(tools.chunks, issue)
    context = select_context(searched, scores) + select_doc_context(tools.searcher.search_docs(tools.chunks, issue))
    tools.seen_files.update(chunk.file_path for chunk in context)
    one_shot_question = build_messages(issue, context)[1]["content"]
    messages = [{"role": "system", "content": AGENT_PROMPT}, {"role": "user", "content": one_shot_question}]
    steps, calls = [], 0
    for step in range(max_steps):
        message = client.chat_with_tools(messages, TOOL_SPECS)
        calls += 1
        messages.append(message)  # unchanged: it may carry a signature Gemini needs back
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            break
        for call in tool_calls:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = None
            result = tools.run(name, arguments) if isinstance(arguments, dict) else "Error: arguments must be a JSON object."
            steps.append(f"{name}({json.dumps(arguments)[:150]}) -> {result.splitlines()[0][:100] if result else ''}")
            logger.info("agent step %d: %s", len(steps), steps[-1])
            left = max_steps - step - 1
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                             "content": f"{result}\n\n[{left} tool steps left]"})
    else:  # out of steps without an answer: one last call that may not use tools
        messages.append({"role": "user", "content": FINAL_NUDGE})
        message = client.chat_with_tools(messages, TOOL_SPECS, tool_choice="none")
        calls += 1

    try:
        data = parse_plan(message.get("content") or "")
    except LLMError:  # not valid JSON: ask once more, like generate_plan does
        if messages[-1] is not message:  # the answer after FINAL_NUDGE wasn't added to the history yet
            messages.append(message)
        messages.append({"role": "user", "content": "That was not valid JSON. " + FINAL_NUDGE})
        message = client.chat_with_tools(messages, TOOL_SPECS, tool_choice="none")
        calls += 1
        data = parse_plan(message.get("content") or "")
    plan = check_plan(data, tools.chunks, context)
    return AgentResult(plan, steps, calls, set(tools.seen_files), time.perf_counter() - start)
