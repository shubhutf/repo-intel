"""Plan generation: issue + retrieved code -> LLM -> a checked implementation plan.

Search finds the evidence (the top files and their best functions); the LLM only
reads that evidence and writes the plan. Then we check the plan against the index:
every file and function the LLM names must really exist, so made-up names are
caught instead of shown to the user as facts.
"""

import json
from dataclasses import dataclass, field

import numpy as np

from repo_intel.chunker import Chunk
from repo_intel.llm import LLMClient, LLMError
from repo_intel.search import rank_files

CONTEXT_FILES = 10  # the top 10 files: where search finds the gold file ~90% of the time (dev)
CHUNKS_PER_FILE = 3  # Day 12 (dev): the real function is shown 38% -> 67% of the time vs 1 per file
MAX_CHUNK_CHARS = 3_000  # ~750 tokens per snippet: 10 snippets + the issue ~10K tokens, 30 ~25K
MAX_ISSUE_CHARS = 8_000

SYSTEM_PROMPT = """You help a developer who is new to a codebase fix a GitHub issue.
You get the issue and code snippets that a search engine found in the repository.
The snippets are the most likely places, but some are unrelated: decide which ones matter.

Rules:
- Only name files and functions that appear in the snippets. Never invent names.
- Order files from most to least likely to need a change. Usually 1-2 files are enough.
- Name functions exactly as in the snippet headers (e.g. "QuerySet.filter").
- Steps must be concrete: say what to change and where, not "handle the edge case".

Reply with JSON only, in this shape:
{
  "summary": "one sentence: what is wrong",
  "files": [
    {"path": "path/from/a/snippet.py", "functions": ["Name.from_snippet"], "reason": "why this needs a change"}
  ],
  "steps": ["step 1", "step 2"]
}"""


@dataclass
class PlannedFile:
    path: str
    functions: list[str]
    reason: str
    exists: bool = True  # is this file in the index?
    unknown_functions: list[str] = field(default_factory=list)  # named by the LLM, can't be in this file
    new_functions: list[str] = field(default_factory=list)  # not in the file yet, but could be added by the fix


@dataclass
class Plan:
    summary: str
    files: list[PlannedFile]
    steps: list[str]
    context: list[Chunk]  # the snippets the LLM was shown

    @property
    def hallucinations(self) -> list[str]:
        """Every file or function the LLM named that doesn't exist."""
        bad = [f.path for f in self.files if not f.exists]
        bad += [f"{f.path}::{name}" for f in self.files for name in f.unknown_functions]
        return bad

    @property
    def new_functions(self) -> list[str]:
        """Functions the plan names that aren't in the code yet: meant to be added, or made up."""
        return [f"{f.path}::{name}" for f in self.files for name in f.new_functions]


def select_context(
    chunks: list[Chunk], scores: np.ndarray, n_files: int = CONTEXT_FILES, per_file: int = CHUNKS_PER_FILE
) -> list[Chunk]:
    """The evidence: the best `per_file` chunks of each of the top n files.

    Grouped by file, files in rank order, each file's chunks best first. One chunk per
    file often shows the right file but the wrong function (the LLM then can't name it).
    """
    top_files = [hit.file_path for hit in rank_files(chunks, scores, n_files)]
    by_file: dict[str, list[int]] = {path: [] for path in top_files}
    for i in np.argsort(-scores, kind="stable"):  # every chunk, best first
        picked = by_file.get(chunks[i].file_path)
        if picked is not None and len(picked) < per_file:
            picked.append(i)
    return [chunks[i] for path in top_files for i in by_file[path]]


def build_messages(issue: str, context: list[Chunk]) -> list[dict]:
    """The conversation we send: the rules, then the issue and the numbered snippets."""
    snippets = []
    for i, chunk in enumerate(context, 1):
        code = chunk.code
        if len(code) > MAX_CHUNK_CHARS:
            code = code[:MAX_CHUNK_CHARS] + "\n# ... (truncated)"
        header = f"[{i}] {chunk.file_path} :: {chunk.name} ({chunk.kind}, lines {chunk.start_line}-{chunk.end_line})"
        snippets.append(f"{header}\n```python\n{code}\n```")
    user = (
        f"## Issue\n{issue[:MAX_ISSUE_CHARS]}\n\n"
        f"## Code snippets found by search\n\n" + "\n\n".join(snippets)
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_plan(reply: str) -> dict:
    """The LLM's reply as a dict. Tolerates a ```json fence around it."""
    text = reply.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMError(f"The LLM did not return valid JSON: {reply[:300]}") from error
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise LLMError(f"The LLM's JSON has no 'files' list: {reply[:300]}")
    return data


def check_plan(data: dict, all_chunks: list[Chunk], context: list[Chunk]) -> Plan:
    """Turn the LLM's JSON into a Plan, marking every name that isn't in the index."""
    names_by_file: dict[str, set[str]] = {}
    for chunk in all_chunks:
        names_by_file.setdefault(chunk.file_path, set()).add(chunk.name)

    files = []
    for entry in data["files"]:
        if not isinstance(entry, dict) or not entry.get("path"):
            continue
        path = str(entry["path"]).strip().removeprefix("./")
        functions = [str(name) for name in entry.get("functions") or []]
        known = names_by_file.get(path)
        unknown, new = [], []
        for name in functions:
            if known is None:
                unknown.append(name)
            elif not _function_exists(name, known):
                (new if _could_be_new(name, known) else unknown).append(name)
        files.append(PlannedFile(path, functions, str(entry.get("reason", "")), known is not None, unknown, new))

    steps = [str(step) for step in data.get("steps") or []]
    return Plan(str(data.get("summary", "")), files, steps, context)


def _function_exists(name: str, known: set[str]) -> bool:
    return any(name_matches(name, k) for k in known)


def _could_be_new(name: str, known: set[str]) -> bool:
    """A missing name can still be a fair answer when the fix *adds* it (Day 18: sympy-12171's
    fix adds MCodePrinter._print_Derivative). Accept "Class.method" if the class is in the file,
    and a plain "helper" in a file that exists. Names alone can't tell "new" from "made up",
    so these are shown to the user as new, to check by hand."""
    owner, dot, _ = name.strip().removesuffix("()").rpartition(".")
    return not dot or _function_exists(owner, known) or any(k.startswith(owner + ".") for k in known)


def name_matches(llm_name: str, chunk_name: str) -> bool:
    """Exact match, or the LLM dropped the class ("filter" for "QuerySet.filter")."""
    name = llm_name.strip().removesuffix("()")
    return chunk_name == name or chunk_name.endswith("." + name)


def format_plan(plan: Plan, chunks: list[Chunk]) -> str:
    """The plan as readable text (Markdown), with line numbers looked up in the index."""
    lines = [f"## Plan\n\n{plan.summary}\n", "### Where to change"]
    if not plan.files:
        lines.append("\nThe LLM found no file to change in the code it was shown. Try `repo-intel search`.")
    for n, planned in enumerate(plan.files, 1):
        lines.append(f"\n{n}. **{planned.path}**" + ("" if planned.exists else "  (WARNING: no such file)"))
        for name in planned.functions:
            found = next((c for c in chunks if c.file_path == planned.path and name_matches(name, c.name)), None)
            if found:
                where = f"lines {found.start_line}-{found.end_line}"
            elif name in planned.new_functions:
                where = "new: not in this file yet"
            else:
                where = "WARNING: not found in this file"
            lines.append(f"   - `{name}` ({where})")
        if planned.reason:
            lines.append(f"   - Why: {planned.reason}")
    if plan.steps:
        lines.append("\n### Steps")
        lines += [f"{n}. {step}" for n, step in enumerate(plan.steps, 1)]
    if plan.hallucinations:
        lines.append("\n**Check by hand:** the LLM named things that don't exist: " + ", ".join(plan.hallucinations))
    if plan.new_functions:
        lines.append("\n**New functions:** the plan adds these (check they are meant to be new, not a wrong name): "
                     + ", ".join(plan.new_functions))
    return "\n".join(lines)


def generate_plan(
    client: LLMClient, issue: str, chunks: list[Chunk], scores: np.ndarray, per_file: int = CHUNKS_PER_FILE
) -> Plan:
    """Search results in, checked plan out."""
    context = select_context(chunks, scores, per_file=per_file)
    messages = build_messages(issue, context)
    try:
        data = parse_plan(client.chat(messages, json_mode=True))
    except LLMError:  # broken JSON (1 in 117 on dev, a second try worked): ask once more
        data = parse_plan(client.chat(messages, json_mode=True))
    return check_plan(data, chunks, context)
