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
MAX_CHUNK_CHARS = 3_000  # ~750 tokens per snippet, so 10 snippets + the issue stay ~10K tokens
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
    unknown_functions: list[str] = field(default_factory=list)  # named by the LLM, not found in the file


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


def select_context(chunks: list[Chunk], scores: np.ndarray, n_files: int = CONTEXT_FILES) -> list[Chunk]:
    """The evidence: the best-scoring chunk of each of the top n files, best first."""
    return [hit.best_chunk for hit in rank_files(chunks, scores, n_files)]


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
        unknown = [name for name in functions if known is None or not _function_exists(name, known)]
        files.append(PlannedFile(path, functions, str(entry.get("reason", "")), known is not None, unknown))

    steps = [str(step) for step in data.get("steps") or []]
    return Plan(str(data.get("summary", "")), files, steps, context)


def _function_exists(name: str, known: set[str]) -> bool:
    """Exact match, or the LLM dropped the class ("filter" for "QuerySet.filter")."""
    name = name.strip().removesuffix("()")
    return name in known or any(k.endswith("." + name) for k in known)


def generate_plan(client: LLMClient, issue: str, chunks: list[Chunk], scores: np.ndarray) -> Plan:
    """Search results in, checked plan out."""
    context = select_context(chunks, scores)
    reply = client.chat(build_messages(issue, context), json_mode=True)
    return check_plan(parse_plan(reply), chunks, context)
