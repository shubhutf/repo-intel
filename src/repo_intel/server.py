"""MCP server: lets AI coding assistants (Claude Code, Cursor, ...) use repo-intel as tools.

Why a server and not the CLI: every CLI run pays ~20 s to import PyTorch and load the model,
then exits and forgets it all. This process is started once by the assistant and stays alive,
so after the first call a search costs only the search. It calls engine.py and plan.py exactly
like the CLI and the eval do: no search logic lives in this file.

Tools (the docstrings below are what the assistant reads to decide when to call them):
  search_code(repo_path, query)     -> ranked files and functions, with line numbers (no LLM)
  plan_for_issue(repo_path, issue)  -> files, functions, reasons and steps (uses the LLM in .env)

The assistant starts it and talks to it over stdin/stdout, so nothing may be print()ed here:
stdout carries the protocol messages. Our logs go to stderr.
"""

import logging
import sys
import threading
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from repo_intel.engine import INDEX_DIR, Searcher, index_repo
from repo_intel.issues import IssueError, read_issue
from repo_intel.llm import LLMClient, LLMError, load_config
from repo_intel.plan import format_plan, generate_plan
from repo_intel.search import rank_chunks, rank_files

logger = logging.getLogger(__name__)


class RepoIntel:
    """What makes repeat calls fast: one embedding model and one Searcher (with its BM25 token
    cache), kept for the life of the process. The repo is re-indexed on every call, which is
    cheap (only changed files are parsed again: ~0.4 s for django) and means edits you just made
    are searched too.

    The SDK runs each tool call in its own thread. A lock lets one search run at a time: the
    embedding cache and the token cache are plain dicts, not built for two writers at once."""

    def __init__(self, embedder=None, llm_client: LLMClient | None = None, index_dir: Path = INDEX_DIR):
        self._embedder = embedder  # tests pass a fake; None = the real model, loaded on first use
        self._searcher: Searcher | None = None
        self._llm_client = llm_client
        self.index_dir = index_dir
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """Import PyTorch and load the model now (~20 s), so the first real call doesn't pay for it."""
        start = time.perf_counter()
        with self._lock:
            self._get_searcher().embedder.model
        logger.info("model loaded in %.1fs", time.perf_counter() - start)

    def search_code(self, repo_path: str, query: str, k: int = 10) -> str:
        chunks, searched, scores = self._search(repo_path, query)
        lines = [f"Top {k} files:"]
        for rank, hit in enumerate(rank_files(searched, scores, k), 1):
            c = hit.best_chunk
            lines.append(f"{rank:>2}. {hit.file_path}  (best match: {c.name}, lines {c.start_line}-{c.end_line})")
        lines.append(f"\nTop {k} functions and classes:")
        for rank, hit in enumerate(rank_chunks(searched, scores, k), 1):
            c = hit.chunk
            lines.append(f"{rank:>2}. {c.file_path}:{c.start_line}-{c.end_line}  {c.kind} {c.name}")
        return "\n".join(lines)

    def plan_for_issue(self, repo_path: str, issue: str) -> str:
        try:  # cheap checks first, like the CLI: a bad link fails in a second, not after indexing
            issue_text = read_issue(issue)
            client = self._get_llm_client()
        except (IssueError, LLMError) as error:
            raise ToolError(str(error)) from error
        chunks, searched, scores = self._search(repo_path, issue_text)
        try:  # outside the lock: the LLM call is slow but touches none of the shared caches
            plan = generate_plan(client, issue_text, searched, scores)
        except LLMError as error:
            raise ToolError(f"The LLM call failed: {error}") from error
        return format_plan(plan, chunks)

    def _search(self, repo_path: str, query: str):
        root = Path(repo_path).expanduser()
        if not root.is_dir():
            raise ToolError(f"Not a folder: {repo_path}. Pass the absolute path of a local clone of the repo.")
        start = time.perf_counter()
        with self._lock:
            chunks = index_repo(root, self.index_dir)
            if not chunks:
                raise ToolError(f"No Python source files found under {root} (test files are skipped).")
            searched, scores = self._get_searcher().search(chunks, query)
        logger.info("searched %d chunks of %s in %.1fs", len(searched), root.name, time.perf_counter() - start)
        return chunks, searched, scores

    def _get_searcher(self) -> Searcher:
        if self._searcher is None:
            if self._embedder is None:
                from repo_intel.embedder import Embedder  # imports PyTorch: slow, so only when needed

                self._embedder = Embedder()
            self._searcher = Searcher(self._embedder)  # the production pipeline, same as the eval
        return self._searcher

    def _get_llm_client(self) -> LLMClient:
        if self._llm_client is None:
            self._llm_client = LLMClient(load_config())  # reads .env: start the server from the repo-intel folder
        return self._llm_client


state = RepoIntel()
server = MCPServer(
    "repo-intel",
    instructions="Finds where in a local Python repo a change for an issue or bug needs to go. "
    "Use search_code to locate relevant files and functions; use plan_for_issue for a full plan.",
)


@server.tool(structured_output=False)
def search_code(repo_path: str, query: str, k: int = 10) -> str:
    """Find the files and functions in a local Python repository most relevant to a bug report,
    issue or question. Returns the top k files and the top k functions/classes, with line numbers.
    Hybrid search (meaning + exact keywords), no LLM, usually a few seconds. Test files are skipped.

    repo_path: absolute path of a local clone. The first search of a large, never-seen repo is slow
    (every function has to be embedded once); later searches reuse that work.
    query: the issue text, an error message, or a description of the behaviour to find."""
    return state.search_code(repo_path, query, k)


@server.tool(structured_output=False)
def plan_for_issue(repo_path: str, issue: str) -> str:
    """Write an implementation plan for a GitHub issue in a local Python repository: which files and
    functions to change, why, and the steps. Searches the repo, then asks an LLM using the best
    matching code. Every file and function the LLM names is checked against the repo; names that
    don't exist are marked WARNING. Takes 10-30 s.

    repo_path: absolute path of a local clone of the repository the issue is about.
    issue: a GitHub issue URL (https://github.com/owner/repo/issues/123) or the issue text itself."""
    return state.plan_for_issue(repo_path, issue)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="repo-intel: %(message)s")
    logging.getLogger("repo_intel").setLevel(logging.INFO)
    # Load the model in the background while the assistant connects, so the first call is fast too.
    threading.Thread(target=state.warm_up, daemon=True).start()
    server.run()  # stdio: the assistant writes requests to our stdin and reads replies from our stdout
