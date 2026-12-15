"""MCP server: lets AI coding assistants (Claude Code, Cursor, ...) use repo-intel as tools.

Why a server and not the CLI: every CLI run pays ~20 s to import PyTorch and load the model,
then exits and forgets it all. This process is started once by the assistant and stays alive,
so after the first call a search costs only the search. It calls engine.py and plan.py exactly
like the CLI and the eval do: no search logic lives in this file.

Tools (the docstrings below are what the assistant reads to decide when to call them):
  search_code(repo_path, query)     -> ranked files and functions, with line numbers (no LLM)
  plan_for_issue(repo_path, issue)  -> files, functions, reasons and steps (uses the LLM in .env);
                                       agent=True lets the LLM explore with tools first (agent.py)

The assistant starts it and talks to it over stdin/stdout, so nothing may be print()ed here:
stdout carries the protocol messages. Our logs go to stderr.
"""

import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from repo_intel.agent import AgentTools, FolderFiles, format_steps, run_agent
from repo_intel.engine import Searcher, index_repo
from repo_intel.issues import IssueError, read_issue
from repo_intel.llm import LLMClient, LLMError, load_config
from repo_intel.plan import format_plan, generate_plan
from repo_intel.search import format_results

logger = logging.getLogger(__name__)

# A repo's first search embeds every chunk: ~0.1 s each on this laptop's CPU (measured Day 15:
# scrapy, 2,651 chunks in 254 s). Up to this many new chunks (~20 s) the call just waits; more
# (django: 11,000, ~18 min) is longer than an assistant waits for a tool, so it is done in the
# background and the call returns at once. (Day 15: Flask's 450 inline took 46 s: too long.)
INLINE_EMBED_LIMIT = 200
SLICE = 128  # chunks per lock hold in the background: a search on another repo waits at most ~13 s
SAVE_EVERY_SLICES = 16  # write the cache file every ~2,000 chunks: a stopped job loses at most that
SECONDS_PER_CHUNK = 0.1  # estimate until the job has measured its own speed


@dataclass
class IndexJob:
    """Background embedding of one repo, so its progress can be reported on the next calls."""

    total: int
    done: int = 0
    started: float = field(default_factory=time.perf_counter)
    finished: bool = False
    error: str | None = None

    def minutes_left(self) -> float:
        elapsed = time.perf_counter() - self.started
        per_chunk = elapsed / self.done if self.done else SECONDS_PER_CHUNK
        return (self.total - self.done) * per_chunk / 60


class RepoIntel:
    """What makes repeat calls fast: one embedding model and one Searcher (with its BM25 token
    cache), kept for the life of the process. The repo is re-indexed on every call, which is
    cheap (only changed files are parsed again: ~0.4 s for django) and means edits you just made
    are searched too.

    The SDK runs each tool call in its own thread. A lock lets one search run at a time: the
    embedding cache and the token cache are plain dicts, not built for two writers at once."""

    def __init__(self, embedder=None, llm_client: LLMClient | None = None, index_dir: Path | None = None,
                 inline_embed_limit: int = INLINE_EMBED_LIMIT):
        self._embedder = embedder  # tests pass a fake; None = the real model, loaded on first use
        self._searcher: Searcher | None = None
        self._llm_client = llm_client
        self.index_dir = index_dir
        self.inline_embed_limit = inline_embed_limit
        self._jobs: dict[str, IndexJob] = {}  # repo folder -> its background embedding
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """Import PyTorch and load the model now (~20 s), so the first real call doesn't pay for it."""
        start = time.perf_counter()
        with self._lock:
            _ = self._get_searcher().embedder.model  # the property loads the model
        logger.info("model loaded in %.1fs", time.perf_counter() - start)

    def search_code(self, repo_path: str, query: str, k: int = 10) -> str:
        chunks, searched, scores = self._search(repo_path, query)
        with self._lock:
            docs = self._get_searcher().search_docs(chunks, query)
        return format_results(searched, scores, k, docs)

    def plan_for_issue(self, repo_path: str, issue: str, agent: bool = False) -> str:
        try:  # cheap checks first, like the CLI: a bad link fails in a second, not after indexing
            issue_text = read_issue(issue)
            client = self._get_llm_client()
        except (IssueError, LLMError) as error:
            raise ToolError(str(error)) from error
        chunks, searched, scores = self._search(repo_path, issue_text)
        with self._lock:
            docs = self._get_searcher().search_docs(chunks, issue_text)
        try:  # outside the lock: the LLM call is slow but touches none of the shared caches
            if agent:  # its searches take the lock one at a time (LockedSearcher), its LLM calls don't
                tools = AgentTools(FolderFiles(repo_path), chunks, LockedSearcher(self._get_searcher(), self._lock))
                result = run_agent(client, issue_text, tools)
                return format_plan(result.plan, chunks) + "\n\n" + format_steps(result)
            plan = generate_plan(client, issue_text, searched, scores, docs=docs)
        except LLMError as error:
            raise ToolError(f"The LLM call failed: {error}") from error
        return format_plan(plan, chunks)

    def _search(self, repo_path: str, query: str):
        root = Path(repo_path).expanduser()
        if not root.is_dir():
            raise ToolError(f"Not a folder: {repo_path}. Pass the absolute path of a local clone of the repo.")
        key = str(root.resolve())
        start = time.perf_counter()
        self._check_job(key, root.name)  # before the lock, so "still indexing" answers at once
        with self._lock:
            self._check_job(key, root.name)  # again: another call may have started a job while we waited
            chunks = index_repo(root, self.index_dir)
            if not any(c.kind != "text" for c in chunks):  # docs alone: nothing to rank as code
                raise ToolError(f"No Python source files found under {root} (test files are skipped).")
            embedder = self._get_searcher().embedder
            new = [c for c in chunks if not embedder.count_cached([c])]
            if len(new) > self.inline_embed_limit:
                job = self._jobs[key] = IndexJob(total=len(new))
                threading.Thread(target=self._embed_in_background, args=(job, new), daemon=True).start()
                raise ToolError(f"First time searching {root.name}: indexing {len(new):,} functions in the background, "
                                f"about {job.minutes_left():.0f} min. Call again then; each call reports progress.")
            searched, scores = self._get_searcher().search(chunks, query)
        logger.info("searched %d chunks of %s in %.1fs", len(searched), root.name, time.perf_counter() - start)
        return chunks, searched, scores

    def _check_job(self, key: str, name: str) -> None:
        """If this repo is being indexed in the background, say how far along it is."""
        job = self._jobs.get(key)
        if job is None:
            return
        if not job.finished:
            raise ToolError(f"Still indexing {name}: {job.done:,}/{job.total:,} functions "
                            f"({job.done / job.total:.0%}), about {max(job.minutes_left(), 1):.0f} min left.")
        self._jobs.pop(key, None)  # finished: search normally (or retry, if it failed)
        if job.error:
            raise ToolError(f"Indexing {name} failed: {job.error}. Call again to retry.")

    def _embed_in_background(self, job: IndexJob, chunks) -> None:
        """Embed in small slices, taking the lock for one slice at a time, so searches on other
        repos still get a turn. Progress is saved to the cache file every few slices."""
        embedder = self._get_searcher().embedder
        try:
            for n, first in enumerate(range(0, len(chunks), SLICE), 1):
                with self._lock:
                    embedder.embed_chunks(chunks[first:first + SLICE], save=n % SAVE_EVERY_SLICES == 0)
                job.done = min(first + SLICE, len(chunks))
            with self._lock:
                embedder.cache.save()
            logger.info("indexed %d new functions in %.0fs", job.total, time.perf_counter() - job.started)
        except Exception as error:  # reported on the next call instead of dying silently in a thread
            logger.exception("background indexing failed")
            job.error = str(error) or type(error).__name__
        finally:
            job.finished = True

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


class LockedSearcher:
    """The shared Searcher for the agent: each search holds the lock, the slow LLM calls between
    them don't, so other tool calls still get a turn while an agent is thinking."""

    def __init__(self, searcher: Searcher, lock: threading.Lock):
        self.searcher, self.lock = searcher, lock

    def search(self, chunks, query):
        with self.lock:
            return self.searcher.search(chunks, query)

    def search_docs(self, chunks, query):
        with self.lock:
            return self.searcher.search_docs(chunks, query)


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

    repo_path: absolute path of a local clone. The first search of a large, never-seen repo starts
    indexing it in the background and says how long it will take; call again then (later calls
    report progress). After that, searches take seconds.
    query: the issue text, an error message, or a description of the behaviour to find."""
    return state.search_code(repo_path, query, k)


@server.tool(structured_output=False)
def plan_for_issue(repo_path: str, issue: str, agent: bool = False) -> str:
    """Write an implementation plan for a GitHub issue in a local Python repository: which files and
    functions to change, why, and the steps. Searches the repo, then asks an LLM using the best
    matching code. Every file and function the LLM names is checked against the repo; names that
    don't exist are marked WARNING. Takes 10-30 s.

    repo_path: absolute path of a local clone of the repository the issue is about.
    issue: a GitHub issue URL (https://github.com/owner/repo/issues/123) or the issue text itself.
    agent: if true, the LLM first explores the repo with tools (search, read files, find references,
    list folders; up to 4 steps) and the plan lists the steps it took. On a 117-issue benchmark it
    named the right function more often (69% vs 58%), at ~4x the LLM calls; takes ~20-60 s."""
    return state.plan_for_issue(repo_path, issue, agent)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="repo-intel: %(message)s")
    logging.getLogger("repo_intel").setLevel(logging.INFO)
    # Load the model in the background while the assistant connects, so the first call is fast too.
    threading.Thread(target=state.warm_up, daemon=True).start()
    server.run()  # stdio: the assistant writes requests to our stdin and reads replies from our stdout
