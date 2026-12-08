# Repo Intel

Given a GitHub issue, find **where** in an unfamiliar codebase the change needs to go: which files, which functions, why, and a step-by-step implementation plan.

## The problem

Developers new to a codebase (open-source contributors, new hires) spend hours tracing which files matter before they can write a single line. AI coding assistants have the same problem: they are only as good as the code context they retrieve.

## How it works

```mermaid
flowchart LR
    R[Python repo] --> C["AST chunker<br/>one chunk per function / class"]
    C --> I["Index<br/>cached embeddings (bge-small)<br/>+ BM25, re-index changed files only"]
    Q[GitHub issue] --> S
    I --> S["Hybrid search<br/>dense + BM25, rank fusion"]
    S --> P["LLM plan<br/>files, functions, why, steps"]
    P --> V["Check<br/>every name exists in the repo"]
    V --> O["CLI / MCP server"]
    S -.-> A["Agent (experimental)<br/>search, read, references, list"]
    A -.-> V
```

1. **Retrieval (RAG):** split the repo into one chunk per function/class with Python's `ast`, embed the chunks on the CPU (cached, so unchanged code is never embedded twice), and search them against the issue text with dense + BM25 keyword search, fused by rank.
2. **Plan generation:** give the issue and the best code to an LLM and get a structured plan back; every file and function it names is checked against the repo, so made-up names are caught.
3. **MCP server:** the engine as tools (`search_code`, `plan_for_issue`) for Claude Code, Cursor and other assistants (see below).
4. **Agent (experimental, eval only so far):** instead of one LLM call, the model can use tools (`search_code`, `read_file`, `find_references`, `list_directory`) for up to 4 steps to follow the code before answering.

## Evaluation

Benchmark: SWE-bench Lite (300 real GitHub issues from 12 Python repos, each with the merged fix). Each repo is indexed at the commit *before* the fix, and search sees only the issue text. The metric is recall@k: is the file (or function) the fix changed among the top k results? 117 issues are a dev split for tuning; 183 are a held-out test split.

Dev split, 117 issues (each later change, e.g. reranking or the agent, is measured against these):

| Method | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Dense only (baseline, `bge-small-en-v1.5`) | 55.6% | 74.4% | 82.9% | 85.5% | 22.2% | 34.0% | 42.9% | 55.7% |
| Hybrid: dense + BM25, rank fusion | 53.8% | 79.5% | 84.6% | 88.9% | 20.2% | 42.0% | 48.7% | 58.4% |
| **+ BM25 reads long chunks in windows, example scripts skipped (current)** | **59.0%** | **82.1%** | **85.5%** | **89.7%** | **23.4%** | **42.9%** | **50.3%** | **62.6%** |

The current row is measured through the same code the `repo-intel search` command runs (`src/repo_intel/engine.py`). Details in `EXPERIMENTS.md`.

**Plan generation** (dev split, 117 issues, Gemini 3.5 Flash Lite on the free tier). The LLM reads the issue plus code from search's top 10 files and names the files and functions to change. Question: is its first answer right more often than search's first result? Here "right" means the first file (or function) is one the real fix changed; function scores cover the 112 fixes that edit an existing function.

| Method | First file right | First function right | Plans naming a file or function that doesn't exist |
|---|---|---|---|
| Search alone (top result) | 59.0% | 28.6% | - |
| + LLM, shown the best function of each top file | 73.5% | 34.8% | 0.9% |
| **+ LLM, shown the best 3 functions of each top file (current)** | **82.1%** | **58.0%** | **0%** |

Ceiling (the right file / function was among the code shown): 89.7% / 67.0%.

**Agent vs one-shot plan** (in progress: 81 of the 117 dev issues so far, same issues for both; the rest run when the free daily LLM quota resets). The agent starts from the same search results, then may use up to 4 tool steps.

| Method (same 81 issues) | First file right | First function right (76 issues) | LLM calls per issue |
|---|---|---|---|
| One-shot plan | 85.2% | 59.2% | 1 |
| **Agent** | **90.1%** | **75.0%** | 4.1 |

The gain is mostly in the function: the agent opens the file around a candidate and picks the right method. Not final until all 117 are done; details and the step-limit experiments in `EXPERIMENTS.md`.

## Status

Done:
- **Retrieval:** AST chunking, cached embeddings, hybrid search (BM25 + dense, BM25 reads long chunks in windows), example scripts skipped, incremental re-indexing (django: 22 s -> 0.4 s when nothing changed). Cross-encoder reranking was tried and rejected (worse and too slow on CPU).
- **Evaluation:** SWE-bench Lite harness with a fixed dev/test split, file- and function-level recall, baseline recorded first; every change logged in `EXPERIMENTS.md`.
- **Plan generation** with a free LLM (any OpenAI-compatible provider, set in `.env`; see `.env.example`), checked for made-up files and functions (a function the fix would *add* is shown as new, not as an error).
- **MCP server** (`search_code`, `plan_for_issue`) that keeps the model loaded between calls and indexes big repos in the background.
- **Agent** loop with 4 tools, measured against one-shot (above).

Next: finish the agent measurement on all 117 dev issues, decide whether `plan_for_issue` should use it, then report the held-out test split (183 issues, not touched yet) and test on repos outside SWE-bench.

Limits: Python only; all numbers so far are on the dev split, which was used for tuning.

## Setup

```bash
uv sync
uv run pytest
cp .env.example .env   # then put your own LLM API key in .env (a free Gemini key works)
```

## Usage

```bash
# Ranked files and functions for a question (no LLM, no key needed)
uv run repo-intel search path/to/repo "HTTPDigestAuth fails on non-latin credentials"

# A full plan: which files and functions to change, why, and the steps.
# The issue can be a GitHub issue link, a text file, or the text itself.
uv run repo-intel plan path/to/repo https://github.com/psf/requests/issues/6102
```

Example output (a real open issue, on today's `psf/requests`):

```
## Plan

HTTPDigestAuth fails to handle non-latin string/bytes credentials correctly by encoding them into repr strings or using incorrect encodings.

### Where to change

1. **src/requests/auth.py**
   - `HTTPDigestAuth.build_digest_header` (lines 157-266)
   - Why: It computes digest headers using username and password which may be bytes or string and needs proper UTF-8 decoding or handling for non-latin characters.

### Steps
1. Update `HTTPDigestAuth` and `build_digest_header` in `src/requests/auth.py` to correctly handle `bytes` or `str` username and password inputs using UTF-8 decoding/encoding instead of latin1 or repr string representation.
```

Checked by hand: right file and function. `build_digest_header` puts `self.username` into f-strings, so a bytes username becomes `b'...'` in the header, the exact bug in the issue.

## Use it from an AI coding assistant (MCP server)

`repo-intel-mcp` is an [MCP](https://modelcontextprotocol.io) server with two tools, `search_code` and `plan_for_issue`, so assistants such as Claude Code or Cursor can call the engine themselves. It stays running between calls: the model loads once, so after the first call a search on `psf/requests` takes ~0.1 s instead of ~14 s per CLI run.

Add it to the assistant's MCP config (Claude Code: `.mcp.json` in the project you work on; Cursor: `.cursor/mcp.json`), with the path of your repo-intel clone:

```json
{
  "mcpServers": {
    "repo-intel": {
      "command": "uv",
      "args": ["--directory", "/path/to/repo-intel", "run", "repo-intel-mcp"],
      "env": { "HF_HUB_OFFLINE": "1" }
    }
  }
}
```

`--directory` makes the server run from the repo-intel folder, where it finds `.env` and its caches. `HF_HUB_OFFLINE=1` skips a Hugging Face check on every start (remove it for the very first run, which downloads the embedding model). The first search of a repo embeds every function once (~0.1 s each on a laptop CPU). Small repos are done within the call; for a large one (e.g. scrapy, 2,651 functions, ~4 min) the server replies at once that it is indexing in the background, and later calls report progress instead of hanging. To have it ready beforehand: `uv run repo-intel embed /path/to/repo`.

## License

MIT, see `LICENSE`.
