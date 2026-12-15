# Repo Intel

[![CI](https://github.com/shubhutf/repo-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/shubhutf/repo-intel/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/repo-intel-engine)](https://pypi.org/project/repo-intel-engine/)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/shubhutf/repo-intel/blob/main/LICENSE)

Given a GitHub issue, find **where** in an unfamiliar codebase the change needs to go: which files, which functions, why, and a step-by-step implementation plan.

**Results (183 held-out SWE-bench Lite issues):** the right file is in the top 3 for 77% of issues, vs 49% for the SWE-bench paper's BM25 retriever; the LLM plan names the right file first 78% of the time; with tools, the agent picks the right function first 63% of the time (vs 52% without). Read the [technical write-up](https://github.com/shubhutf/repo-intel/blob/main/docs/writeup.md) for what worked, what didn't, and why.

![Demo: search and plan for psf/requests issue 6102](https://raw.githubusercontent.com/shubhutf/repo-intel/main/docs/demo.gif)

*`search` and `plan` on [psf/requests#6102](https://github.com/psf/requests/issues/6102): the right file is first, and the plan points at `build_digest_header`, where the credentials are formatted into the header (lines 221 and 254). Waiting pauses shortened (model loading took ~12 s, the LLM call 2.7 s).*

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
    S -.-> A["Agent (opt-in: --agent)<br/>search, read, references, list"]
    A -.-> V
```

1. **Retrieval (RAG):** split the repo into one chunk per function/class with Python's `ast`, embed the chunks on the CPU (cached, so unchanged code is never embedded twice), and search them against the issue text with dense + BM25 keyword search, fused by rank.
2. **Plan generation:** give the issue and the best code to an LLM and get a structured plan back; every file and function it names is checked against the repo, so made-up names are caught.
3. **MCP server:** the engine as tools (`search_code`, `plan_for_issue`) for Claude Code, Cursor and other assistants (see below).
4. **Agent (opt-in, `--agent` / `agent=true`):** instead of one LLM call, the model can use tools (`search_code`, `read_file`, `find_references`, `list_directory`) for up to 4 steps to follow the code before answering.

## Evaluation

Benchmark: SWE-bench Lite (300 real GitHub issues from 12 Python repos, each with the merged fix). Each repo is indexed at the commit *before* the fix, and search sees only the issue text. The metric is recall@k: is the file (or function) the fix changed among the top k results? 117 issues are a dev split for tuning; 183 are a held-out test split.

Dev split, 117 issues (each later change, e.g. reranking or the agent, is measured against these):

| Method | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Whole-file BM25 (the SWE-bench paper's retrieval setup, reproduced) | 40.2% | 56.4% | 61.5% | 70.9% | - | - | - | - |
| Dense only (baseline, `bge-small-en-v1.5`) | 55.6% | 74.4% | 82.9% | 85.5% | 22.2% | 34.0% | 42.9% | 55.7% |
| Hybrid: dense + BM25, rank fusion | 53.8% | 79.5% | 84.6% | 88.9% | 20.2% | 42.0% | 48.7% | 58.4% |
| **+ BM25 reads long chunks in windows, example scripts skipped (current)** | **59.0%** | **82.1%** | **85.5%** | **89.7%** | **23.4%** | **42.9%** | **50.3%** | **62.6%** |

The current row is measured through the same code the `repo-intel search` command runs (`src/repo_intel/engine.py`). Details in [EXPERIMENTS.md](https://github.com/shubhutf/repo-intel/blob/main/EXPERIMENTS.md).

**Held-out test split, 183 issues** (run once at the end, with the settings chosen on dev; never used for tuning):

| Method | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Whole-file BM25 (SWE-bench paper's setup) | 30.1% | 48.6% | 57.4% | 67.8% | - | - | - | - |
| Dense only (baseline) | 46.4% | 67.8% | 74.9% | 85.2% | 20.2% | 33.8% | 42.1% | 51.9% |
| Hybrid: dense + BM25 | 51.9% | 73.8% | 82.0% | 87.4% | 20.3% | 37.3% | 45.5% | 57.9% |
| **Current search** | **51.4%** | **77.0%** | **83.6%** | **88.0%** | **21.4%** | **39.5%** | **49.6%** | **58.8%** |

The dev gains hold on unseen issues. Current search vs whole-file BM25: **+21.3 points at file R@1 [+13.1, +29.5]** and **+28.4 at R@3 [+20.8, +36.1]** (p < 0.001). Vs the dense baseline: **+9.3 at file R@3 [+4.4, +14.2]**, 20 issues won and 3 lost (p < 0.001); R@1 +4.9 and R@10 +2.7 are within noise. Absolute numbers are lower than on dev (file R@1 51.4% vs 59.0%): the test split is a different mix of issues, and nothing was tuned on it.

How sure are these numbers? With 117 issues, one issue is 0.85 points, so `eval/report.py` gives every number a 95% bootstrap interval and tests each "better" on the same issues (paired). Current search vs the dense baseline: file R@3 **+7.7 points [+1.7, +13.7]**, 11 issues won and 2 lost (exact McNemar p = 0.02); at R@1, R@5 and R@10 the gain is within noise (p ≥ 0.18). Current search vs the SWE-bench-style whole-file BM25: **+18.8 points at file R@1 [+10.3, +28.2]** and +25.6 at R@3 (both p < 0.001).

**Plan generation** (dev split, 117 issues, Gemini 3.5 Flash Lite on the free tier). The LLM reads the issue plus code from search's top 10 files and names the files and functions to change. Question: is its first answer right more often than search's first result? Here "right" means the first file (or function) is one the real fix changed; function scores cover the 112 fixes that edit an existing function.

| Method | First file right | First function right | Plans naming a file or function that doesn't exist |
|---|---|---|---|
| Search alone (top result) | 59.0% | 28.6% | - |
| + LLM, shown the best function of each top file | 73.5% | 34.8% | 0.9% |
| **+ LLM, shown the best 3 functions of each top file (current)** | **82.1%** | **58.0%** | **0%** |

Ceiling (the right file / function was among the code shown): 89.7% / 67.0%.

On the **held-out test split (183 issues)**: search alone 51.4% / 25.6%, **LLM plan 78.1% / 52.2%** (first file / first function right; ceiling 88.0% / 64.4%), 0 plans with made-up names. The LLM's gain over search: **+26.8 points** for the file [+20.2, +33.9], 52 issues won and 3 lost (p < 0.001).

**Agent vs one-shot plan** (all 117 dev issues, same issues for both). The agent starts from the same search results, then may use up to 4 tool steps.

| Method (117 issues) | First file right | First function right (112 issues) | LLM calls per issue |
|---|---|---|---|
| One-shot plan | 82.1% | 58.0% | 1 |
| **Agent** | **84.6%** | **68.8%** | 4.2 |

The real gain is the function: the agent opens the file around a candidate and picks the right method (+10.7 points [+3.6, +17.9]; 15 issues won, 3 lost; paired exact test p = 0.008). The file gain (6 won, 3 lost, p = 0.5) could be luck.

On the **held-out test split (183 issues)** the result holds: first function right **62.8% vs 52.2%** (+10.6 points [+3.9, +17.8], 31 won and 12 lost, p = 0.005); first file right 81.4% vs 78.1% (+3.3, p = 0.26, could be luck). 4.3 LLM calls and a median 14 s per issue; 0 made-up names. Details and the step-limit experiments in `EXPERIMENTS.md`.

### Second eval set: 300 recent fixes from xarray, mesa and networkx

SWE-bench Lite only has single-file fixes and drops non-Python changes. `eval/mine_issues.py` mines closed issues fixed by exactly one merged PR (opened since 2024, issue opened before the PR, tests and changelogs dropped from the answer); 100 per repo, test-only. 29% of these fixes change several files, and 17.4% of the changed files are not `.py` (docs, CI, configs).

| 300 issues, file recall | R@1 | R@3 | R@10 |
|---|---|---|---|
| Whole-file BM25 (SWE-bench paper's setup) | 25.6% | 44.5% | 63.7% |
| **Repo Intel search, all changed files** | **54.9%** | **69.2%** | **76.2%** |
| Repo Intel search, `.py` files only (269 issues) | 63.5% | 80.3% | 88.6% |
| **+ separate list of 3 docs/config files** (k code files + 3 docs) | **63.8%** | **78.1%** | **85.0%** |

On `.py` files the SWE-bench result holds on new, unseen fixes (R@3 80% vs 77%; +24.7 points over the baseline, p < 0.001). Docs and config files are now indexed too, but as their own short list: ranked together with code they pushed the right code file down (SWE-bench dev R@3 82% → 62%). As a separate list they add +8.9 points on this set (30 issues won, 0 lost) and leave the code ranking exactly as it was. Multi-file fixes are still harder (R@3 44% vs 79% for single-file). Details in `EXPERIMENTS.md`.

The LLM plan sees the docs list too (one passage per docs file, after the code). On these 300 fixes its first file is right **83.3% vs 77.3%** without it (+6.0 points [+2.7, +9.7], 24 won and 6 lost, p = 0.001); for fixes that change a docs file it names that file 19 times instead of 3. SWE-bench dev is unchanged within noise (82.1% → 81.2%, 1 won and 2 lost).

## Status

Done:
- **Retrieval:** AST chunking, cached embeddings, hybrid search (BM25 + dense, BM25 reads long chunks in windows), example scripts skipped, incremental re-indexing (django: 22 s -> 0.4 s when nothing changed). Tried, measured and rejected: cross-encoder reranking (worse and too slow on CPU), a fine-tuned embedding model (better alone, no gain inside hybrid search) and import/call-graph re-ranking (no gain); see [EXPERIMENTS.md](https://github.com/shubhutf/repo-intel/blob/main/EXPERIMENTS.md).
- **Evaluation:** SWE-bench Lite harness with a fixed dev/test split, file- and function-level recall, baseline recorded first; a second, mined set of 300 multi-file and non-Python fixes from xarray, mesa and networkx; every change logged in `EXPERIMENTS.md`.
- **Plan generation** with a free LLM (any OpenAI-compatible provider, set in `.env`; see `.env.example`), checked for made-up files and functions (a function the fix would *add* is shown as new, not as an error).
- **MCP server** (`search_code`, `plan_for_issue`) that keeps the model loaded between calls and indexes big repos in the background.
- **GitHub issue bot** (`action.yml`): comments the likely files on each new issue, search only (see below).
- **Agent** loop with 4 tools, measured against one-shot (above), opt-in from the CLI (`--agent`) and the MCP server (`plan_for_issue(..., agent=true)`).

Next: measure the agent with the docs list (it already gets it; ~3 days of free LLM quota for 300 issues).

Limits: code search is Python-only (docs and configs get their own short list); multi-file fixes are found only partly (all files in the top 10 for 37% of them). Dev numbers were used for tuning; quote the test and mined-set numbers.

## Setup

As a tool (Python 3.13):

```bash
pip install repo-intel-engine     # or: uv tool install repo-intel-engine (the command is still `repo-intel`)
repo-intel search path/to/repo "describe the bug"   # no key needed
```

`plan` needs an LLM: set `LLM_API_KEY` and `LLM_MODEL` in the environment or in a `.env` file in the folder you run it from (see `.env.example`; a free Gemini key works). Indexes and embeddings are saved in `~/.cache/repo-intel` (set `REPO_INTEL_CACHE` to change it).

For development (tests, eval):

```bash
uv sync
uv run pytest
cp .env.example .env   # then put your own LLM API key in .env
```

## Usage

```bash
# Ranked files and functions for a question (no LLM, no key needed)
uv run repo-intel search path/to/repo "HTTPDigestAuth fails on non-latin credentials"

# A full plan: which files and functions to change, why, and the steps.
# The issue can be a GitHub issue link, a text file, or the text itself.
uv run repo-intel plan path/to/repo https://github.com/psf/requests/issues/6102

# The same, but the LLM may explore the repo with tools first (better function picks,
# ~4x the LLM calls); the plan ends with the steps it took.
uv run repo-intel plan path/to/repo https://github.com/psf/requests/issues/6102 --agent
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

`repo-intel-mcp` is an [MCP](https://modelcontextprotocol.io) server with two tools, `search_code` and `plan_for_issue` (pass `agent=true` for the agent), so assistants such as Claude Code or Cursor can call the engine themselves. It stays running between calls: the model loads once, so after the first call a search on `psf/requests` takes ~0.1 s instead of ~14 s per CLI run.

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

## GitHub issue bot

When an issue is opened, a GitHub Action can comment the files most likely to need a change, each linked to the best-matching lines. Search only: no LLM, no API key, runs on the free GitHub runner (CPU). Add this to the repo you maintain as `.github/workflows/triage.yml`:

```yaml
name: Issue triage
on:
  issues:
    types: [opened]
permissions:
  contents: read
  issues: write
jobs:
  triage:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: shubhutf/repo-intel@main
```

The first run embeds every function of the repo (a few minutes for a mid-size repo); the embeddings are cached, so later runs only embed what changed. The issue text reaches the shell only through environment variables, so an issue title can't inject commands. Try it locally: `repo-intel triage path/to/repo issue.txt`.

## License

MIT, see `LICENSE`.
