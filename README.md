# Repo Intel

Given a GitHub issue, find **where** in an unfamiliar codebase the change needs to go: which files, which functions, why, and a step-by-step implementation plan.

## The problem

Developers new to a codebase (open-source contributors, new hires) spend hours tracing which files matter before they can write a single line. AI coding assistants have the same problem: they are only as good as the code context they retrieve.

## How it works (planned)

1. **Retrieval (RAG):** split the repo into one chunk per function/class using Python's `ast`, embed the chunks, and search them against the issue text.
2. **Plan generation:** feed the retrieved code and the issue to an LLM to get a structured plan, then check that every file it mentions really exists.
3. **MCP server:** expose the engine to Claude Code, Cursor and other assistants.
4. **Agent:** let the model follow call chains with tools (`search_code`, `read_file`, `find_references`, `list_directory`).

## Evaluation

Benchmark: SWE-bench Lite (300 real GitHub issues from 12 Python repos, each with the merged fix). Each repo is indexed at the commit *before* the fix, and search sees only the issue text. The metric is recall@k: is the file (or function) the fix changed among the top k results? 117 issues are a dev split for tuning; 183 are a held-out test split.

Dev split, 117 issues (each later change, e.g. reranking or the agent, is measured against these):

| Method | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Dense only (baseline, `bge-small-en-v1.5`) | 55.6% | 74.4% | 82.9% | 85.5% | 22.2% | 34.0% | 42.9% | 55.7% |
| Hybrid: dense + BM25, rank fusion | 53.8% | 79.5% | 84.6% | 88.9% | 20.2% | 42.0% | 48.7% | 58.4% |
| **+ BM25 reads long chunks in windows, example scripts skipped (current)** | **59.0%** | **82.1%** | **85.5%** | **89.7%** | **23.4%** | **42.9%** | **50.3%** | **62.6%** |

The current row is measured through the same code the `repo-intel search` command runs (`src/repo_intel/engine.py`). Details in `EXPERIMENTS.md`.

## Status

Under construction. Done: AST chunking, cached embeddings, vector search, eval harness + baseline, hybrid search (BM25 + dense), BM25 windows for long chunks, skipping example scripts, one shared search pipeline for the CLI and the eval, incremental re-indexing (only changed files are parsed again: django re-index 22 s -> 0.4 s when nothing changed); cross-encoder reranking tried and rejected (worse and too slow on CPU, see `EXPERIMENTS.md`). Next: plan generation.

## Setup

```bash
uv sync
uv run pytest
```
