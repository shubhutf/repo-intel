# Repo Intel

Given a GitHub issue, find **where** in an unfamiliar codebase the change needs to go: which files, which functions, why, and a step-by-step implementation plan.

## The problem

Developers new to a codebase (open-source contributors, new hires) spend hours tracing which files matter before they can write a single line. AI coding assistants have the same problem: they are only as good as the code context they retrieve.

## How it works (planned)

1. **Retrieval (RAG):** split the repo into one chunk per function/class using Python's `ast`, embed the chunks, and search them against the issue text.
2. **Plan generation:** feed the retrieved code and the issue to an LLM to get a structured plan, then check that every file it mentions really exists.
3. **Agent:** let the model follow call chains with tools (`search_code`, `read_file`, `find_references`, `list_directory`).
4. **MCP server:** expose the engine to Claude Code, Cursor and other assistants.

## Evaluation

Ground truth comes from closed GitHub issues with linked merged PRs: the files changed in the PR are the correct answer. The metric is file-level recall@k (k = 1, 3, 5, 10) on a held-out test split. See `EXPERIMENTS.md` for results as they come in.

## Status

Under construction. Current layer: AST-aware chunking.

## Setup

```bash
uv sync
uv run pytest
```
