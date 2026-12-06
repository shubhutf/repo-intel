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

Baseline (plain dense search, `bge-small-en-v1.5`, dev split, 117 issues):

| Level | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| File | 55.6% | 74.4% | 82.9% | 85.5% |
| Function | 22.2% | 34.0% | 42.9% | 55.7% |

Every later change (hybrid search, reranking, the agent) is measured against this. Details in `EXPERIMENTS.md`.

## Status

Under construction. Done: AST chunking, cached embeddings, vector search, eval harness + baseline. Next: hybrid search (BM25 + dense).

## Setup

```bash
uv sync
uv run pytest
```
