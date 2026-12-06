# Project: Repo Intelligence Engine

## What this is
An AI tool that takes a GitHub issue and figures out WHERE in an unfamiliar codebase the change needs to go: which files, which functions, why, and a step-by-step implementation plan.

## The problem it solves
Developers new to a codebase (open-source contributors, new hires) spend hours or days tracing which files are relevant before they can write a single line. AI coding assistants have the same problem: they're only as good as the code context they retrieve. The owner (Shubham) faced this himself and will use the tool for his own GSoC open-source contributions, so he is user #1.

## Who I am working with
Shubham, a 3rd-year CSE student at BIT Mesra, building this as his main portfolio project for AI/startup internships. He has strong DSA/problem-solving skills (competitive programmer) and is new to GenAI, RAG, agents and MCP.

## How we work (important)
- **Claude writes the code and makes the technical calls. Shubham must understand every line and can override any choice.**
- Technical design choices: Claude evaluates 2-3 options and decides (Shubham's request, 2026-12-05, since he's new to this area). Never decide silently: always state the options, the choice, what was rejected and why, so he can defend it in interviews.
- Product and scope decisions (what to build, which repos to target, priorities) stay with Shubham.
- When a new concept comes up (embeddings, BM25, agent loops, MCP...), explain the basics briefly first, before implementing.
- After each piece of work, always end with an **"In simple words"** section: what was done and why, in plain everyday language with an analogy, no jargon (Shubham's request, 2026-12-06, after Day 4 went over his head). Go slower; one new idea at a time.
- After each piece is built, explain what was done and why: what was chosen, what was rejected, and the tradeoffs. Then ask Shubham 2-3 interview-style follow-up questions ("why not X?", "what breaks if Y?", "how would you change it to do Z?"). Don't move to the next piece until he can answer.
- Occasionally ask Shubham to make a small change himself so the code never feels foreign.
- Keep code simple and readable over clever. He has to defend it in live interviews.

## Stack decisions
- **Language:** Python (backend and target repos for v1).
- **Code parsing:** Python's built-in `ast` module for v1 (exact function/class boundaries, zero dependencies). tree-sitter later if we add multi-language support.
- **Multi-language (decided 2026-12-05):** v1 stays Python-only. During eval mining (Days 4-5), measure what % of files changed in merged PRs are not `.py`, and report recall both on all changed files and on `.py` files only. Then:
  - under ~15% non-`.py`: stay Python-only until after v1 ships.
  - ~15-30%, mostly configs/templates/docs: add a plain-text chunker for those files (~half a day) before v1.
  - over ~30%, or one language dominates (e.g. JS in a GSoC repo): tree-sitter chunker for that language right after v1, measured against the Python-only number.
  - Python stays on `ast` even when tree-sitter is added (already tested; no measured reason to rewrite it).
- **Budget:** ₹0. Use free tiers only (free LLM inference provider, local CPU embeddings, free vector store or plain NumPy, always-free hosting). Verify current free-tier limits before committing to a provider.
- Start simple and scale only when measured need appears (e.g. NumPy brute-force search before a vector DB).

## Build order (strict: don't start the next layer until the current one works and is measured)
1. **RAG: retrieval engine**
   - AST-aware chunking (one chunk per function/method/class; metadata: file_path, name, kind, start_line, end_line, code)
   - Embedding pipeline with caching (don't re-embed unchanged code)
   - Vector search, top-k
   - Later: hybrid search (BM25 + dense), reranking, incremental re-indexing on new commits
2. **GenAI: plan generation**: retrieved code + issue → structured plan (files, functions, reasoning, steps). Validate that every file the LLM mentions actually exists (catch hallucinations).
3. **MCP server**: expose `search_code` and `plan_for_issue` so Claude Code, Cursor, etc. can use the engine. Shubham will use this during GSoC. (Moved before the agent on 2026-12-05 so a usable v1 exists by ~Christmas.)
4. **AI agent**: upgrade from one-shot retrieval to an agent loop with tools (`search_code`, `read_file`, `find_references`, `list_directory`) so it can follow call chains. Must be compared against one-shot RAG on the same eval set.
5. Later features (only after v1 is shipped): PR reviewer with repo-specific convention memory (GitHub App), dependency breaking-change assistant.

## Evaluation (this is what makes the project defensible)
- Ground truth: mine closed GitHub issues that have linked merged PRs. The files changed in the merged PR = the correct answer.
- Dataset (decided 2026-12-06): **SWE-bench Lite** is the main benchmark (300 issues, 12 Python repos, base commits + gold patches; single-file fixes only). Fixed split in `eval/swebench_lite_split.json`: 117 dev / 183 test, by hash of instance_id. Index each repo at the instance's `base_commit` (no leakage); query = `problem_statement` only (never `hints_text`). Report recall per repo too (django is 114/300).
- Second set: mine issues from Shubham's GSoC target repos (multi-file fixes, non-`.py` files kept). SWE-bench strips non-Python changes from its gold patches (1 `.cfg` in 3,803 files), so it can't answer the multi-language question; the custom set must.
- Use 3-5 real Python repos, including repos from the GSoC orgs Shubham targets.
- Keep a held-out test split. Never tune on it.
- Primary metric: file-level recall@k (k = 1, 3, 5, 10).
- Record a baseline first (naive dense retrieval). Every later change (hybrid search, reranking, agent) must be measured against it. The resume line is a real before/after number.
- Keep an experiment log (`EXPERIMENTS.md`): date, change, metric before → after, notes.

## Timeline
- Usable v1 (RAG + plan generation + MCP server) by mid-January 2027, when Shubham starts GSoC contributions.
- Rough plan (~22 working days, ~5 sessions/week): Days 2-10 RAG (embeddings, vector search, eval dataset, baseline, hybrid, reranking, incremental indexing), Days 11-13 plan generation, Days 14-15 MCP server (v1, ~Christmas), Days 16-19 agent, Days 20-22 polish & ship (~Jan 8-10). Days 4-5 (eval mining) are the biggest schedule risk.

## Daily progress tracker (Notion)
- Page: "Repo Intel — Project Tracker" → inline database "Daily Log"
- Data source: collection://42dfa392-f29e-812a-bb12-000bb1faea8e
- Columns: Day (title, e.g. "Day 3 — Embeddings"), Date, Phase (Setup/RAG/GenAI/Agent/MCP/Polish & Ship), Planned, Completed, % Done (0-1), Concepts Learned (multi-select; add new options as concepts come up), Blockers / Notes, Status (Crushed it/Good/Partial/Missed)
- At the START of a session: create today's row (if missing) and fill in Planned.
- When Shubham says "wrap up" or the session ends: fill in Completed, % Done, Concepts Learned, Blockers/Notes and Status. Be honest with % Done; the tracker is for real motivation, not inflated numbers. Put a one-line summary of each new concept in the row's page body.

## Rules
- No feature gets added just to tick a buzzword. Every layer ships with a measured number.
- Commit often with clear messages. The commit history is part of the portfolio.
- Keep the README current: problem, demo, architecture, eval results.
