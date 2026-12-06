# Experiments

Every change that could affect retrieval quality gets a row here: what changed, the metric before → after, and notes. The primary metric is file-level recall@k on the eval set (built on Days 4-5). Until then, entries are sanity checks, not results.

## 2026-12-06: Embedding model, first look (sanity check, not an eval)

Setup: pytest's own source (`_pytest`, 78 files, 2,305 chunks), laptop CPU (Ryzen 5 7530U, no GPU). Text embedded per chunk = file path + name + code.

| Model | Dims | Max tokens | Speed | Chunks truncated | Quick queries (file rank) |
|---|---|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | 384 | 512 | 64 ms/chunk (148-159 s total) | 170 (7.4%) | #1 in 4 of 5, #2 in 1 |
| `Alibaba-NLP/gte-modernbert-base` | 768 | 1024 (up to 8192) | **1,700 ms/chunk** (200 chunks in 341 s; stopped) | 42 (1.8%) | not measured (run stopped) |

Token lengths of chunks: median 125, p90 435, max 4,695.

Quick queries (hand-written, 5 total): "skip a test when a condition is true" → `skipping.py` ranked #2 (`doctest.py` #1); the other four ranked #1.

Decision: `bge-small` is the default. gte-modernbert truncates far fewer chunks (1.8% vs 7.4%) but is ~27x slower on this CPU: pytest alone would take ~65 min, and a ~10k-chunk GSoC repo ~5 hours. The full run was stopped after 200 chunks. Revisit only if the Day 6 eval shows truncation is costing recall; cheaper options to try then: gte at 512 tokens, or its int8 ONNX export (150 MB).

## 2026-12-06: Eval dataset

SWE-bench Lite (300 issues, 12 repos), split by hash of instance_id: 117 dev / 183 test (`eval/swebench_lite_split.json`). Heavily skewed: django 114, sympy 77, everything else 3-23.

Full SWE-bench test set (2,294 issues) stats, from the gold patches (test changes excluded):
- Files changed per issue: 1 file 75% (1,723), 2 files 13%, 3 files 5%, 4+ files 7%. Lite keeps only single-file fixes, so recall@k on Lite = "found THE file"; multi-file is harder.
- Fixes that create a new file: 1.7% (impossible to retrieve; excluded from gold, counted separately).
- Non-`.py` changed files: 1 of 3,803. **Not a real answer to the multi-language question**: SWE-bench's gold patches keep Python source only (django fixes nearly always also touch `docs/releases/*.txt`, and none appear). Must be measured on our own mined repos.

## 2026-12-06/07: Repos at base commits (dev split)

All 117 dev instances checked out at their `base_commit`, 12 repos; the gold file exists at the base commit in 117/117 (no broken instances). Downloaded git data: 217 MB total (319 MB with checked-out `.py` files).

Fetch strategy, measured on a slow, flaky connection (~35-365 KB/s):
- Full partial clone (`--filter=blob:none`, whole history without file contents): fine for small repos, but sphinx's single big download kept dying near the end and restarting from zero; astropy's history alone was 41 MB.
- Per-commit fetch (`--depth=1 --filter=blob:none` per base commit, then checkout of `*.py` only): django's 46 commits = 39 MB, sympy's 28 = 36 MB, sphinx's 8 = 7 MB. A drop only loses one small piece.
- One checkout hung silently for 75 min (git has no timeout by default). Fixed with `http.lowSpeedLimit/Time` (abort under 1 KB/s for 60 s) + a 10-min hard timeout per step, both retried. The final run needed 2 retries and no manual intervention.

## 2026-12-06: Vector search, first look (sanity check, not an eval)

Exact NumPy search (dot product + argpartition) over pytest's 2,305 bge-small vectors. Five hand-written bug-report-style queries, file-level ranking (file score = best chunk score):

| Query (shortened) | Likely right file | Rank |
|---|---|---|
| skipped even though skipif condition is false | `skipping.py` | 1 |
| junitxml missing time attribute | `junitxml.py` | 1 (0.80 vs 0.68 for #2) |
| session fixture re-created per module | `fixtures.py` | 1 |
| assertion rewriting doesn't show dict values | `assertion/rewrite.py`, `assertion/util.py` | 1 and 4 |
| UnicodeDecodeError on non-utf-8 conftest.py | `config/__init__.py` | 3, top 5 all within 0.02 |

Timing: search 2 ms, query embedding ~20 ms, but process startup (import torch + load model) ~15-20 s. The MCP server must keep the model loaded between calls.

Notes: the weakest query is the one built around exact identifiers (`UnicodeDecodeError`, `utf-8`, `conftest.py`). Dense embeddings match meaning, not exact tokens; this is what BM25 / hybrid search (Day 7) should fix. Cosine scores sit in a narrow band (0.67-0.83), so they rank results but can't be used as an absolute "is this relevant" threshold.

## Cache check (Day 2)

Re-running with all 2,305 chunks cached took 0.0 s with no model load. After editing one function's docstring in a copy of pytest, exactly 1 chunk was re-embedded (27 s, almost all model startup).
