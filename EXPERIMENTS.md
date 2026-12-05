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

Cache check: re-running with all 2,305 chunks cached took 0.0 s with no model load. After editing one function's docstring in a copy of pytest, exactly 1 chunk was re-embedded (27 s, almost all model startup).
