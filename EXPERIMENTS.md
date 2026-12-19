# Experiments

Every change that could affect retrieval quality gets a row here: what changed, the metric before → after, and notes. The primary metric is file-level recall@k on the eval set (built on Days 4-5). Until then, entries are sanity checks, not results.

## 2026-12-19: Co-change: files that changed together in past commits: rejected on the test set

Idea: search finds the file whose words match the issue; its partners may share no words with it, but the repo's history shows they change together. `src/repo_intel/cochange.py` reads the commits before the fix (one change = one commit on the main line; changes of over 30 files ignored) and scores each file by the share of the seeds' past changes that touched it too, small changes counting more.

**Locked before the test run** (chosen on multidev + SWE-bench dev): `fuse-5`. The seeds are the top 5 code files, which never move; the partner ranking is a third vote in Reciprocal Rank Fusion for the code files below them and for the docs list. The number of files shown stays the same.

Pass rule, also fixed before the run, on the 300 gsoc fixes: mean file recall@10 goes up with a 95% interval above 0, and the single-file fixes do not get significantly worse. Otherwise it is not added to the tool.

**Result: it failed the rule, so it is not in the tool.** Mean file recall, production → co-change (k code files + 3 docs files):

| Set | Top 3 | Top 10 | Won / lost at 10 |
|---|---|---|---|
| multidev (180, tuned on) | 46.9% → 48.6% | 63.9% → **68.2%** | 37 / 15, p = 0.003 |
| SWE-bench dev (117, no-harm check) | 82.1% → 82.1% | 89.7% → 92.3% | 4 / 1 |
| **gsoc (300, run once)** | 78.1% → **73.7%** | 85.0% → **81.9%**, −3.1 [−6.3, +0.1] | 16 / 29, p = 0.07 |
| gsoc, single-file fixes (213) | 87.3% → 81.7% | 90.1% → 85.0%, −5.2 [−9.4, −1.4] | 4 / 15, p = 0.02 |
| gsoc, multi-file fixes (87) | 55.4% → 54.3% | 72.4% → 74.4% | 12 / 14 |

Why: the docs list. In a fix that changes only docs, the top code files are not part of the answer, so their partners push the right page out of the 3-file list: the 31 docs-only fixes fell from 64.5% to 22.3% (3 won, 18 lost). The 238 code-only fixes went 90.8% → 91.9% at top 10 (7 won, 4 lost): no harm, but no clear gain either.

What went wrong in the method: the no-harm check could not see this. SWE-bench dev has no docs answers at all, and multidev has only 14 docs-only fixes, all multi-file. A check set must contain the kinds of cases a change can break.

Other variants, on multidev: a separate list of 3 partners loses to just showing 3 more code files at top 3 and 5 (top 3: 56.1% at best against 57.2%); giving partners the last slots is no better than production; seeding from the top file alone hurts (SWE-bench dev top 10: 89.7% → 82.1%). Scoring: share of the seed's changes and cosine were tried too; counting small changes more was best at top 10.

Untested: partners for code files only. The code-only row above hints at what it would do, but the gsoc set has now been looked at for this question, so a fair test needs new fixes.

Leakage: no fix's own pull request appears in the history read for it (checked for all 480 mined fixes). Scripts: `eval/fetch_history.py`, `save_rankings.py`, `run_cochange_eval.py`; results: `eval/results/cochange-fuse-5_{multidev,gsoc}.jsonl`.

## 2026-12-19: A tuning set for multi-file fixes, and its baseline

Why: search usually finds one file of a multi-file fix and misses the others. Ideas against that need a set to tune on: SWE-bench Lite has only single-file fixes, and the gsoc set (87 multi-file fixes) is test-only.

What: `multidev`, 180 real fixes, the 30 most recent from each of dask, geopandas, panel, pydantic, pymc and statsmodels (no repo shared with gsoc or SWE-bench Lite). Same mining rules as gsoc, plus: the fix changes 2-10 existing files, at least 2 of them of a kind the engine indexes. Half the fixes (92) change exactly 2 files.

A first version was rejected before any scoring. Looking through it showed ~15 fixes whose "answer" was a release note our changelog rule misses (e.g. `docs/source/release/versionN.rst`), 22 with fewer than 2 indexable files (mostly pydantic's Rust code), and 13 refactors of over 10 files. The rules above come from that.

Baseline (production search, k code files + the 3-file docs list):

| Multi-file fixes | All files found | At least one found | Mean file recall |
|---|---|---|---|
| multidev (180), top 3 | 18.3% | 78.9% | 46.9% |
| multidev, top 5 | 26.7% | 83.9% | 53.6% |
| multidev, top 10 | **39.4%** | 87.2% | 63.9% |
| gsoc multi-file (87), top 10 | 51.7% | 93.1% | 72.4% |

Not comparable to the SWE-bench numbers (single-file fixes). Reading: search nearly always gets a foot in the door, but in 86 of the 180 fixes the top 10 has some of the files and not all. That is the room for an idea that goes from a found file to its partners; in 23 fixes no right file is found, so there is nothing to start from. Of the 229 files missed at top 10 (of 544), 105 are docs/config files outside the 3 shown, 95 are Python files (59 of them at ranks 11-30), and 29 are of a kind we don't index.

Results: `eval/results/hybrid+bm25win+noex+docslist_multidev.jsonl`.

## 2026-12-15: Plans see the docs list too

Why: since INDEX_VERSION 3 search shows a separate list of 3 docs/config files, but the LLM plan still saw code only, so a fix that changes a doc page always got a code-only plan.

What: after the code snippets, the plan prompt gets a section of its own with the best window of each of the top 3 docs/config files (the same list search shows). The rules say: add such a file only if the fix must change it too, after the code files, with no functions. The agent starts from the same prompt, so it gets the section too; its `find_references` tool now skips docs (a README mentioning a name is not a caller). The hallucination check knows the docs files, so a docs file the LLM was shown is not flagged. Options: one window per docs file (chosen: docs are a hint, and the prompt stays ~same size); three per file like code (rejected: +6 snippets of prose per plan for a list that is right 1 time in 5); file names only (rejected: the LLM can't judge a page it can't read). Nothing tuned: the prompt was written once, before any run.

Run: Gemini 3.5 Flash Lite, one-shot plan (3 chunks per code file), each issue planned with and without the docs section. Mined set (300) run over two days of free quota (the same model both days); no issue failed.

| Mined set, 300 issues | Without docs | With docs list | Won / lost | Paired test |
|---|---|---|---|---|
| LLM's first file is right | 77.3% | **83.3%** | 24 / 6 | +6.0 [+2.7, +9.7], p = 0.001 |
| LLM names a right file | 78.3% | **85.0%** | 24 / 4 | +6.7 [+3.3, +10.0], p < 0.001 |
| First function right (264 that edit code) | 65.5% | 66.7% | 12 / 9 | p = 0.66, no change |
| Plans with a made-up name | 6 | 3 | | |

- The 62 fixes that change a docs/config file: the plan names it 3 → 19 times. The right doc was among the 3 shown 39 times, so the LLM picks it in about half of the cases it can.
- The 31 fixes that change only docs/configs: first file right 3 → 16.
- Fixes that change only code (238): first file right 86.6% → 89.5%; the docs section did not distract the LLM from the code.
- 27 of 300 plans name a docs file; 8 of those name a doc the real fix did not change (a hint to check, not a wrong code answer: docs are listed after code).

SWE-bench dev (117, no docs in any fix), the no-harm check against the Day 12 run: first file right 82.1% → 81.2% (1 won, 2 lost, p = 1.0), first function right 58.0% → 59.8%; 1 plan of 117 names a docs file; 0 made-up names either way. Of the 3 changes, 1 plan came back with no file at all and 1 swapped to another polys file; the snippets were identical, so this is the LLM's run-to-run noise (temperature 0 is not fully repeatable), not the docs.

Not measured: the agent with docs (about 4 LLM calls per issue, so 300 issues are ~3 days of free quota). It uses the same prompt and the same check.

Results: `eval/results/plans_gemini-3.5-flash-lite_3perfile{,+docslist}_{gsoc,dev}.jsonl`; script: `eval/run_plan_eval.py --docs-list` (now also takes the `gsoc` split).

## 2026-12-14: Docs and config files indexed, as a separate list (INDEX_VERSION 3)

Why: on the mined set, 31 of 300 fixes change only docs/CI/config files, which a `.py`-only index can never find (decision in the entry below).

What: a plain-text chunker (`chunk_text_file`): `.md .rst .txt .toml .yml .yaml .cfg .ini` files cut into overlapping windows of ~400 tokens (the same window code BM25 already used), each window its own chunk with exact line numbers. Skipped: changelogs (same rule as the eval's gold answers), files over 300 KB, hidden folders other than `.github`/`.circleci`. Rejected: one chunk per file (the embedding model reads only its first 512 tokens), heading-aware splitting (a parser per format; only worth it if windows fall short). The eval checkouts now download these file kinds too; the old `.py`-only snapshots are kept in `data/cache/snapshots_v2_py_only`.

Try 1, rejected: docs ranked together with code.

| File R@3 | Mined set (300) | SWE-bench dev (117) |
|---|---|---|
| Production (code only) | 69.2% | 82.1% |
| Docs ranked with code | 72.6% (+3.4, won 24 / lost 11) | **62.4% (−19.7, won 0 / lost 23, p < 0.001)** |

On the mined set, docs-only fixes went from 0% to 58% R@3, but code-only fixes fell 83.1% → 78.2%. On SWE-bench, where every answer is code, docs were pure decoys: django's 30,000 doc windows explain each feature in plain English, the way a bug report does. Function level fell too (dev R@3 −11.6).

Try 2, kept: two lists. `Searcher.search` ranks code exactly as before; `Searcher.search_docs` ranks docs/configs against each other only, and the CLI, the MCP server and the triage bot show its top 3 files after the code results. Nothing to tune (no weight between the two), so the mined set stays untouched by tuning. Eval: a code gold file counts by its rank in the code list, as before; a docs gold file counts if it is in the 3-file docs list (`run_eval.py --docs-list`). So "R@k" here means k code files + 3 docs files, what a user sees.

| Mined set (300), file recall | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| Production (code only) | 54.9% | 69.2% | 71.9% | 76.2% |
| **Code list + 3-file docs list** | **63.8%** | **78.1% [73.8, 82.3]** | **80.8%** | **85.0%** |

Paired: **+8.9 points at every k, won 30 / lost 0, p < 0.001**. `.py`-only recall and function level are identical to production (80.3% R@3, 51.9% function R@3): the code ranking did not change. The docs list holds 56.4% [44.8, 68.1] of the 62 changed docs/config files.

SWE-bench dev (117): **identical on every number** (file R@3 82.1%, function R@3 42.9%; 0 won, 0 lost), as it must be: its answers are all code, and the code list is unchanged.

Not done: plan generation and the agent still see code only (a docs-only fix gets a code plan); docs inside folders like `tests/` stay skipped.

## 2026-12-13: Second eval set: 300 real fixes from xarray, mesa and networkx

Why: SWE-bench Lite only has single-file fixes and strips every non-Python change, so it can't say whether the engine works on multi-file fixes or how much it loses by indexing only `.py` files. `eval/mine_issues.py` mines closed issues whose fix was one merged PR (GitHub's own issue-PR link, `closingIssuesReferences`): PRs opened since 2024 (after SWE-bench and the embedding model's training data), exactly one closing issue, issue opened before the PR, index at the merge commit's first parent, gold = that commit → merge diff without tests and changelogs. The 100 most recent per repo; repos: pydata/xarray, mesa/mesa (both GSoC/NumFOCUS orgs with a merged PR of mine), networkx/networkx. **Test-only: nothing is tuned on it.** Skipped while mining: 4 issues closed by several PRs, 3 issues opened after their PR, 6 PRs with no source change. The exact 300 issues are saved in `eval/gsoc_issues.parquet` (re-mining later would pick newer PRs).

What the set looks like: 501 changed files; **17.4% are not `.py`** (`.md` 24, `.rst` 23, `.yml`/`.yaml` 18, `.toml` 14, ...), **20.7% of issues** touch a non-`.py` file, **31 issues (10%) touch no `.py` file at all** (docs pages, CI workflows, configs), **29% are multi-file** (SWE-bench Lite: 0%). 79 changelog edits dropped.

| Same 300 issues, file recall | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| Whole-file BM25, all .py (SWE-bench paper style) | 25.6% | 44.5% | 54.4% | 63.7% |
| **Production (hybrid + BM25 windows + skip examples)** | **54.9% [49.8, 60.1]** | **69.2% [64.5, 73.9]** | 71.9% | 76.2% |
| Production, `.py` gold files only (269 issues) | 63.5% | **80.3% [76.1, 84.5]** | 83.5% | 88.6% |

Paired, production vs whole-file BM25: R@3 **+24.7 [+19.8, +29.6], won 74 / lost 4, p < 0.001**; R@1 +29.4. Function level (261 issues with an existing gold function): R@3 51.9%, R@10 71.0%.

Per repo, R@3: mesa 85.5%, networkx 70.3%, xarray 51.8% (xarray has most of the docs/CI-only fixes and the most multi-file ones). Single-file fixes R@3 79.3%; multi-file 44.4% (all gold files in the top 10 for only 36.8% of them).

Reading:
1. The SWE-bench result generalises: on `.py` files of recent, unseen fixes, R@3 is 80.3% (SWE-bench test: 77%) and the margin over the paper's baseline is the same size (+25 vs +28 points).
2. **Not indexing non-`.py` files costs ~11 points of R@3** (80.3% → 69.2%). With a `.py`-only index, all-files recall can never pass 85.1%.
3. Multi-file fixes are the real weak spot: finding one file is usually fine, finding all of them is not.

Decision (multi-language rule set on 2026-12-05): 17.4% non-`.py`, mostly docs/configs, falls in the 15-30% band: **add a plain-text chunker** for docs and configs, measured on this set against these numbers (and checked on SWE-bench dev to make sure it doesn't add decoys there).

## 2026-12-11: Held-out test split, agent vs one-shot plan

Same settings as dev (4 tool steps, Gemini 3.5 Flash Lite free tier), all 183 test issues, run once over three days of free quota (500 requests/day). No issue skipped: rate-limit (429) and network failures were re-run. One run was killed mid-write and left zero bytes at the end of the results file; the 156 complete records were kept and the resume step now drops broken lines (`done_ids` in `eval/run_eval.py`).

| Same 183 test issues | First file right | First function right (180) | LLM calls per issue | Median time |
|---|---|---|---|---|
| Search alone (top result) | 51.4% | 25.6% | 0 | - |
| One-shot plan | 78.1% [72.1, 83.6] | 52.2% [45.0, 59.4] | 1 | - |
| **Agent** | **81.4% [75.4, 86.9]** | **62.8% [55.6, 69.4]** | 4.33 (793 total) | 13.6 s |

Paired, agent vs one-shot: function **+10.6 [+3.9, +17.8], won 31 / lost 12, p = 0.005**; file +3.3 [-1.6, +8.2], won 13 / lost 7, p = 0.26 (could be luck). Made-up names: 0 plans; plans with new functions: 10; gold file seen by the agent: 176/183.

Reading: the dev result holds on unseen issues, almost to the decimal (dev: function +10.7, p = 0.008; file +2.5, p = 0.5). The agent's value is picking the right function inside the right file, at ~4x the LLM calls. The 134-issue preview (function +11.4) was close this time, but it is still the full run that counts.

## 2026-12-10: Import/call-graph re-ranking: negative result

Idea: some fixes sit one hop away from where the symptom is (an import or a call), e.g. `sympy-12236` (fix at rank 287). `src/repo_intel/graph.py` links files by imports (both directions, relative imports resolved) and by calls to names defined in at most 3 files (`save`, `get` etc. are too ambiguous to follow). Built from the chunks already in the index; 4 unit tests.

Headroom check first (dev, production ranking): the gold file is linked to the top 3 files in 17 of the 21 issues that miss at R@3, including 10 of the 12 that miss at R@10. But the top 3 files have ~50-80 linked files (median: 22 imported, 10 importers, 54 called), so "linked" alone barely separates the fix from the rest.

Options: add linked files to the results (rejected: ~60 decoys per issue); boost linked files' scores by a weight (rejected: a tuned weight on 117 issues overfits); **re-order only** (tried): the top S files stay, and inside search ranks S+1..N linked files move ahead of unlinked ones. The graph never adds a file the search didn't already rank. `eval/run_graph_eval.py` runs production search once per issue (reproduces the production run exactly, 117/117) and scores 5 settings.

| Dev, 117 issues | File R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| Production (no graph) | 59.0% | 82.1% | 85.5% | 89.7% |
| seeds 1, window 10 | 59.0% | 79.5% | 82.1% | 89.7% |
| seeds 3, window 10 | 59.0% | 82.1% | 86.3% | 89.7% |
| seeds 3, window 20 (best) | 59.0% | 82.1% | 86.3% | 90.6% |
| seeds 3, window 30 | 59.0% | 82.1% | 86.3% | 90.6% |

Paired, best setting vs production: R@5 +0.9 [+0.0, +2.6] (1/0), R@10 +0.9 [-2.6, +4.3] (3/2): noise. The gold file moved up in 5 issues and down in 2, mostly by a few places that don't cross a cut-off. With 1 seed it hurts (R@3 -2.6, won 5 / lost 8): the top file's neighbours push the fix down when it was already at rank 2-3.

Reading: the search already returns a graph-local neighbourhood (files near the right one are themselves linked to it), so being linked to the top files is true of most candidates, right or wrong. Decision: **not in the production search**; the test split was not spent. `graph.py` stays for the agent, which can follow one link at a time with the LLM judging relevance (its `find_references` tool already does this by name). Untried: weighting links (a call from the top-ranked function vs any chunk of the file), 2-hop paths, or using the graph only when search confidence is low.

## 2026-12-10: Fine-tuned retriever (bge-small on SWE-bench train): negative result for production

Question: does teaching the embedding model what "issue -> the function its fix changed" looks like beat the off-the-shelf bge-small?

Data (`eval/build_train_pairs.py`): SWE-bench's *train* split, 35 repos, none of them one of the 12 eval repos (the script refuses to run otherwise), at most 150 issues per repo. 3,735 issues, 24,429 gold functions, chunked exactly like the index, up to 7 same-file hard negatives each.

Training (`train/finetune_retriever.py`): MultipleNegativesRankingLoss (in-batch + same-file hard negatives), at most 3 positives per issue, 1 epoch, batch 32, lr 2e-5, 512 tokens, 5% of issues held out. Free Colab T4, 226 steps in 4.5 min (Kaggle's free GPU queue never started the job in over an hour, so it moved to Colab). Held-out loss 1.785 -> 0.829.

Options considered: fine-tune the embedder (chosen: cheapest, the model is small and the whole pipeline keeps working unchanged); fine-tune a cross-encoder reranker (rejected: off-the-shelf rerankers already lost on Day 8, and it would add a second slow model); a bigger base model (rejected: ~27x slower on this CPU, Day 3).

| Dev, 117 issues | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Dense only, bge-small | 55.6% | 74.4% | 82.9% | 85.5% | 22.2% | 34.0% | 42.9% | 55.7% |
| Dense only, fine-tuned | 55.6% | **82.1%** | 82.9% | 88.0% | 22.6% | 39.1% | 45.6% | 56.5% |
| Production, bge-small | 59.0% | 82.1% | 85.5% | 89.7% | 23.4% | 42.9% | 50.3% | 62.6% |
| Production, fine-tuned | 60.7% | 81.2% | 85.5% | 90.6% | 24.9% | 45.2% | 51.6% | 61.9% |

Paired: dense alone, file R@3 **+7.7 [+1.7, +13.7]**, won 11 / lost 2, p = 0.02 (the only interval above zero out of 8 metrics; others noise). Inside production (hybrid + BM25 windows + skip examples) every difference is noise: R@1 +1.7 [-3.4, +6.8] (6/4), R@3 -0.9 [-5.1, +3.4] (3/4), function R@3 +2.3 [-3.3, +8.1].

Reading: fine-tuning makes the dense side better at the same thing BM25 already supplies (getting the right file onto the shortlist), so once the two are fused the gain disappears. Decision: **keep the off-the-shelf bge-small as the default**; the held-out test split was not run (no dev win to confirm), and `--model` stays available for experiments. Cost of trying: ~1 day, ₹0. What might work instead: training on the hybrid pipeline's own misses (hard negatives = BM25's wrong top hits), or more epochs/data; not pursued.

## 2026-12-09: Held-out test split, one-shot plan (Day 19)

Same settings as dev (Gemini 3.5 Flash Lite, 3 chunks per file), 183 issues, run once; Gemini 503s were retried, none failed.

| Test, 183 issues | First file right | First function right (180) |
|---|---|---|
| Search alone (top result) | 51.4% (94) | 25.6% |
| **One-shot plan** | **78.1% (143) [72.1, 83.6]** | **52.2% (94) [45.0, 59.4]** |
| Ceiling (gold shown) | 88.0% | 64.4% |

Plan vs search, paired: file **+26.8 [+20.2, +33.9]**, won 52 / lost 3; function +26.7 [+19.4, +33.9], won 52 / lost 4 (both p < 0.001). Made-up names: 0 plans; no file named: 7 plans. Dev was 82.1% / 58.0%: a few points lower on unseen issues, as with retrieval.

## 2026-12-09: Held-out test split, retrieval (Day 19)

The 183 test issues, untouched until now, run once with the settings chosen on dev (no changes after seeing them). 183/183 base commits fetched, gold file present in all; 459,914 distinct chunks, 44,037 not in the embedding cache (~1 h on the CPU). Same scripts as dev: `run_eval.py` (dense, BM25, hybrid, production), `run_file_bm25.py`, `report.py test`.

| Test, 183 issues | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Whole-file BM25, all .py files | 30.1% | 48.6% | 57.4% | 67.8% | - | - | - | - |
| Whole-file BM25, test files skipped | 35.0% | 51.4% | 60.1% | 73.2% | - | - | - | - |
| Dense only (baseline) | 46.4% | 67.8% | 74.9% | 85.2% | 20.2% | 33.8% | 42.1% | 51.9% |
| BM25 only (chunks) | 45.4% | 62.8% | 69.9% | 78.1% | 19.0% | 32.7% | 37.5% | 46.0% |
| Hybrid | 51.9% | 73.8% | 82.0% | 87.4% | 20.3% | 37.3% | 45.5% | 57.9% |
| **Production** | **51.4%** | **77.0%** | **83.6%** | **88.0%** | **21.4%** | **39.5%** | **49.6%** | **58.8%** |

Paired (production vs ...), 95% interval, wins/losses, exact McNemar p:
- whole-file BM25 (all files): R@1 **+21.3 [+13.1, +29.5]**, 52/13, p < 0.001; R@3 **+28.4 [+20.8, +36.1]**, 57/5.
- dense baseline: R@1 +4.9 [-1.1, +10.9], 20/11, p = 0.15 (noise); **R@3 +9.3 [+4.4, +14.2], 20/3, p < 0.001**; R@5 +8.7, 19/3, p < 0.001; R@10 +2.7, p = 0.30 (noise); function R@5 +7.6, p = 0.03.
- BM25 windows + skip examples on top of hybrid: R@3 +3.2, R@1 -0.5: small, as on dev.

Reading: the pattern from dev holds (the gain is at R@3-R@5, not R@1, and is large vs the SWE-bench baseline). Everything is ~5-8 points lower than dev at R@1, so the dev numbers were somewhat optimistic, as expected from tuning on them. These test numbers are the ones to quote.

## 2026-12-09: Standard baseline: whole-file BM25, as in the SWE-bench paper (Day 19)

Our own baseline (dense, Day 6) only shows what our later changes added. To say what the whole design adds, compare with the retriever the SWE-bench paper uses: each file is one document, ranked by BM25 on the issue text. `eval/run_file_bm25.py` reproduces it (close, not identical: Pyserini's defaults k1 = 0.9, b = 0.4, plain lowercased words, no stemming; every .py file at the base commit, read from git). Options: reuse our chunk-level BM25 (rejected: our tokenizer and chunking are our own ideas, so it isn't the outside baseline); install Pyserini (rejected: needs Java, heavy for a ₹0 laptop setup, and the few differences above are documented instead).

| Dev, 117 issues | File R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| Whole-file BM25, all .py files | 40.2% | 56.4% | 61.5% | 70.9% |
| Whole-file BM25, test files skipped | 42.7% | 59.0% | 65.8% | 71.8% |
| **Ours (production search)** | **59.0%** | **82.1%** | **85.5%** | **89.7%** |

Paired, ours vs whole-file BM25 (all files): R@1 **+18.8 [+10.3, +28.2]**, won 28 / lost 6, p < 0.001; R@3 +25.6 [+17.1, +35.0], won 34 / lost 4. Skipping test files is worth only ~2.5 points of that; the rest is chunking + hybrid ranking. Takes 3 minutes (no model), results in `eval/results/bm25file-*_dev.jsonl`.

## 2026-12-09: Error bars on every result (Day 19)

`eval/report.py` (no model, no LLM; reads the saved results) gives every number a 95% bootstrap interval (10,000 draws of the 117 issues, fixed seed) and tests each comparison on the same issues: the paired difference with its interval, and the exact McNemar p-value (of the issues where two methods disagree, is the split more uneven than coin flips?). Options for "is it real": bootstrap + McNemar (chosen: no assumptions about the shape of the scores, McNemar is the textbook paired test for right/wrong); a t-test (rejected: assumes roughly normal scores, and 0/1 scores aren't); intervals alone (rejected: two overlapping intervals can still hide a real paired gain, since issue difficulty is shared).

What it changes in the story (dev, n = 117):
- One issue = 0.85 points; a single result like file R@1 59.0% is really "somewhere in 49.6-67.5%".
- Production search vs dense baseline: significant only at **file R@3: +7.7 [+1.7, +13.7], won 11 / lost 2, p = 0.02** (function R@3 also +8.9, p = 0.02). R@1 +3.4 (p = 0.50), R@5 +2.6 (p = 0.51), R@10 +4.3 (p = 0.18): within noise. Earlier entries reported these as gains; they are not proven.
- Production search vs BM25 alone: file R@1 +15.4 (p < 0.001), R@5 +12.0 (p < 0.001).
- Agent vs one-shot (3 per file): function **+10.7 [+3.6, +17.9], p = 0.008**; file +2.6 [-2.6, +7.7], p = 0.51.

## 2026-12-09: Agent vs one-shot, all 117 dev issues (Day 18)

The last 36 dev issues ran after the quota reset (5 hit a rate limit, HTTP 429, and were simply re-run; none were skipped). The 81 earlier records were re-labelled with the Day 18 "new vs made up" check (no LLM calls; only `hallucinations`/`new_functions` changed). Same 117 issues for both methods:

| Same 117 dev issues | First file right | First function right (112 fixes edit an existing function) | LLM calls per issue | Median time |
|---|---|---|---|---|
| Search alone (top result) | 59.0% (69) | - | 0 | - |
| One-shot plan (3 chunks per file) | 82.1% (96) | 58.0% (65) | 1 | - |
| **Agent (4 tool steps)** | **84.6% (99)** | **68.8% (77)** | **4.2** (490 total) | 18.8 s |

- **Is it luck?** Only issues where the two methods disagree tell them apart. A paired exact test (McNemar / sign test on those issues): file pick won 6, lost 3 → p = 0.51 (**could be luck**); function pick won 15, lost 3 → p = 0.0075 (**very unlikely to be luck**).
- The 81-issue preview overstated the file gain (90.1% vs 85.2%): on the last 36 issues the agent got 26 and one-shot 27. Lesson: don't report a partial run as a result.
- Per repo (first file right, agent / one-shot): django 39/36 of 46, matplotlib 10/9 of 12, sphinx 7/8 of 8, sympy 22/22 of 28, all others equal.
- File losses: `django-12113`, `sphinx-8435`, `sympy-18698`. Gold file seen by the agent: 113/117. Calls: 12 issues answered at once, 76 used the whole budget.
- Made-up names: agent 0, one-shot 0. Plans with new functions: agent 4.
- Verdict: the agent's real gain is **which function to change**, at ~4× the LLM calls and ~19 s per issue. Dev split only (used for tuning); the held-out test split comes next.

## 2026-12-08: "Made up" vs "new" function names (Day 18)

The Day 17 check counted every function name not in the file as made up, but a fix can *add* a function. Options: let the LLM mark new functions in its JSON (rejected for now: changes the prompt in the middle of the agent measurement); a rule on our side (chosen): a missing `Class.method` whose class is in the file, or a plain name in a file that exists, is reported as **new** ("new: not in this file yet", listed for the user to check); anything else (missing file, missing class) stays **made up**. Weakness: a wrong method name on a real class now reads as "new", since names alone can't tell the two apart.

Re-scored the saved results with no LLM calls (files read at each base commit):

| Saved run | Plans with made-up names (old check) | Made up (new check) | Plans with new functions |
|---|---|---|---|
| Agent, 71 dev issues | 3 | **0** | 3 |
| One-shot, 3 per file (117) | 0 | 0 | 0 |
| One-shot, 1 per file (117) | 1 | 0 | 1 |

Checked against the real fixes: `sympy-12171` adds `_print_Derivative` and `sympy-17022` adds `_print_Identity`, as the agent said; `sympy-21055` adds `refine_arg` where the plans proposed `arg._eval_refine` (another fair design).

Agent run continued: 10 more issues (81 of 117 now), then Gemini's daily quota ran out (36 issues failed on HTTP 429; they run next session). On the same 81: first file right agent 90.1% (73) vs one-shot 85.2% (69); first function right 75.0% (57 of 76) vs 59.2% (45); 4.1 calls per issue.

## 2026-12-08: Agent vs one-shot, first 71 dev issues (Day 17)

Changes before the run, after the Day 16 smoke test: (1) the agent starts from the one-shot context (issue + search's top files, 3 chunks each) so it can answer at once; (2) each tool result ends with "[N tool steps left]"; (3) the prompt says test files are not indexed. Re-run on the same 5 issues: 3/5 right (v1: 4/5), ~7.8 calls per issue (v1: 9), and it still searched for test files 7 times on `django-11039`. The prompt alone did not cut cost, so (4) the step limit went from 8 to 4 (at most 5 calls per issue, 6 if the answer is invalid JSON and must be asked again). Options: a hard step limit (chosen: simple, caps cost for sure); blocking test-file searches inside the tools (rejected: guessing what a "test query" is, and fixes only one kind of wasted step); a token budget (rejected: more code for the same effect).

Run: the first 75 dev issues (today's free-tier quota). 4 failed on Gemini 503 after 5 retries and are not counted (they run again on Day 18 with the other 42). Compared with the one-shot plan (3 chunks per file, Day 12) on the same 71 issues:

| Same 71 dev issues | First file right | First function right (67 fixes edit an existing function) | LLM calls per issue | Median time |
|---|---|---|---|---|
| Search alone (top result) | 60.6% (43) | - | 0 | - |
| One-shot plan | 85.9% (61) | 59.7% (40) | 1 | - |
| **Agent (4 tool steps)** | **90.1% (64)** | **76.1% (51)** | **4.2** (297 total) | 24 s |

- Per issue: file pick gained 4, lost 1 (`django-12113`); function pick gained 13, lost 2. The function gain is the real effect: the agent reads the file around the candidate and picks the right method.
- Calls: 7 issues answered at once (1 call), 46 used the whole budget (5). Gold file seen by the agent: 69/71 (97.2%).
- "Made-up" names: 3 plans (one-shot: 0) name functions that do not exist, e.g. `MCodePrinter._print_Derivative` on `sympy-12171`, where the real fix *adds* that method. The check flags new functions as made up; it should tell "a new function in an existing class/file" apart from a real hallucination. To fix.
- Not final: 71 of 117 issues, dev split (used for tuning). Results: `eval/results/agent_gemini-3.5-flash-lite_dev.jsonl`; the 5-issue re-run: `agent_gemini-3.5-flash-lite_v2smoke_dev.jsonl`.

## 2026-12-08: Agent, first smoke test (Day 16)

Not a result yet (5 issues, chosen mostly where one-shot failed). The agent (`src/repo_intel/agent.py`) gives the LLM four tools (`search_code` through the shared `engine.py` pipeline, `read_file`, `find_references`, `list_directory`) and a loop of at most 8 tool-calling steps, then one forced answer; the final plan goes through the same hallucination check as one-shot. In the eval it reads files at each issue's base commit straight from git (`GitFiles`), no checkout. Gemini's OpenAI-compatible endpoint supports tool calling; its reply carries a `thought_signature` that must be sent back unchanged.

Options considered: a hand-written loop on `llm.py` (chosen: ~100 lines, every step visible and explainable); an agent framework (LangChain/LangGraph, OpenAI Agents SDK; rejected: hides the loop, heavy dependencies).

| Issue | One-shot (3 per file) | Agent | LLM calls | Time |
|---|---|---|---|---|
| django-11039 | right | right (file + function) | 9 | 212 s |
| django-14016 | wrong file | right (`Q._combine`) | 9 | 186 s |
| requests-3362 | wrong file | right (`stream_decode_response_unicode`) | 9 | 37 s |
| pytest-5221 | right file, wrong function | right (`_showfixtures_main`) | 9 | 131 s |
| sympy-12236 | wrong file | wrong file (followed `apart` -> `parallel_poly_from_expr`, ran out of steps) | 9 | 55 s |

Findings to act on before the full run: (1) it never stopped early: every issue used all 9 calls, so the 117 dev issues would cost ~1,050 calls (over 2 days of the 500/day free tier); (2) on django-11039 it spent 5 searches looking for test files, which are deliberately not indexed: the prompt should say so; (3) times are dominated by Gemini latency today (read timeouts and 503s, all retried). Results: `eval/results/agent_gemini-3.5-flash-lite_v1_dev.jsonl`.

## 2026-12-08: Fixes from real use of the MCP server (Day 15)

Both problems were found by using the server for real (Claude Code on today's psf/requests), not by the benchmark.

**1. `@overload` stubs (chunker; `INDEX_VERSION` 1 -> 2).** Type-only `@overload` defs were indexed as functions; on requests #6102 two stubs of `HTTPDigestAuth.__init__` took result slots #1-#2 of the top 3 functions. Measured first, for free (saved chunks + cached vectors, production pipeline with and without stubs):

| | SWE-bench dev (117, code from 2015-2023) | Today's code |
|---|---|---|
| Stubs among chunks | 50 of 1.29M (~0%) | requests 6.1%, Flask 3.8% |
| Stubs in the top-10 chunks | 0 instances | 2 of the top 3 (requests #6102) |
| Gold chunk is a stub | 0 | - |
| File / function R@1, R@3, R@5, R@10 without stubs | identical (2 instances moved 1 rank at ranks 17-29) | - |

Decision: skip stubs in the chunker (the undecorated implementation keeps its chunk). Neutral on the benchmark, helps modern code. Lesson: SWE-bench Lite's older code is blind to problems of modern Python; checking real current repos is part of evaluation.

**2. First search of a big, never-seen repo.** It must embed every function (~0.1 s each here), longer than an assistant waits for a tool. Options: background indexing with progress replies (chosen: works with every client); one long call with progress notifications (rejected: client timeouts differ, some ~1 min); document "run `repo-intel embed` first" (rejected: users hit a frozen tool before reading docs). Over 200 new functions, the call starts a background job and returns at once; later calls report progress; the job takes the lock for 128 functions at a time so other repos can still be searched; a failed job is reported once and retried on the next call.

Measured through MCP over stdio on unseen repos (shallow clones of today's Flask and Scrapy):

| | Time |
|---|---|
| Scrapy (2,651 functions), first call | 7 s: "indexing 2,651 functions in the background, about 3 min" |
| Scrapy, progress calls | 0.0 s each |
| Scrapy, background indexing | 254 s (96 ms per function, not the 65 ms assumed: estimate and limits retuned) |
| Scrapy, search once indexed | 1.6 s (top: `linkextractors/lxmlhtml.py`, `spiders/crawl.py`) |
| requests search while Scrapy indexed (256 per slice) | 12-24 s, so slices cut to 128 |
| Flask (450 functions) embedded within the call | 46 s, so the inline limit was cut from 500 to 200 |

A bug the tests caught: progress calls first waited for the lock (held by the job for one slice); job status is now checked before taking the lock.

## 2026-12-08: MCP server (Day 14)

Not a quality change (same `engine.py` + `plan.py`, so the same results): a long-running process so assistants can call the engine, and so the model is loaded once instead of on every run (the Day 10 finding).

Options considered: the official Python MCP SDK, `mcp` 2.3.0 (chosen: a tool is a plain function with a decorator, the SDK handles the protocol; note v2 renamed `FastMCP` to `MCPServer`); writing the JSON-RPC protocol by hand (rejected: ~300 lines of plumbing, easy to get subtly wrong); a plain HTTP API (rejected: assistants can't call it without custom glue, which is what MCP standardises). Transport: stdio (the assistant starts the server as a child process; nothing leaves the machine).

Design: one `Embedder` + one `Searcher` for the life of the process; the model starts loading in a background thread as soon as the server starts. The repo is re-indexed on every call (incremental, so cheap, and it sees edits made since the last call). One lock around indexing + search (the SDK runs each call in a thread; the caches are plain dicts); the LLM call runs outside it. Expected failures (wrong folder, missing `.env`, bad issue link, LLM down) come back as readable tool errors, not crashes.

Measured on `psf/requests` (22 files, 323 chunks), server spawned exactly as an assistant does (`uv --directory ... run repo-intel-mcp` over stdio, `HF_HUB_OFFLINE=1`):

| | Time |
|---|---|
| CLI `repo-intel search` (every run) | 14.6 s, 14.0 s |
| Server: connect | 2.5 s |
| Server: 1st search (waits for the model, loading since start) | 11.1 s |
| Server: 2nd and 3rd search | **0.1 s** each |
| Server: `plan_for_issue` on requests #6102 | 4.5 s (same file and function as the CLI on Day 13) |

The very first run after installing the SDK took 92 s for the first search (cold disk cache: Windows reading thousands of PyTorch files for the first time, likely slowed by OneDrive/antivirus); the next start took 11 s. Known limit: the first search of a large, never-seen repo has to embed every chunk (django ~10 min on this CPU), longer than an assistant may wait; run `repo-intel embed <repo>` first.

## 2026-12-07: Plan generation on the whole dev split, and 3 chunks per file (Day 12)

All 117 dev issues, Gemini 3.5 Flash Lite, temperature 0, same search as the CLI (hybrid + BM25 windows + examples skipped). The LLM sees the issue and code from search's top 10 files and returns a JSON plan. "First file right" = the plan's first file is one the real fix changed; "first function right" = its first named function is a gold chunk (over the 112 fixes that edit an existing function). Note: this function metric counts *any* gold function at rank 1, so search's own number (28.6%) is higher than the Function R@1 in the retrieval table (23.4%), which averages over all gold functions and counts ties against us.

| Evidence shown to the LLM | First file right | First function right | Made-up names | Gold function shown (ceiling) | Median time |
|---|---|---|---|---|---|
| (search alone, top result) | 59.0% | 28.6% | - | - | - |
| Best chunk of each top-10 file | 73.5% | 34.8% | 0.9% (1 plan) | 38.4% | 10.2 s |
| **Best 3 chunks of each top-10 file** | **82.1%** | **58.0%** | **0%** | 67.0% | 5.5 s |

Measured first, for free: how often a gold function is among the shown chunks, for 1/2/3/4 chunks per file: 38.4% / 59.8% / 67.0% / 69.6% (code in the prompt ~4K / 7K / 10K / 13K tokens). Chose 3: 4 adds 2.6 points for 3K more tokens per call.

Findings:
- 1 chunk per file: in 6 plans the LLM named no file at all ("the snippets don't contain sqf_list..."); in 5 of them the right *file* was shown, but not the right function. The LLM was close to its ceiling (34.8% of 38.4%): the limit was the evidence, not the model.
- 3 chunks per file, same 117 issues: file pick gained 11 and lost 1; function pick gained 30 and lost 4. More code did not confuse the model.
- Head to head at 1 chunk per file: both right 62, LLM fixed search's miss 24, LLM broke search's hit 7.
- Reliability: Gemini returned 503 "overloaded" 77 times (1 per file run) and 41 times (3 per file); all retried successfully. Once (`django-16046`) the reply was cut-off JSON; asking again worked, so `generate_plan` now asks once more on invalid JSON.
- Times: the 3-per-file run was faster (5.5 s vs 10.2 s median) despite longer prompts; both runs were at different times of day, so this is server load, not the setting.

`CHUNKS_PER_FILE = 3` is now the default. Results: `eval/results/plans_gemini-3.5-flash-lite_dev.jsonl` (1 per file, function fields added afterwards from the saved plans) and `plans_gemini-3.5-flash-lite_3perfile_dev.jsonl`.

## 2026-12-07: LLM provider for plan generation (Day 11)

Not a quality result yet: setup for plan generation. One plan request = issue + ~10 retrieved chunks, about 6-10K tokens, so the per-minute token limit matters as much as requests per day.

Free-tier limits, read from the Google AI Studio rate-limit page of our own project (requests/min, tokens/min, requests/day):

| Model | RPM | TPM | RPD |
|---|---|---|---|
| **Gemini 3.5 Flash Lite (chosen)** | 15 | 250K | **500** |
| Gemini 3.1 Flash Lite | 15 | 250K | 500 |
| Gemma 4 31B / 26B (open weights) | 30 | 16K | 14.4K |
| Gemini 3.8 / 3.6 / 3 Flash, 2.5 Flash Lite | 5-10 | 250K | 20 |
| Gemini 3.1 Pro, Gemini 4 models (except Hydrogen: 20/day) | 0 | 0 | 0 |

Options considered: Gemini Flash Lite (chosen: 500/day fits the whole 117-issue dev split in one day, 250K tokens/min so the prompt never needs cutting); Groq gpt-oss-120b (backup: fast, 1K/day, but 8K tokens/min is about one of our prompts per minute and 200K tokens/day is ~25 plans; blogs report an unconfirmed cut to 100/day from 2026-12-14); OpenRouter free models (rejected: 50/day, 1,000/day only after buying $10 of credits). Gemma 4 31B is worth comparing later: same key, ~2 prompts/min, so the dev split takes ~1 h. Caveat: Google may use free-tier prompts to improve its models; fine for public open-source code, not for private code.

Client (`llm.py`): plain HTTP to the OpenAI-compatible endpoint, so the provider is three `.env` settings. Retries 429/5xx/network errors with the server's Retry-After or 1, 2, 4, 8 s backoff; fails at once on other errors. First real call: valid JSON back in 1.5 s.

First plans (`plan.py`, `eval/run_plan_eval.py`), 5 dev issues spread over the split, Gemini 3.5 Flash Lite. The LLM sees the best chunk of each of search's top 10 files. Too few to be a result, only a smoke test:

| | Right |
|---|---|
| Search's #1 file | 4/5 |
| LLM's #1 file | 5/5 (it fixed search's miss on `pytest-5495`: search ranked `rewrite.py` first, the LLM picked `util.py`) |
| Plans naming a file or function that doesn't exist | 0/5 |

2-8 s per plan; one 503 was retried and succeeded. Weakness seen on `pytest-5495`: right file, wrong function (`_diff_text` instead of `_compare_eq_sequence`) and vague steps. The real function wasn't in the context at all (only one chunk per file is shown), so the LLM could not have named it. Next: run the whole dev split, then try showing more than one chunk per file and score function picks too.

## 2026-12-07: Incremental re-indexing (Day 10)

Measured first: every `repo-intel search` re-parsed the whole repo (django: 22-48 s depending on disk cache) before a ~1 s search. Change: `update_index` in `engine.py` saves, per file, a fingerprint of its bytes (sha256) and its chunks (`data/cache/index/`). Next run: same fingerprint -> reuse; new or edited -> parse again; gone -> dropped. Test files are now skipped before parsing instead of after. `INDEX_VERSION` makes indexes saved by older chunking code be ignored.

Options considered for "what changed": content fingerprints (chosen: always correct, sees uncommitted edits, no git needed, same idea as the embedding cache); `git diff` between commits (rejected: misses uncommitted edits, which is exactly when a contributor searches); file modification times (rejected: branch switches rewrite timestamps, and two edits in the same second can be missed).

Django (869 source files, 11,039 chunks), checked against indexing from scratch each time:

| Run | Time | Parsed | Reused | Same as from scratch |
|---|---|---|---|---|
| Old `index_repo` (parse all incl. tests, then filter) | 22.3 s | all | - | - |
| 1. First run (nothing saved) | 6.0 s | 869 | 0 | yes (identical to the old way) |
| 2. No changes | **0.4 s** | 0 | 869 | yes |
| 3. Switched to another dev commit (`django-16873`) | 3.7 s | 59 | 813 | yes |
| 4. Switched back | 3.9 s | 56 | 813 | yes |

Index file: 1.8 MB (gzip level 1: save 0.12 s vs 0.71 s at the default level 9, for a 20% bigger file). Retrieval quality is unchanged by construction (same chunks).

Finding: a full CLI search on django still takes ~27 s, but ~20 s of that is importing PyTorch/sentence-transformers and ~3 s loading the model (index 0.4-0.6 s, embedding cache 0.4 s, search ~2 s). That cost is per process start, so the fix is a long-running process: the MCP server (Days 14-15) loads once and then answers each search in ~2 s.

## 2026-12-07: Index fixes (Day 9): BM25 windows + skip example scripts + one shared pipeline

Measured first: 41,530 of 370k distinct chunks (11.2%) are over 512 tokens, across every kind; the longest are generated sympy `rubi` rule functions (up to 624k tokens). Windows for *dense* search would need ~55k full-length windows (~2-3 h of embedding), so the free option went first: **windows for BM25 only** (`split_into_windows`: whole lines, <= 1,600 chars ~ 400 tokens, 5 lines of overlap; a chunk scores as its best window, so the function-level metric is unchanged). Then **skip `examples/`, `tutorials/`, `galleries/`, `doc(s)/` files unless the issue names the file** (`is_example_file`, `named_in`).

| Method (dev, 117) | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Hybrid (Day 7) | 53.8% | 79.5% | 84.6% | 88.9% | 20.2% | 42.0% | 48.7% | 58.4% |
| + BM25 windows | 56.4% | 80.3% | 83.8% | 88.9% | 22.5% | 42.0% | 50.1% | 61.0% |
| **+ skip examples** | **59.0%** | **82.1%** | **85.5%** | **89.7%** | **23.4%** | **42.9%** | **50.3%** | **62.6%** |

- BM25 windows: the target case is fixed (`django-10914`: BM25 rank 37 -> 4, hybrid 33 -> 10). Net gain is small and mixed per instance (14 better, 13 worse, mostly by a few ranks). Kept: free, mechanism confirmed.
- Skip examples: 10 better, 0 worse; matplotlib file R@1 16.7% -> 58.3%. Kept for now; the "named in the issue" escape never triggers on dev (unit-tested instead). Final keep/drop after checking real PRs from the GSoC target repos, where examples or docs may be part of real fixes.
- **One shared pipeline** (`src/repo_intel/engine.py`): `index_repo` (chunks minus test files) and `Searcher` (skip examples -> dense + BM25 windows -> RRF). The CLI `search` command, `snapshot_chunks.py` and `run_eval.py` all call it; before this the CLI was dense-only and indexed test files, so the measured number described a tool nobody ran. Re-running the eval through `Searcher` reproduces the row above exactly (0/117 rank differences, file and function). **This is the official number.**
- **Dense windows: deferred, ceiling measured first.** 44 of 149 gold chunks are over ~512 tokens (truncated by the embedder), but 30 of those are already in the function top 10 (13 at rank 1). Only 4 of 117 instances have a truncated gold chunk with the file outside the top 10, so the most dense windows could add is ~+3.4 points of file R@10, against ~2-3 h of embedding and ~55k extra windows that can also outrank the gold. Not worth it now; revisit with a longer-context embedding model or the agent.

## 2026-12-07: Cross-encoder reranking (negative result: rejected)

Change: rerank hybrid's top 100 chunks with a cross-encoder (`src/repo_intel/rerank.py`): the model reads issue + chunk together (512 tokens for the pair) and the shortlist is re-sorted by its score; everything below the shortlist keeps hybrid's order. Ceiling first: the gold function is in hybrid's top 20 / 50 / 100 / 200 chunks for 67.9% / 75.1% / 81.5% / 88.6% of instances, so a perfect reranker over the top 100 could lift function R@10 from 58.4% to 81.5%.

| Method (dev) | n | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 | Time per issue (CPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Hybrid (current default)** | 117 | **53.8%** | **79.5%** | **84.6%** | **88.9%** | **20.2%** | **42.0%** | **48.7%** | **58.4%** | ~1 s |
| + `ms-marco-MiniLM-L6-v2` (22M) | 117 | 34.2% | 59.0% | 72.6% | 85.5% | 13.7% | 23.7% | 29.1% | 38.4% | ~9 s |
| + `bge-reranker-base` (278M) | 4 | 0% | 25% | 25% | 50% | 0% | 0% | 0% | 0% | ~55 s |

Decision: **no reranking; hybrid stays the default.** MiniLM made 55 of 117 instances worse (file rank) and 14 better. bge-reranker-base was run on 4 instances only: worse on 3 of 4 (astropy-14995: file 1 -> 26, function 1 -> 100), and at ~55 s per issue the full dev run would take ~1.8 h and an interactive query (MCP) would take about a minute, which rules it out on this laptop regardless of quality. Not run on all 117: the evidence plus the latency made the 1.8 h not worth it.

Why it likely fails: both models are trained on web search (MS MARCO-style question -> passage), not issue -> code; and the 512-token pair limit means a long issue plus a long function are both cut. The reranking code stays (tested, model-agnostic). Candidates to try later through the same interface: an LLM judging the shortlist (Phase 2 reads the top candidates anyway) or a reranker trained on code.

## 2026-12-07: Hybrid search (BM25 + dense, Reciprocal Rank Fusion)

Change: add BM25 keyword search over the same chunks (`src/repo_intel/bm25.py`, written from scratch, standard k1=1.2, b=0.75, not tuned) and fuse it with dense search by Reciprocal Rank Fusion (score = sum of 1/(60 + rank), k=60 from the original paper, not tuned). Tokenizer is code-aware: identifiers are split on `_` and case changes and also kept whole (`FILE_UPLOAD_PERMISSIONS` -> file, upload, permissions, file_upload_permissions). Chunks per instance are now saved once (`eval/snapshot_chunks.py`, 71 MB) so each method runs over all 117 instances in minutes; `run_eval.py --method dense` reproduces the Day 6 baseline exactly (0/117 rank differences). Ties now count against us (`worst_rank`): BM25 gives thousands of chunks a score of exactly 0.

| Method (dev, 117) | File R@1 | R@3 | R@5 | R@10 | Function R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|---|---|---|
| Dense (baseline) | **55.6%** | 74.4% | 82.9% | 85.5% | **22.2%** | 34.0% | 42.9% | 55.7% |
| BM25 only | 43.6% | 66.7% | 73.5% | 82.1% | 16.4% | 31.6% | 38.5% | 46.9% |
| **Hybrid (RRF)** | 53.8% | **79.5%** | **84.6%** | **88.9%** | 20.2% | **42.0%** | **48.7%** | **58.4%** |

Decision: **hybrid becomes the default.** It wins every k >= 3 at both levels (file R@3 +5.1, R@10 +3.4; function R@3 +8.0, R@5 +5.8) and loses a little at R@1 (file -1.8 = 2 instances, function -2.0). With 117 instances one instance is 0.85 points, so the R@1 drop is within noise, the R@3 gain (6 instances) is not. BM25 alone is worse than dense everywhere: it only helps as a second opinion.

Per instance (file rank, dense -> hybrid): 28 better, 23 worse, 66 the same. Rescued into the top 10: pylint-6506 (18 -> 3), pytest-7168 (12 -> 4), sympy-11870 (12 -> 5), django-12453 (11 -> 2), django-13265 (17 -> 6), django-15738 (14 -> 8). Lost from the top 10: matplotlib-25079 (1 -> 12), sympy-21612 (8 -> 15).

Findings:
- **BM25 did not rescue `django-10914`** (dense 53, BM25 37, hybrid 33), although the issue names `FILE_UPLOAD_PERMISSIONS`. The gold file's module chunk is 1,261 words against an average of 70; BM25's length normalization (b) discounts an 18x-average chunk to almost nothing. Giant chunks hurt both methods: splitting them into windows (Day 9) is the fix to measure.
- **matplotlib got worse** (file R@1 58% -> 17%). Its issues include reproduction code (`plt.figure()`, `ax.plot(...)`), and BM25 matches the repo's `examples/` and `tutorials/` scripts, which share those words but are never the fix. Example/tutorial/doc files fill 91 of 1,170 top-10 slots with BM25 vs 51 with dense. Candidate next experiment on dev: don't index `examples/`, `tutorials/`, `doc(s)/` (decided after seeing dev results: that's what the dev split is for, and the rule must be fixed before the test split is touched).

## 2026-12-07: Baseline (dense search) on the dev split: THE number to beat

Setup: `bge-small-en-v1.5` (512 tokens), one chunk per function/method/class skeleton/module, text = path + name + code. Each repo checked out at the instance's `base_commit`; query = `problem_statement` only. Test files not indexed (rule `is_test_file`: under `tests/` or `testing/`, `test_*.py`, `*_test.py`, `conftest.py`, `tests.py`; SWE-bench gold patches never contain test files, 0/117 here). File score = best chunk score. Per-instance results: `eval/results/dense_dev.jsonl` (first produced by `run_baseline.py`, since replaced by `run_eval.py --method dense`, which reproduces it exactly).

| Level | n | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|---|
| File | 117 | 55.6% | 74.4% | 82.9% | 85.5% |
| Function | 112 | 22.2% | 34.0% | 42.9% | 55.7% |

Per repo (file R@1 / R@10): django (46) 54% / 80%, sympy (28) 57% / 82%, matplotlib (12) 58% / 100%, scikit-learn (9) 78% / 89%, sphinx (8) 75% / 100%, the other 7 repos (14 issues) 29% / 86%. Median gold-file rank: 1. Worst: rank 287 of 616 files.

Function level: a gold chunk is the smallest function/method/class containing a line the fix changes (an insertion counts if both neighbouring old lines are inside it; a changed top-level line counts as the file's module chunk). 5 fixes only add new code (no existing chunk is the answer) and are excluded; 29 instances have 2+ gold chunks (recall = fraction found). Validated on a hand-written diff in `tests/test_evaluation.py`.

Observations:
- The gap between levels is the main finding: in 27 of 112 instances the right file is in the top 10 but none of its edited functions are. Search finds the neighbourhood, not the spot.
- Two kinds of bad misses:
  - **Truncation:** `django-10914` (rank 53). The issue names `FILE_UPLOAD_PERMISSIONS` and the fix changes `FILE_UPLOAD_PERMISSIONS = None` in `conf/global_settings.py`. But that file is all settings, so it's one module chunk of ~4,260 tokens, and the setting sits at token ~2,500: past the model's 512-token limit, so the embedding never saw it. Fixes to try: split big module chunks into windows; BM25 (reads the whole chunk, and rewards a rare exact word like this one).
  - **Symptom far from cause:** `sympy-12236` (`apart()` gives a wrong result; fix is in `polys/domains/polynomialring.py`, rank 287 of 616). No shared words with the fix; following call chains (the agent, later) targets this.
- Cost: 141,370 distinct source chunks across the 117 checkouts (~2.5 h of embedding on the laptop CPU); a dry run counted them first. With test files it would have been 263k (~4.7 h). Django's 2022 `black` reformat changed almost every chunk's text, so one checkout re-embedded 4,908 chunks.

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
