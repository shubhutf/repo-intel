# Finding where to fix a bug: what worked, what didn't, and how I measured it

*Numbers are from the dev split (117 SWE-bench Lite issues) unless marked "test" or "mined set"; every number links back to an entry in [EXPERIMENTS.md](../EXPERIMENTS.md).*

## The problem

Before you can fix a bug in someone else's codebase, you have to find where the fix goes. On a big project like django (869 source files) that can take hours. AI coding assistants have the same problem: they are only as good as the code you put in front of them.

Repo Intel takes a GitHub issue and answers: which files, which functions, why, and in what steps. I wanted to know how well that can work on a laptop CPU with ₹0 of compute, and I wanted every claim backed by a number.

## How I measured it

The benchmark is SWE-bench Lite: 300 real GitHub issues from 12 Python projects, each with the merged fix. The files the fix changed are the right answer. Each repo is indexed at the commit *before* the fix (no peeking at the answer), and search sees only the issue text.

I split the 300 issues once, by a hash of their id: 117 for development (I tune on these) and 183 held out for the end (I never looked at them while building). The main metric is recall@k: is the right file among the top k results?

## What worked

**1. Cutting code at function boundaries.** Each function, method and class is one search unit (Python's `ast` module gives exact boundaries). This is why search can point at a function, not just a file.

**2. Hybrid search: meaning + exact words.** An embedding model (`bge-small`, 33M parameters, runs on CPU) matches meaning; BM25 matches exact words like `FILE_UPLOAD_PERMISSIONS`. Alone, BM25 was worse than embeddings everywhere. Combined (Reciprocal Rank Fusion), they found the right file in the top 3 for 79.5% of issues vs 74.4% for embeddings alone.

**3. Reading long functions in windows.** The embedding model reads only 512 tokens. One django issue was missed (rank 53) because the setting it was about sat at token ~2,500 of a 4,260-token file. Splitting long chunks into windows for BM25 fixed that case (rank 33 → 10).

**4. Skipping example scripts.** matplotlib issues contain reproduction code (`plt.figure()`, `ax.plot(...)`), so keyword search loved the repo's `examples/` scripts, which are never the fix (0 of 117 dev fixes). Skipping them: 10 issues better, 0 worse.

Together, against the retriever the SWE-bench paper itself uses (BM25 over whole files):

| Dev, 117 issues | Right file first | In top 3 | In top 10 |
|---|---|---|---|
| Whole-file BM25 (SWE-bench paper's setup) | 40.2% | 56.4% | 70.9% |
| My search | **59.0%** | **82.1%** | **89.7%** |

+18.8 points at top 1 (95% interval +10.3 to +28.2; 28 issues won, 6 lost).

**5. Letting an LLM read the candidates.** Search finds the neighbourhood; an LLM (Gemini Flash Lite, free tier) reads the top candidates and picks. Showing it the best function of each top file: right file first 73.5%. Showing the best *three* functions per file: 82.1%, and the right function first went from 34.8% to 58.0%. The model was not the limit; the evidence I showed it was.

**6. An agent that can look around.** Instead of one LLM call, the LLM gets tools (search again, read a file, find where a name is used, list a folder) and up to 4 steps. On all 117 dev issues:

| | Right file first | Right function first | LLM calls |
|---|---|---|---|
| One-shot plan | 82.1% | 58.0% | 1 |
| Agent | 84.6% | **68.8%** | 4.2 |

The function gain is real: +10.7 points (95% interval +3.6 to +17.9), 15 issues won and 3 lost, p = 0.008. The file gain (+2.6, p = 0.5) could be luck. So the agent is an option (`--agent`), not the default: 4× the cost for a better function pick.

## What didn't work

**Reranking with a cross-encoder.** The textbook next step after retrieval. A small reranker (MiniLM) made 55 of 117 issues worse and 14 better; a bigger one (bge-reranker-base) was worse on 3 of 4 issues and took ~55 s per issue on CPU. Both are trained on web search (question → passage), not issue → code. Rejected, and the negative result is logged.

**Trusting a partial run.** After 81 of 117 issues, the agent looked 5 points better at picking files. After all 117: 2.5 points, within noise. I had already put the 81-issue number in the README. Lesson: a run isn't a result until it's finished.

**My own hallucination check.** It flagged 3 agent plans for naming functions that don't exist. Checked against the real fixes: the fixes *added* those functions. The check couldn't tell "a new method on a real class" from "a made-up name". Now it reports the first as "new" and only the second as made up (agent: 0 made up).

**A benchmark blind spot.** Using the tool for real on today's `requests` (not the benchmark), two `@overload` type stubs took 2 of the top 3 results. In SWE-bench's older code they were 50 of 1.29M chunks; in today's requests, 6.1%. The benchmark could never have shown this. Real use is part of evaluation.

**Fine-tuning the embedder.** I fine-tuned bge-small on 3,735 issues from SWE-bench's training repos (none of the eval repos), on a free Colab GPU in 5 minutes. On its own it got better: right file in the top 3 went from 74% to 82% (won 11, lost 2). Inside my real search, which already mixes in keyword matching, the gain vanished (every difference within noise). The keyword side was already doing what the training taught. I kept the off-the-shelf model and didn't spend the held-out test set on it.

**Following imports and calls.** The fix is often one import or call away from the top results (17 of the 21 dev misses at top 3). But the top files have 50-80 such neighbours, so "linked to the top files" is true of most candidates, right or wrong. Moving linked files up changed 1 issue in 117. I left it out of search; following links one at a time, with the LLM deciding, is the agent's job.

**Putting docs in the same ranking as code.** On real fixes, docs and configs matter (below), so I indexed them. Ranked together with code, they found more doc pages but buried the code: SWE-bench dev, where every answer is code, fell from 82.1% to 62.4% in the top 3 (23 issues worse, 0 better). Django's doc pages explain each feature in plain English, which is exactly how a bug report reads, so they beat the real code file. The fix was to stop making them compete (next section).

**Smaller "gains" that weren't.** With error bars, several gains I had reported earlier (e.g. my search vs embeddings alone at top 1, +3.4 points) turn out to be within noise. With 117 issues, one issue is 0.85 points.

## Engineering that mattered

- **One pipeline.** Early on, the eval and the CLI used different search code, so the number I measured described a tool nobody ran. Now the CLI, the MCP server and the eval all call one `engine.py`.
- **Incremental indexing.** Re-indexing django went from 22 s to 0.4 s when nothing changed (content fingerprints per file).
- **An MCP server**, so Claude Code or Cursor can call `search_code` and `plan_for_issue` directly. The model loads once: a search on `requests` takes 0.1 s instead of ~14 s per CLI run. Big repos are indexed in the background with progress replies, because an assistant won't wait 10 minutes for a tool.

## Held-out test results

The 183 held-out issues, run once with the settings chosen on dev:

| Test, 183 issues | Right file first | In top 3 | In top 10 |
|---|---|---|---|
| Whole-file BM25 (SWE-bench paper's setup) | 30.1% | 48.6% | 67.8% |
| Embeddings only (my baseline) | 46.4% | 67.8% | 85.2% |
| My search | **51.4%** | **77.0%** | **88.0%** |

The gain over the SWE-bench setup holds: +21.3 points at top 1, +28.4 at top 3 (p < 0.001). Everything is 5-8 points lower than on dev at top 1, which is what tuning on dev does to dev numbers. These are the numbers I quote.

| Test, 183 issues | Right file first | Right function first |
|---|---|---|
| Search alone | 51.4% | 25.6% |
| One-shot LLM plan | 78.1% | 52.2% |
| Agent (up to 4 tool steps) | **81.4%** | **62.8%** |

The plan's gain over search is large (+26.8 points for the file, p < 0.001). The agent's gain over the one-shot plan is in the function (+10.6, 31 won and 12 lost, p = 0.005), almost exactly the dev result (+10.7); its file gain (+3.3) could be luck. 0 made-up names in either.

## A second test: 300 real fixes outside SWE-bench

SWE-bench Lite has a blind spot: every fix changes exactly one file, and non-Python changes are stripped out of the answers. Real fixes aren't like that. So I mined my own set: the 100 most recent issues from each of xarray, Mesa and networkx that were closed by exactly one merged PR (since 2024, so newer than SWE-bench and the embedding model). The PR's changed files are the answer, tests and changelogs left out. I only test on this set, never tune on it.

It looks different: 29% of the fixes change several files, 17% of the changed files are not Python (docs pages, CI workflows, configs), and 31 of the 300 change no Python file at all.

| Mined set, 300 issues | In top 3 |
|---|---|
| Whole-file BM25 (SWE-bench paper's setup) | 44.5% |
| My search, all changed files | 69.2% |
| My search, Python files only (269 issues) | **80.3%** |

On Python files, the SWE-bench result holds on new, unseen fixes (80% vs 77% on the SWE-bench test split, and the same ~25-point margin over BM25). But a Python-only index can never find a docs page, and that costs 11 points.

**The fix: two lists, not one.** After mixing docs into the code ranking failed (above), I kept the code ranking exactly as it was and ranked docs and configs separately, among themselves only. The user sees the top code results, then "3 docs and config files that may need a change too". There is no weight between the two lists to tune, so this set stays a clean test.

| Mined set, 300 issues | Right file first | In top 3 | In top 10 |
|---|---|---|---|
| Code only | 54.9% | 69.2% | 76.2% |
| Code + 3-file docs list | **63.8%** | **78.1%** | **85.0%** |

+8.9 points at every k, 30 issues won, 0 lost (p < 0.001). Here "top 3" means the top 3 code files plus the 3-file docs list, which is what a user sees. On SWE-bench dev every number stayed exactly the same, as it should: its answers are all code, and the code list didn't change.

**The LLM plan reads the docs list too.** It gets the best passage of each of the 3 docs files after the code, with one rule: add a doc only if the fix must change it too. Each of the 300 issues planned with and without it:

| Mined set, 300 issues | Without docs | With docs list |
|---|---|---|
| Plan's first file is right | 77.3% | **83.3%** |
| Fixes that change a doc: plan names it | 3 of 62 | **19 of 62** |
| Plans with a made-up name | 6 | 3 |

+6.0 points (95% interval +2.7 to +9.7; 24 won, 6 lost, p = 0.001). The docs didn't distract it from the code: fixes that change only code went from 86.6% to 89.5%. On SWE-bench dev it moved within noise (82.1% → 81.2%, 1 won, 2 lost).

What this set showed that SWE-bench couldn't: **multi-file fixes are the real weak spot.** For single-file fixes the right file is in the top 3 for 79% of issues; for multi-file fixes, recall in the top 3 is 44%, and all of a fix's files are in the top 10 for only 37% of them.

## What's next

- Multi-file fixes: once one file is found, find the others that change with it (e.g. a function and the other functions or docs pages that change with it).
- Measure the agent with the docs list (it already gets it; about 3 days of free LLM quota for 300 issues).

Code, eval and every experiment: https://github.com/shubhutf/repo-intel
