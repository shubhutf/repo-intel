"""Do files that changed together in the past fill in the rest of a multi-file fix?

Usage:
  uv run python eval/run_cochange_eval.py multidev                # every variant, to choose one
  uv run python eval/run_cochange_eval.py gsoc --locked fuse-5    # test set: the chosen one only

Needs save_rankings.py and fetch_history.py run first. The seeds are the top S code files of the
search; their partners come from the commits before the fix only (repo_intel.cochange).

Variants (S = number of seeds):
  base       production: top k code files + 3 docs files
  extra-S    production + a third short list: the 3 best partners not shown yet
  slots-S    same number of files as production: the last 3 of the k code files (k=3: 1, k=5: 2)
             give way to the best partners not shown yet
  docs-S     same number of files: docs files that are partners of a seed move to the front of the docs list
  fuse-S     same number of files: the partner ranking is a third vote in Reciprocal Rank Fusion
Controls, because showing more files always finds more:
  more-code  production + the next 3 code files of the search
  more-docs  production + the next 3 docs files of the search
"""

import argparse
import json
from functools import cache

import numpy as np
from fetch_history import history_dir
from run_eval import RESULTS_DIR
from save_rankings import rankings_file

from repo_intel.cochange import partners, read_history
from repo_intel.evaluation import bootstrap_ci, mcnemar_exact
from repo_intel.search import DOC_FILES_SHOWN

KS = (3, 5, 10)
SEEDS = (1, 3, 5)
EXTRA = 3
SLOTS = {3: 1, 5: 2, 10: 3}
RRF_K = 60


def fuse(ranking: list[str], partner_rank: dict[str, int], seeds: int) -> list[str]:
    """RRF of the search order and the partner order. The seeds stay first: they can't vote for themselves."""
    def score(item):
        rank, file = item
        return 1 / (RRF_K + rank) + (1 / (RRF_K + partner_rank[file]) if file in partner_rank else 0)
    rest = list(enumerate(ranking[seeds:], seeds + 1))
    return ranking[:seeds] + [file for _, file in sorted(rest, key=score, reverse=True)]


def shown_files(row: dict, history: list[list[str]], k: int) -> dict[str, set[str]]:
    """Variant name -> the files a user would see."""
    code, docs = row["code"], row["docs"]
    known = set(code) | set(docs)  # only files that exist at the base commit and that we index
    base = code[:k] + docs[:DOC_FILES_SHOWN]
    shown = {"base": base, "more-code": base + code[k:k + EXTRA],
             "more-docs": base + docs[DOC_FILES_SHOWN:DOC_FILES_SHOWN + EXTRA]}
    for s in SEEDS:
        scores = {f: v for f, v in partners(history, code[:s]).items() if f in known}
        order = sorted(scores, key=scores.get, reverse=True)
        rank = {f: n for n, f in enumerate(order, 1)}
        shown[f"extra-{s}"] = base + [f for f in order if f not in base][:EXTRA]
        kept = code[:k - SLOTS[k]] + docs[:DOC_FILES_SHOWN]
        shown[f"slots-{s}"] = kept + [f for f in order if f not in kept][:SLOTS[k]]
        shown[f"docs-{s}"] = code[:k] + sorted(docs, key=lambda f: -scores.get(f, 0))[:DOC_FILES_SHOWN]
        shown[f"fuse-{s}"] = fuse(code, rank, s)[:k] + fuse(docs, rank, 0)[:DOC_FILES_SHOWN]
    return {name: set(files) for name, files in shown.items()}


def report_locked(rows: list[dict], recall: dict, name: str, split: str):
    """The locked variant against production, for all fixes and by kind, with paired intervals.
    Also saves one line per instance to eval/results/cochange-<name>_<split>.jsonl."""
    kinds = {
        "all fixes": [True] * len(rows),
        "multi-file": [len(r["gold_files"]) > 1 for r in rows],
        "single-file": [len(r["gold_files"]) == 1 for r in rows],
        **{repo: [r["repo"] == repo for r in rows] for repo in sorted({r["repo"] for r in rows})},
    }
    for kind, mask in kinds.items():
        if not any(mask):
            continue
        print(f"{kind} ({sum(mask)})")
        for k in KS:
            base, new = np.array(recall[k, "base"])[mask], np.array(recall[k, name])[mask]
            won, lost = int((new > base).sum()), int((new < base).sum())
            mean, low, high = bootstrap_ci(list(new), list(base))
            print(f"  top {k:<3} mean recall {base.mean():.1%} -> {new.mean():.1%}  {mean:+.1%} [{low:+.1%}, {high:+.1%}]"
                  f"  all found {np.mean(base == 1):.1%} -> {np.mean(new == 1):.1%}"
                  f"  won/lost {won}/{lost}, p = {mcnemar_exact(won, lost):.3f}")
    with (RESULTS_DIR / f"cochange-{name}_{split}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for i, row in enumerate(rows):
            out.write(json.dumps({"instance_id": row["instance_id"], "repo": row["repo"],
                                  "recall": {k: recall[k, name][i] for k in KS},
                                  "base_recall": {k: recall[k, "base"][i] for k in KS}}) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("--locked", help="report this variant only, against production (for a test set)")
    args = parser.parse_args()
    split = args.split
    if split in ("gsoc", "test") and not args.locked:
        parser.error(f"{split} is for testing only: pass --locked <variant>, chosen beforehand on another split")
    rows = [json.loads(line) for line in rankings_file(split).read_text(encoding="utf-8").splitlines()]

    @cache
    def history(repo, commit):
        return read_history(history_dir(repo), commit)

    recall = {}  # (k, variant) -> one number per instance
    for row in rows:
        gold = set(row["gold_files"])
        for k in KS:
            for name, shown in shown_files(row, history(row["repo"], row["base_commit"]), k).items():
                recall.setdefault((k, name), []).append(len(gold & shown) / len(gold))

    if args.locked:
        report_locked(rows, recall, args.locked, split)
        return
    print(f"{split}: {len(rows)} fixes. won/lost = fixes where the variant finds more/fewer right files than base\n")
    for k in KS:
        base = np.array(recall[k, "base"])
        print(f"top {k:<10} {'all found':>10} {'at least 1':>11} {'mean recall':>12} {'won/lost':>10}")
        for name in [n for kk, n in recall if kk == k]:
            r = np.array(recall[k, name])
            print(f"  {name:<12} {np.mean(r == 1):>10.1%} {np.mean(r > 0):>11.1%} {r.mean():>12.1%} "
                  f"{(r > base).sum():>6}/{(r < base).sum()}")
        print()


if __name__ == "__main__":
    main()
