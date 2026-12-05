"""Write the fixed dev/test split of SWE-bench Lite to eval/swebench_lite_split.json.

Run once:  uv run python eval/make_split.py data/swebench/swe_lite_test.parquet
The JSON is committed, so the split is fixed and visible in the repo history.
Tune on "dev" only. "test" is reported once per finished experiment, never used to tune.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from repo_intel.evaluation import load_swebench, split_of

instances = load_swebench(sys.argv[1])
split = defaultdict(list)
for instance in instances:
    split[split_of(instance.instance_id)].append(instance.instance_id)

out = Path(__file__).parent / "swebench_lite_split.json"
out.write_text(json.dumps({name: sorted(ids) for name, ids in sorted(split.items())}, indent=2) + "\n")

print(f"{len(instances)} instances -> dev {len(split['dev'])}, test {len(split['test'])}  (written to {out.name})")
by_repo = defaultdict(Counter)
for instance in instances:
    by_repo[instance.repo][split_of(instance.instance_id)] += 1
for repo, counts in sorted(by_repo.items(), key=lambda kv: -sum(kv[1].values())):
    print(f"  {repo:<28} dev {counts['dev']:>3}  test {counts['test']:>3}")
