"""What share of the files changed by real fixes are not Python? (Decides the multi-language plan.)

Usage:  uv run python eval/file_type_stats.py data/swebench/swe_full_test.parquet
"""

import sys
from collections import Counter
from pathlib import PurePosixPath

from repo_intel.evaluation import load_swebench

instances = load_swebench(sys.argv[1])
extensions = Counter()
issues_with_non_py = 0
files_per_issue = Counter()
new_file_issues = 0

for instance in instances:
    files = instance.gold_files + instance.new_files
    files_per_issue[min(len(files), 4)] += 1
    new_file_issues += bool(instance.new_files)
    exts = [PurePosixPath(f).suffix or "(none)" for f in files]
    extensions.update(exts)
    issues_with_non_py += any(e != ".py" for e in exts)

total = sum(extensions.values())
print(f"{len(instances)} issues, {total} changed files (tests excluded)\n")
print(f"non-.py files: {total - extensions['.py']} of {total} = {100 * (total - extensions['.py']) / total:.1f}%")
print(f"issues touching any non-.py file: {issues_with_non_py} = {100 * issues_with_non_py / len(instances):.1f}%")
print(f"issues that create a new file: {new_file_issues} = {100 * new_file_issues / len(instances):.1f}%\n")
print("files changed per issue:", {("4+" if n == 4 else n): c for n, c in sorted(files_per_issue.items())})
print("extensions:", extensions.most_common(10))
