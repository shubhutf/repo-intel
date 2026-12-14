import pytest

from repo_intel.chunker import chunk_source
from repo_intel.evaluation import (
    bootstrap_ci,
    changed_positions,
    gold_chunks,
    mcnemar_exact,
    parse_changed_files,
    recall_at_k,
    split_of,
)

PATCH = """\
diff --git a/src/app/views.py b/src/app/views.py
index 1111111..2222222 100644
--- a/src/app/views.py
+++ b/src/app/views.py
@@ -1,3 +1,3 @@
-old
+new
diff --git a/src/app/new_helper.py b/src/app/new_helper.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/app/new_helper.py
@@ -0,0 +1 @@
+def helper(): pass
diff --git a/docs/conf.yaml b/docs/conf.yaml
index 4444444..5555555 100644
--- a/docs/conf.yaml
+++ b/docs/conf.yaml
@@ -1 +1 @@
-a: 1
+a: 2
"""


def test_parse_changed_files_separates_new_files():
    changed, created = parse_changed_files(PATCH)
    assert changed == ["src/app/views.py", "docs/conf.yaml"]
    assert created == ["src/app/new_helper.py"]


def test_parse_ignores_lines_that_only_look_like_headers():
    patch = PATCH + "+    # diff --git a/fake.py b/fake.py appears inside code\n"
    changed, _ = parse_changed_files(patch)
    assert "fake.py" not in changed


def test_recall_at_k():
    ranked = ["a.py", "b.py", "c.py", "d.py"]
    assert recall_at_k(ranked, ["c.py"], k=1) == 0.0
    assert recall_at_k(ranked, ["c.py"], k=3) == 1.0
    assert recall_at_k(ranked, ["a.py", "d.py"], k=3) == 0.5
    assert recall_at_k(ranked, ["a.py", "d.py"], k=10) == 1.0


def test_recall_needs_gold_files():
    with pytest.raises(ValueError):
        recall_at_k(["a.py"], [], k=1)


def test_split_is_stable_and_roughly_one_third_dev():
    ids = [f"org__repo-{n}" for n in range(3000)]
    splits = [split_of(i) for i in ids]
    assert splits == [split_of(i) for i in ids]  # same answer every time
    assert 0.30 < splits.count("dev") / len(ids) < 0.37


# Old file (the code at base_commit), with line numbers:
#  1 import os
#  2
#  3 LIMIT = 3
#  4
#  5 def load(path):
#  6     return open(path)
#  7
#  8 class Store:
#  9     size = 1
# 10
# 11     def get(self, key):
# 12         return key
OLD_SOURCE = "import os\n\nLIMIT = 3\n\ndef load(path):\n    return open(path)\n\nclass Store:\n    size = 1\n\n    def get(self, key):\n        return key\n"


def make_patch(hunk: str) -> str:
    return f"diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n{hunk}"


def gold_names(hunk: str) -> list[str]:
    return [c.name for c in gold_chunks(make_patch(hunk), chunk_source(OLD_SOURCE, "app.py"))]


def test_changed_positions_whole_and_half_lines():
    hunk = "@@ -5,2 +5,3 @@\n def load(path):\n-    return open(path)\n+    return open(path, 'rb')\n+    # done\n"
    # line 6 changed; the two added lines sit between old lines 6 and 7
    assert changed_positions(make_patch(hunk)) == {"app.py": [6, 6.5, 6.5]}


def test_edit_inside_method_credits_the_method_not_the_class():
    assert gold_names("@@ -12 +12 @@\n-        return key\n+        return str(key)\n") == ["Store.get"]


def test_class_attribute_edit_credits_the_class():
    assert gold_names("@@ -9 +9 @@\n-    size = 1\n+    size = 2\n") == ["Store"]


def test_top_level_constant_edit_credits_the_module_chunk():
    assert gold_names("@@ -3 +3 @@\n-LIMIT = 3\n+LIMIT = 5\n") == ["app.py"]


def test_new_function_between_existing_ones_credits_nothing():
    hunk = "@@ -6,2 +6,5 @@\n     return open(path)\n+\n+def save(path):\n+    pass\n \n"
    assert gold_names(hunk) == []


def test_bootstrap_ci_brackets_the_mean_and_is_repeatable():
    values = [1.0] * 80 + [0.0] * 20
    mean, low, high = bootstrap_ci(values)
    assert mean == 0.8
    assert 0.70 < low < 0.8 < high < 0.90  # about +-8 points for 100 yes/no results
    assert bootstrap_ci(values) == (mean, low, high)  # fixed seed: same numbers every run


def test_bootstrap_ci_of_a_paired_difference():
    new = [1.0] * 10 + [1.0] * 5 + [0.0] * 85
    old = [1.0] * 10 + [0.0] * 5 + [0.0] * 85  # same issues: new wins 5, never loses
    mean, low, high = bootstrap_ci(new, old)
    assert mean == pytest.approx(0.05)
    assert 0 <= low < 0.05 < high  # never below 0: the new method never did worse on any issue


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(6, 3) == pytest.approx(0.5078125)  # the agent's file picks (Day 18)
    assert mcnemar_exact(15, 3) == pytest.approx(0.0075378, abs=1e-6)  # its function picks
    assert mcnemar_exact(3, 15) == mcnemar_exact(15, 3)  # two-sided


def test_docs_edit_has_no_function_level_answer():
    from repo_intel.chunker import chunk_text_file

    patch = ("diff --git a/doc/io.md b/doc/io.md\n--- a/doc/io.md\n+++ b/doc/io.md\n"
             "@@ -2 +2 @@\n-old line\n+new line\n")
    assert gold_chunks(patch, chunk_text_file(b"# IO\nold line\n", "doc/io.md")) == []
