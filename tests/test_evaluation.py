import pytest

from repo_intel.evaluation import parse_changed_files, recall_at_k, split_of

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
