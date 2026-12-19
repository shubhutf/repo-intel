import subprocess

from repo_intel.cochange import MAX_FILES, partners, read_history


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                   cwd=root, check=True, capture_output=True)


def commit(root, *files, message="change"):
    for file in files:
        with (root / file).open("a") as f:
            f.write("line\n")
    git(root, "add", "-A")
    git(root, "commit", "-m", message)


def test_history_stops_at_the_given_commit_and_counts_a_merge_once(tmp_path):
    git(tmp_path, "init", "-b", "main")
    commit(tmp_path, "a.py", "b.py")
    git(tmp_path, "checkout", "-b", "feature")
    commit(tmp_path, "c.py")
    commit(tmp_path, "d.py")
    git(tmp_path, "checkout", "main")
    git(tmp_path, "merge", "--no-ff", "feature")
    git(tmp_path, "tag", "before-fix")
    commit(tmp_path, "fix.py")

    assert read_history(tmp_path, "before-fix") == [["c.py", "d.py"], ["a.py", "b.py"]]
    assert read_history(tmp_path)[0] == ["fix.py"]


def test_partner_score_is_the_share_of_the_seeds_changes():
    history = [["a.py", "b.py"]] * 4 + [["a.py", "c.py"]] + [["b.py", "x.py"]] * 20
    scores = partners(history, ["a.py"])
    assert scores == {"b.py": 4 / 10, "c.py": 1 / 10}  # 5 changes + smoothing 5; x.py never met a.py


def test_a_small_change_counts_more_than_a_big_one():
    history = [["a.py", "pair.py"], ["a.py", "x.py", "y.py", "z.py"]]
    scores = partners(history, ["a.py"])
    assert scores["pair.py"] == 3 * scores["x.py"]


def test_a_partner_of_two_seeds_adds_up():
    history = [["a.py", "both.py"], ["b.py", "both.py"], ["a.py", "one.py"], ["b.py", "two.py"]]
    scores = partners(history, ["a.py", "b.py"])
    assert max(scores, key=scores.get) == "both.py"


def test_sweeping_changes_and_unknown_files_are_ignored():
    sweep = ["a.py"] + [f"f{i}.py" for i in range(MAX_FILES)]
    assert partners([sweep], ["a.py", "never_seen.py"]) == {}
