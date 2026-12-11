import sys

import pytest

from repo_intel import main


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["repo-intel", *args])
    with pytest.raises(SystemExit) as exit_info:
        main()
    return exit_info.value.code


def test_missing_folder_is_an_error_not_an_empty_search(monkeypatch, tmp_path, capsys):
    code = run_cli(monkeypatch, "search", str(tmp_path / "requests"), "some query")
    assert code == 2
    assert "not a folder" in capsys.readouterr().err


def test_folder_without_python_source_is_an_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("REPO_INTEL_CACHE", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_x.py").write_text("def test_x():\n    pass\n")  # test files are skipped
    code = run_cli(monkeypatch, "search", str(repo), "some query")
    assert code == 2
    assert "no Python source files" in capsys.readouterr().err
