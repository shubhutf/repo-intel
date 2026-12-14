import textwrap

from repo_intel.chunker import (
    MAX_TEXT_BYTES,
    Chunk,
    chunk_file,
    chunk_repo,
    chunk_source,
    chunk_text_file,
    is_example_file,
    is_test_file,
    is_text_file,
    named_in,
    python_files,
    source_files,
    split_into_windows,
)

SAMPLE = textwrap.dedent('''\
    """Sample module."""
    import os

    MAX_RETRIES = 3


    def connect(url):
        def helper():
            return url
        return helper()


    @cache
    async def fetch_all(urls):
        return urls


    class Client:
        """Talks to the server."""

        timeout = 10

        def __init__(self, url):
            self.url = url

        @property
        def host(self):
            """The server host."""
            return self.url.split("/")[2]

        class Config:
            def load(self):
                return {}


    if __name__ == "__main__":
        connect("http://x")
''')


def by_name(chunks):
    return {chunk.name: chunk for chunk in chunks}


def test_finds_every_function_method_and_class():
    chunks = by_name(chunk_source(SAMPLE, "pkg/client.py"))
    kinds = {name: chunk.kind for name, chunk in chunks.items()}
    assert kinds == {
        "pkg/client.py": "module",
        "connect": "function",
        "fetch_all": "function",
        "Client": "class",
        "Client.__init__": "method",
        "Client.host": "method",
        "Client.Config": "class",
        "Client.Config.load": "method",
    }


def test_nested_function_stays_inside_its_parent():
    chunks = by_name(chunk_source(SAMPLE, "client.py"))
    assert "helper" not in chunks
    assert "def helper():" in chunks["connect"].code


def test_decorators_are_part_of_the_chunk():
    chunks = by_name(chunk_source(SAMPLE, "client.py"))
    fetch_all = chunks["fetch_all"]
    assert fetch_all.code.startswith("@cache")
    assert fetch_all.start_line == 13  # the decorator line, not the `async def` line (14)
    assert chunks["Client.host"].code.startswith("@property")


def test_overload_stubs_are_skipped_but_the_real_function_is_kept():
    source = textwrap.dedent('''\
        import typing
        from typing import overload

        class Auth:
            @overload
            def __init__(self, user: str) -> None: ...
            @typing.overload
            def __init__(self, user: bytes) -> None: ...
            def __init__(self, user):
                self.user = user

        @overload
        def load(x: int) -> int: ...
        def load(x):
            return x
    ''')
    chunks = [c for c in chunk_source(source, "auth.py") if c.kind != "module"]
    assert [(c.name, c.start_line) for c in chunks] == [("Auth", 4), ("Auth.__init__", 9), ("load", 14)]


def test_line_numbers_match_the_source():
    lines = SAMPLE.splitlines()
    for chunk in chunk_source(SAMPLE, "client.py"):
        if chunk.kind in ("function", "method"):
            original = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
            assert textwrap.dedent(original) == chunk.code


def test_method_code_is_dedented():
    chunks = by_name(chunk_source(SAMPLE, "client.py"))
    assert chunks["Client.__init__"].code.startswith("def __init__(self, url):")


def test_class_chunk_is_a_skeleton():
    skeleton = by_name(chunk_source(SAMPLE, "client.py"))["Client"].code
    assert "Talks to the server." in skeleton  # class docstring kept
    assert "timeout = 10" in skeleton  # class attributes kept
    assert "def __init__(self, url):" in skeleton  # signatures kept
    assert "The server host." in skeleton  # method docstrings kept
    assert "self.url = url" not in skeleton  # method bodies removed
    assert "return {}" not in skeleton  # nested class bodies removed too


def test_module_chunk_holds_top_level_leftovers():
    module = by_name(chunk_source(SAMPLE, "client.py"))["client.py"]
    assert "import os" in module.code
    assert "MAX_RETRIES = 3" in module.code
    assert 'if __name__ == "__main__":' in module.code
    assert "def connect" not in module.code


def test_file_without_top_level_code_has_no_module_chunk():
    chunks = chunk_source("def f():\n    return 1\n", "f.py")
    assert [c.kind for c in chunks] == ["function"]


def test_chunk_repo_skips_broken_files_and_hidden_or_venv_folders(tmp_path, caplog):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "good.py").write_text("def ok():\n    pass\n")
    (tmp_path / "pkg" / "broken.py").write_text("print 'python 2'\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("def hidden():\n    pass\n")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "lib.py").write_text("def also_hidden():\n    pass\n")

    chunks = chunk_repo(tmp_path)

    assert [(c.file_path, c.name) for c in chunks] == [("pkg/good.py", "ok")]
    assert "pkg/broken.py" in caplog.text  # broken file was reported, not silently dropped


def test_is_test_file():
    assert is_test_file("tests/test_views.py")
    assert is_test_file("sympy/core/tests/test_basic.py")
    assert is_test_file("testing/python/approx.py")  # pytest keeps its tests in testing/
    assert is_test_file("src/conftest.py")
    assert is_test_file("lib/parser_test.py")
    assert not is_test_file("django/test/client.py")  # Django's test client is library code
    assert not is_test_file("src/_pytest/python_api.py")
    # Known limit of a name-based rule: sympy's own test runner lives in testing/, so it's skipped too.
    assert is_test_file("sympy/testing/runtests.py")


def test_short_chunk_is_not_split():
    chunk = Chunk("a.py", "f", "function", 10, 12, "def f():\n    return 1\n")
    assert split_into_windows(chunk) == [chunk]


def test_long_function_splits_into_overlapping_windows_with_exact_lines():
    code = "\n".join(f"    x{i} = {i}" for i in range(100))  # 100 lines of ~10 chars
    chunk = Chunk("a.py", "f", "function", 1, 100, code)
    windows = split_into_windows(chunk, max_chars=300, overlap_lines=5)
    assert len(windows) > 1
    assert all(w.name == "f" and len(w.code) <= 300 for w in windows)
    assert windows[0].start_line == 1 and windows[-1].end_line == 100  # every line is covered
    assert windows[1].start_line == windows[0].end_line - 4  # 5 lines shared with the previous window
    assert windows[1].code.splitlines()[0] == code.splitlines()[windows[1].start_line - 1]


def test_module_chunk_windows_keep_the_whole_range():
    code = "\n".join(f"SETTING_{i} = None" for i in range(200))
    windows = split_into_windows(Chunk("s.py", "s.py", "module", 3, 400, code), max_chars=500)
    assert len(windows) > 1 and all((w.start_line, w.end_line) == (3, 400) for w in windows)
    assert any("SETTING_150 = None" in w.code for w in windows)


def test_is_example_file():
    assert is_example_file("examples/pylab/plot.py")
    assert is_example_file("galleries/tutorials/colors.py")
    assert is_example_file("doc/conf.py")
    assert not is_example_file("lib/matplotlib/colors.py")
    assert not is_example_file("sphinx/ext/autodoc/__init__.py")  # "autodoc" is not "doc"


def test_named_in_needs_more_than_a_bare_file_name():
    issue = "Running examples/pylab/plot.py crashes; conf.py looks fine"
    assert named_in(issue, "examples/pylab/plot.py")
    assert named_in("see pylab/plot.py", "examples/pylab/plot.py")
    assert not named_in(issue, "doc/conf.py")  # "conf.py" alone is too common to count


def test_text_file_becomes_windows_with_exact_lines():
    text = "".join(f"line {n} of the user guide about groupby\n" for n in range(1, 201))
    chunks = chunk_text_file(text.encode(), "doc/user-guide/groupby.md")
    assert len(chunks) > 1
    assert all(c.kind == "text" and c.name == "doc/user-guide/groupby.md" for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 200
    for c in chunks:  # exact line numbers: the window's first line is that line of the file
        assert c.code.splitlines()[0] == f"line {c.start_line} of the user guide about groupby"
    assert chunks[1].start_line < chunks[0].end_line  # windows overlap


def test_short_empty_and_binary_text_files():
    assert [c.code for c in chunk_file(b"[tool.ruff]\r\nline-length = 120\r\n", "pyproject.toml")] == [
        "[tool.ruff]\nline-length = 120\n"
    ]
    assert chunk_file(b"  \n\n", "README.md") == []
    assert chunk_file(b"\xff\xfe\x00bad", "notes.txt") == []


def test_is_text_file():
    assert is_text_file("doc/api.rst")
    assert is_text_file(".github/workflows/test.yml")
    assert is_text_file("pyproject.toml")
    assert not is_text_file("doc/whats-new.rst")  # changelogs match every issue, never the fix
    assert not is_text_file("CHANGELOG.md")
    assert not is_text_file("docs/release-notes.md")
    assert not is_text_file("data/table.json")
    assert not is_text_file("pkg/core.py")


def test_source_files_finds_code_docs_and_ci_but_not_other_hidden_folders(tmp_path):
    files = {
        "pkg/core.py": "x = 1\n",
        "docs/guide.md": "# Guide\n",
        "CHANGES.rst": "v1\n",
        "logo.png": "",
        ".github/workflows/test.yml": "on: push\n",
        ".github/scripts/bump.py": "x = 1\n",  # .py in a hidden folder: not before, not now
        ".venv/lib/site.cfg": "[x]\n",
        ".codecov.yml": "coverage: {}\n",
        "data/big.txt": "x" * (MAX_TEXT_BYTES + 1),
    }
    for rel_path, content in files.items():
        (tmp_path / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel_path).write_text(content)
    found = {p.relative_to(tmp_path).as_posix() for p in source_files(tmp_path)}
    assert found == {"pkg/core.py", "docs/guide.md", ".github/workflows/test.yml", ".codecov.yml"}
    assert [p.relative_to(tmp_path).as_posix() for p in python_files(tmp_path)] == ["pkg/core.py"]
