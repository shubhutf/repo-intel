import textwrap

from repo_intel.chunker import chunk_repo, chunk_source, is_test_file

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
