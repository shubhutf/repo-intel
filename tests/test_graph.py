from repo_intel.chunker import chunk_source
from repo_intel.graph import LinkCache, linked_files, module_name


def repo(files: dict[str, str]):
    return [chunk for path, source in files.items() for chunk in chunk_source(source, path)]


FILES = {
    "pkg/__init__.py": "",
    "pkg/views.py": "from pkg.models import Item\nfrom . import utils\n\ndef show():\n    return render_item(Item())\n",
    "pkg/models.py": "class Item:\n    pass\n",
    "pkg/utils.py": "def helper():\n    return 1\n",
    "pkg/render.py": "def render_item(item):\n    return str(item)\n",
    "pkg/admin.py": "from pkg import views\n",
    "pkg/other.py": "def unrelated():\n    pass\n",
}


def test_module_name():
    assert module_name("django/db/models/query.py") == "django.db.models.query"
    assert module_name("django/db/__init__.py") == "django.db"


def test_imports_both_ways_and_calls():
    linked = linked_files(repo(FILES), ["pkg/views.py"], LinkCache())
    assert "pkg/models.py" in linked  # absolute import
    assert "pkg/utils.py" in linked  # relative `from . import utils`
    assert "pkg/render.py" in linked  # call to a name defined in one file
    assert "pkg/admin.py" in linked  # imports the seed
    assert "pkg/other.py" not in linked
    assert "pkg/views.py" not in linked  # seeds are not their own neighbours


def test_ambiguous_calls_are_not_followed():
    files = {"a.py": "def go():\n    save()\n"}
    files |= {f"m{i}.py": "def save():\n    pass\n" for i in range(4)}  # 4 definitions > MAX_DEFINITIONS
    assert linked_files(repo(files), ["a.py"], LinkCache()) == set()
    files = {"a.py": "def go():\n    save()\n", "m0.py": "def save():\n    pass\n"}
    assert linked_files(repo(files), ["a.py"], LinkCache()) == {"m0.py"}


def test_unparseable_code_has_no_links():
    files = {"a.py": "def go():\n    helper()\n", "b.py": "def helper():\n    pass\n"}
    chunks = repo(files)
    chunks[0].code = "print 'python 2'"  # not valid Python 3
    assert linked_files(chunks, ["a.py"], LinkCache()) == set()
