"""A light code graph: which files are linked to which, by imports and by calls.

Why: some bugs show up far from their cause. The issue text matches the file where the
symptom is (it gets ranked high), but the fix is in a file that one imports or calls.
Search alone can't see that link; the graph can.

Two kinds of links, both read from the chunks we already have (no extra parsing pass):
  imports  `from django.db.models import query` in a.py links a.py <-> django/db/models/query.py
           (both directions: the file we import, and the files that import us)
  calls    `resolve_lookup(...)` in a.py links a.py -> every file that defines `resolve_lookup`,
           but only if at most MAX_DEFINITIONS files define that name. A call to `save` or
           `get` could mean dozens of files, and following it would add noise, not signal.
Names are matched by text, not by type inference: `self.x.copy()` links to whoever defines `copy`.
That is wrong sometimes, which is why ambiguous names are dropped and why the graph only
re-orders search results instead of adding files on its own.
"""

import ast
import textwrap
import warnings
from collections import defaultdict

from repo_intel.chunker import Chunk

MAX_DEFINITIONS = 3  # a called name defined in more files than this is too ambiguous to follow


def module_name(file_path: str) -> str:
    """'django/db/models/query.py' -> 'django.db.models.query'; a package's __init__.py is the package."""
    name = file_path.removesuffix(".py").replace("/", ".")
    return name.removesuffix(".__init__")


class LinkCache:
    """What each chunk imports and calls, parsed once. Keyed by id(chunk), like the BM25 token
    cache: the eval searches many versions of a repo that share most chunks."""

    def __init__(self):
        self._links: dict[int, tuple[Chunk, frozenset[str], frozenset[str]]] = {}

    def links(self, chunk: Chunk) -> tuple[frozenset[str], frozenset[str]]:
        """(absolute module names it imports, names it calls)."""
        if id(chunk) not in self._links:
            self._links[id(chunk)] = (chunk, *_parse_links(chunk))
        _, imports, calls = self._links[id(chunk)]
        return imports, calls


def _parse_links(chunk: Chunk) -> tuple[frozenset[str], frozenset[str]]:
    tree = _parse(chunk.code)
    if tree is None:
        return frozenset(), frozenset()
    package = module_name(chunk.file_path).split(".")
    if not chunk.file_path.endswith("__init__.py"):
        package = package[:-1]  # the package a module lives in; an __init__.py *is* its package
    imports, calls = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:  # relative: `from . import x` (level 1), `from ..y import z` (level 2)
                parent = package[: len(package) - (node.level - 1)]
                base = ".".join(parent + ([base] if base else []))
            imports.add(base)
            imports.update(f"{base}.{alias.name}" for alias in node.names)  # `from pkg import module`
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.add(node.func.attr)
    return frozenset(imports), frozenset(calls)


def _parse(code: str) -> ast.AST | None:
    # Methods are indented on their own; dedent first. Chunks of old Python 2 code may not parse at all.
    for text in (code, textwrap.dedent(code)):
        try:
            with warnings.catch_warnings():  # old code is full of "invalid escape sequence" warnings
                warnings.simplefilter("ignore", SyntaxWarning)
                return ast.parse(text)
        except (SyntaxError, ValueError):
            continue
    return None


def linked_files(chunks: list[Chunk], seeds: list[str], cache: LinkCache) -> set[str]:
    """Every file linked to one of the `seeds` files by an import (either direction) or by an
    unambiguous call from a seed. The seeds themselves are not included."""
    files: dict[str, list[Chunk]] = defaultdict(list)
    definitions: dict[str, set[str]] = defaultdict(set)  # function/class name -> files defining it
    for chunk in chunks:
        files[chunk.file_path].append(chunk)
        if chunk.kind not in ("module", "text"):
            definitions[chunk.name.rpartition(".")[2]].add(chunk.file_path)
    module_files = {module_name(path): path for path in files}

    def resolve(imported: str) -> str | None:
        """'pkg.mod.func' -> the file of the longest prefix that is a module in this repo."""
        while imported:
            if imported in module_files:
                return module_files[imported]
            imported = imported.rpartition(".")[0]
        return None

    seed_set = set(seeds)
    linked = set()
    for path, file_chunks in files.items():
        for chunk in file_chunks:
            imports, calls = cache.links(chunk)
            imported_files = {resolve(name) for name in imports} - {None, path}
            if path in seed_set:
                linked |= imported_files  # what a seed imports
                for name in calls:
                    if len(definitions[name]) <= MAX_DEFINITIONS:
                        linked |= definitions[name]  # what a seed calls
            elif imported_files & seed_set:
                linked.add(path)  # who imports a seed
    return linked - seed_set
