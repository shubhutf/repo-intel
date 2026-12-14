"""AST-aware chunking: split Python files into one chunk per function, method and class.

Chunk kinds:
- "function": a top-level function (whole source, including decorators)
- "method":   a function defined directly inside a class (whole source)
- "class":    a class *skeleton*: header, docstring, attributes and method
              signatures, with method bodies replaced by `...` (the bodies
              already live in their own "method" chunks, so we don't store them twice)
- "module":   all top-level code that isn't a function or class
              (imports, constants, `if __name__ == "__main__":` ...), one per file
- "text":     a window of a docs or config file (.md, .rst, .yml, .toml, ...): no grammar,
              just overlapping pieces of ~400 tokens with exact line numbers
"""

import ast
import copy
import logging
import os
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Folders that never contain the repo's own source code.
SKIP_DIRS = {"venv", "env", "__pycache__", "node_modules", "build", "dist", "site-packages"}

FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)

# Folder names that hold a project's tests. Not "test": django/test/ is library code
# (Django's test client and TestCase), which users can need to change.
TEST_DIRS = {"tests", "testing"}
TEST_FILE_NAMES = {"conftest.py", "tests.py"}

# Docs and config files, chunked as plain text. In 300 real fixes from xarray, mesa and networkx,
# 17.4% of the changed files were not .py, nearly all of these kinds. Not .json/.ipynb: mostly
# data and notebook output (3 of the 300 fixes), and huge.
TEXT_EXTENSIONS = {".md", ".rst", ".txt", ".toml", ".yml", ".yaml", ".cfg", ".ini"}
# Hidden folders are skipped (.git, .venv, .tox...), except these: CI workflows are part of fixes.
HIDDEN_DIRS_KEPT = {".github", ".circleci"}
MAX_TEXT_BYTES = 300_000  # bigger "text" files are data dumps or word lists, not docs
# Changelogs: nearly every PR adds a line to them, so they match every issue, but they never
# say where the fix goes. The eval's gold answers drop them for the same reason.
CHANGELOG = re.compile(r"whats[-_]?new|change[-_]?log|^changes|history|release[-_]?notes|/release/release_", re.IGNORECASE)


@dataclass
class Chunk:
    file_path: str  # relative to the repo root, always with forward slashes
    name: str  # qualified name, e.g. "Client.fetch"; the file path for module chunks
    kind: str  # "function", "method", "class" or "module"
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    code: str


def chunk_source(source: str, file_path: str) -> list[Chunk]:
    """Split one file's source code into chunks. Raises SyntaxError if it isn't valid Python."""
    tree = ast.parse(source)
    lines = source.splitlines()

    chunks = []
    module_chunk = _module_chunk(tree, lines, file_path)
    if module_chunk is not None:
        chunks.append(module_chunk)
    _collect(tree.body, lines, file_path, parent="", chunks=chunks)
    return chunks


def chunk_repo(root: str | Path) -> list[Chunk]:
    """Chunk every .py file under `root`. Files that fail to parse are skipped with a warning."""
    root = Path(root)
    chunks = []
    for path in python_files(root):
        chunks.extend(chunk_file(path.read_bytes(), path.relative_to(root).as_posix()))
    return chunks


def chunk_file(data: bytes, file_path: str) -> list[Chunk]:
    """Chunk one file from its raw bytes: Python by its grammar, anything else as text windows.
    A .py file that isn't valid Python gives no chunks (and a warning)."""
    if not file_path.endswith(".py"):
        return chunk_text_file(data, file_path)
    try:
        # "-sig" strips a BOM if present; newlines normalized like Path.read_text does.
        source = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        return chunk_source(source, file_path)
    except (SyntaxError, UnicodeDecodeError, ValueError) as error:
        # ValueError: ast.parse rejects source containing null bytes.
        logger.warning("Skipping %s: %s", file_path, error)
        return []


def chunk_text_file(data: bytes, file_path: str) -> list[Chunk]:
    """A docs or config file as overlapping windows of whole lines (see split_into_windows).
    Each window is its own chunk, so the embedding model reads all of the file, not only its
    first 512 tokens. Not UTF-8 or empty: no chunks."""
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        logger.warning("Skipping %s: not UTF-8 text", file_path)
        return []
    if not text.strip():
        return []
    whole = Chunk(file_path, file_path, "text", 1, len(text.splitlines()), text)
    return split_into_windows(whole)


def is_text_file(file_path: str) -> bool:
    """A docs or config file we index as text: a known extension, and not a changelog."""
    return Path(file_path).suffix.lower() in TEXT_EXTENSIONS and not CHANGELOG.search(file_path)


WINDOW_CHARS = 1600  # ~400 tokens: fits the embedding model's 512-token limit with room for path + name
WINDOW_OVERLAP_LINES = 5  # repeat a few lines between windows so no statement is only seen cut in half


def split_into_windows(chunk: Chunk, max_chars: int = WINDOW_CHARS, overlap_lines: int = WINDOW_OVERLAP_LINES) -> list[Chunk]:
    """Cut a long chunk into overlapping windows of whole lines, each at most ~max_chars.

    Models read only the start of a long chunk (512 tokens), and BM25 discounts long chunks,
    so a setting 2,500 tokens into a huge module chunk is effectively invisible. Windows keep
    the chunk's name and kind: search can score a chunk as its best window. A short chunk
    comes back unchanged, as a list of one.

    Line numbers: exact for functions, methods and text. Class skeletons and module chunks are
    not contiguous text in the file, so their windows keep the whole chunk's range.
    """
    if len(chunk.code) <= max_chars:
        return [chunk]
    lines = chunk.code.splitlines()
    exact_lines = chunk.kind in ("function", "method", "text")
    windows, start = [], 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (end == start or size + len(lines[end]) + 1 <= max_chars):
            size += len(lines[end]) + 1
            end += 1
        first, last = (chunk.start_line + start, chunk.start_line + end - 1) if exact_lines else (chunk.start_line, chunk.end_line)
        windows.append(Chunk(chunk.file_path, chunk.name, chunk.kind, first, last, "\n".join(lines[start:end])))
        if end >= len(lines):
            break
        start = max(end - overlap_lines, start + 1)  # always move forward, even if one line is huge
    return windows


def is_test_file(file_path: str) -> bool:
    """True for test code: anything under a tests/ or testing/ folder, test_*.py, *_test.py,
    conftest.py and tests.py. `file_path` is relative to the repo root, with forward slashes."""
    *folders, name = file_path.split("/")
    return (
        any(folder in TEST_DIRS for folder in folders)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name in TEST_FILE_NAMES
    )


# Folders of example scripts, tutorials and docs. They use the library the way bug reports
# do (plt.figure(), ax.plot(...)), so keyword search loves them, but the fix is in the library.
EXAMPLE_DIRS = {"examples", "example", "tutorials", "tutorial", "galleries", "gallery", "doc", "docs"}


def is_example_file(file_path: str) -> bool:
    """True for files under an examples/, tutorials/, galleries/ or doc(s)/ folder."""
    *folders, _ = file_path.split("/")
    return any(folder in EXAMPLE_DIRS for folder in folders)


def named_in(text: str, file_path: str) -> bool:
    """Does the text name this file? Its full path, or its last folder + file name
    (e.g. "colors/colormapnorms.py"). The bare file name alone is too common ("conf.py")."""
    parts = file_path.split("/")
    return file_path in text or (len(parts) >= 2 and "/".join(parts[-2:]) in text)


def python_files(root: Path):
    """Yield .py files under root in a stable order, without entering skipped folders."""
    for path in source_files(root):
        if path.suffix == ".py":
            yield path


def source_files(root: Path):
    """Yield every file we index: .py files, plus docs and config files (is_text_file) up to
    MAX_TEXT_BYTES. Stable order; skipped and hidden folders (except HIDDEN_DIRS_KEPT) are not entered."""
    for dirpath, dirnames, filenames in os.walk(root):
        # Editing dirnames in place tells os.walk not to descend into those folders.
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and (not d.startswith(".") or d in HIDDEN_DIRS_KEPT)
        )
        hidden = any(part.startswith(".") for part in Path(dirpath).relative_to(root).parts)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if filename.endswith(".py") and not hidden or is_text_file(path.relative_to(root).as_posix()) and path.stat().st_size <= MAX_TEXT_BYTES:
                yield path


def _collect(nodes: list[ast.stmt], lines: list[str], file_path: str, parent: str, chunks: list[Chunk]):
    """Add a chunk for each function/class in `nodes`, recursing into class bodies."""
    for node in nodes:
        if isinstance(node, FUNCTION_NODES):
            if _is_overload_stub(node):
                continue
            name = f"{parent}.{node.name}" if parent else node.name
            kind = "method" if parent else "function"
            start = _start_line(node)
            chunks.append(Chunk(file_path, name, kind, start, node.end_lineno, _slice(lines, start, node.end_lineno)))
            # Functions nested inside this function stay part of this chunk: no recursion.

        elif isinstance(node, ast.ClassDef):
            name = f"{parent}.{node.name}" if parent else node.name
            start = _start_line(node)
            chunks.append(Chunk(file_path, name, "class", start, node.end_lineno, _class_skeleton(node)))
            _collect(node.body, lines, file_path, parent=name, chunks=chunks)


def _module_chunk(tree: ast.Module, lines: list[str], file_path: str) -> Chunk | None:
    """One chunk holding every top-level statement that isn't a function or class."""
    leftovers = [node for node in tree.body if not isinstance(node, (*FUNCTION_NODES, ast.ClassDef))]
    if not leftovers:
        return None
    code = "\n".join(_slice(lines, node.lineno, node.end_lineno) for node in leftovers)
    # Note: the leftover statements may not be contiguous, so the line range can span
    # functions/classes in between. It's a "where in the file" hint, not an exact span.
    return Chunk(file_path, file_path, "module", leftovers[0].lineno, leftovers[-1].end_lineno, code)


def _class_skeleton(class_node: ast.ClassDef) -> str:
    """Return the class source with every method body replaced by `...` (docstrings kept)."""
    skeleton = copy.deepcopy(class_node)  # don't modify the real tree
    _strip_method_bodies(skeleton)
    # ast.unparse turns the tree back into code. It drops comments and normalizes
    # formatting, which is fine for a summary chunk.
    return ast.unparse(skeleton)


def _strip_method_bodies(class_node: ast.ClassDef):
    for child in class_node.body:
        if isinstance(child, FUNCTION_NODES):
            has_docstring = ast.get_docstring(child) is not None
            child.body = (child.body[:1] if has_docstring else []) + [ast.Expr(ast.Constant(...))]
        elif isinstance(child, ast.ClassDef):
            _strip_method_bodies(child)


def _is_overload_stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """`@overload` (or `@typing.overload`) defs only declare type hints; the real code is in the
    undecorated def after them, which gets its own chunk. Day 15: stubs were 4-6% of the chunks of
    today's requests and Flask and took 2 of the top 4 results of a real search; on the older
    SWE-bench dev code they are ~0%, never in the top 10 and never the answer (recall unchanged)."""
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "overload":
            return True
        if isinstance(decorator, ast.Attribute) and decorator.attr == "overload":
            return True
    return False


def _start_line(node: ast.stmt) -> int:
    """First line of a node, counting its decorators (ast's lineno points at the `def` line)."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno] + [d.lineno for d in decorators])


def _slice(lines: list[str], start: int, end: int) -> str:
    """Source lines start..end (1-based, inclusive), with common indentation removed."""
    return textwrap.dedent("\n".join(lines[start - 1 : end]))
