"""Plan generation tests: prompt building, JSON parsing and the hallucination check. No real LLM."""

import json

import httpx
import numpy as np
import pytest

from repo_intel.chunker import Chunk
from repo_intel.llm import LLMClient, LLMConfig, LLMError
from repo_intel.plan import (
    build_messages,
    check_plan,
    format_plan,
    generate_plan,
    parse_plan,
    select_context,
    select_doc_context,
)


def chunk(path, name, code="pass", kind="function"):
    return Chunk(path, name, kind, 1, 2, code)


CHUNKS = [
    chunk("app/query.py", "QuerySet.filter", kind="method"),
    chunk("app/query.py", "QuerySet.exclude", kind="method"),
    chunk("app/utils.py", "slugify"),
    chunk("app/views.py", "index"),
]


def test_context_is_the_best_chunk_of_each_top_file():
    scores = np.array([0.9, 0.95, 0.1, 0.5])
    context = select_context(CHUNKS, scores, n_files=2, per_file=1)
    assert [c.name for c in context] == ["QuerySet.exclude", "index"]


def test_context_can_show_several_chunks_per_file_grouped_by_file():
    scores = np.array([0.9, 0.95, 0.1, 0.5])
    context = select_context(CHUNKS, scores, n_files=2, per_file=3)
    # query.py first (its best chunk scores 0.95), both its chunks best first, then views.py
    assert [c.name for c in context] == ["QuerySet.exclude", "QuerySet.filter", "index"]


def test_messages_hold_rules_issue_and_numbered_snippets():
    long_chunk = chunk("app/big.py", "huge", code="x = 1\n" * 2000)
    system, user = build_messages("Filtering crashes on None", [CHUNKS[0], long_chunk])
    assert system["role"] == "system" and "Never invent names" in system["content"]
    assert "Filtering crashes on None" in user["content"]
    assert "[1] app/query.py :: QuerySet.filter (method, lines 1-2)" in user["content"]
    assert "[2] app/big.py :: huge" in user["content"]
    assert "(truncated)" in user["content"]  # long chunks are cut so the prompt stays small


def test_parse_plan_accepts_plain_and_fenced_json():
    data = {"summary": "s", "files": [], "steps": []}
    assert parse_plan(json.dumps(data)) == data
    assert parse_plan("```json\n" + json.dumps(data) + "\n```") == data


@pytest.mark.parametrize("reply", ["not json at all", '{"summary": "no files key"}', "[1, 2]"])
def test_parse_plan_rejects_bad_replies(reply):
    with pytest.raises(LLMError):
        parse_plan(reply)


def test_check_plan_flags_made_up_files_and_functions():
    data = {
        "summary": "None breaks filter",
        "files": [
            {"path": "./app/query.py", "functions": ["QuerySet.filter", "exclude()", "Ghost.run"], "reason": "r"},
            {"path": "app/does_not_exist.py", "functions": ["helper"], "reason": "r"},
        ],
        "steps": ["Change QuerySet.filter to skip None"],
    }
    plan = check_plan(data, CHUNKS, context=[])

    real, fake = plan.files
    assert (real.path, real.exists) == ("app/query.py", True)  # "./" prefix removed
    assert real.unknown_functions == ["Ghost.run"]  # "exclude()" matches QuerySet.exclude; no class Ghost
    assert (fake.exists, fake.unknown_functions) == (False, ["helper"])
    assert plan.hallucinations == ["app/does_not_exist.py", "app/query.py::Ghost.run", "app/does_not_exist.py::helper"]
    assert plan.new_functions == []
    assert plan.steps == ["Change QuerySet.filter to skip None"]


def test_a_new_method_of_a_real_class_is_new_not_made_up():
    data = {"summary": "s", "steps": [], "files": [
        {"path": "app/query.py", "functions": ["QuerySet.magic"], "reason": "add it"},
        {"path": "app/utils.py", "functions": ["new_helper()"], "reason": "add it"},
    ]}
    plan = check_plan(data, CHUNKS, context=[])

    assert plan.hallucinations == []
    assert plan.new_functions == ["app/query.py::QuerySet.magic", "app/utils.py::new_helper()"]
    text = format_plan(plan, CHUNKS)
    assert "`QuerySet.magic` (new: not in this file yet)" in text and "WARNING" not in text


def test_generate_plan_end_to_end_with_a_fake_llm():
    answer = {"summary": "s", "files": [{"path": "app/utils.py", "functions": ["slugify"], "reason": "r"}], "steps": ["x"]}
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})

    client = LLMClient(LLMConfig("https://llm.example/", "m", "k"), transport=httpx.MockTransport(handler))
    plan = generate_plan(client, "slugify is broken", CHUNKS, np.array([0.1, 0.2, 0.9, 0.3]))

    assert plan.files[0].path == "app/utils.py" and plan.hallucinations == []
    assert plan.context[0].name == "slugify"  # the top file's snippet was shown first
    assert sent[0]["response_format"] == {"type": "json_object"}


def test_format_plan_shows_line_numbers_and_warnings():
    data = {
        "summary": "None breaks filter",
        "files": [
            {"path": "app/query.py", "functions": ["filter", "Ghost.run"], "reason": "it reads None"},
            {"path": "app/nope.py", "functions": [], "reason": ""},
        ],
        "steps": ["Skip None in QuerySet.filter"],
    }
    text = format_plan(check_plan(data, CHUNKS, context=[]), CHUNKS)
    assert "1. **app/query.py**" in text
    assert "`filter` (lines 1-2)" in text
    assert "`Ghost.run` (WARNING: not found in this file)" in text
    assert "2. **app/nope.py**  (WARNING: no such file)" in text
    assert "1. Skip None in QuerySet.filter" in text
    assert "Check by hand" in text


def test_generate_plan_asks_again_once_after_broken_json():
    answers = iter(['{"summary": "cut off', json.dumps({"summary": "s", "files": [], "steps": []})])

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": next(answers)}}]})

    client = LLMClient(LLMConfig("https://llm.example/", "m", "k"), transport=httpx.MockTransport(handler))
    plan = generate_plan(client, "issue", CHUNKS, np.array([0.1, 0.2, 0.9, 0.3]))
    assert plan.summary == "s"


DOCS = [
    Chunk("docs/filters.rst", "docs/filters.rst", "text", 1, 40, "Filtering\n=========\nNone values are skipped."),
    Chunk("docs/filters.rst", "docs/filters.rst", "text", 36, 80, "Excluding works the same way."),
    Chunk("setup.cfg", "setup.cfg", "text", 1, 5, "[metadata]\nname = app"),
]


def test_doc_context_is_one_window_per_top_docs_file():
    context = select_doc_context((DOCS, np.array([0.9, 0.95, 0.1])))
    assert [(c.file_path, c.start_line) for c in context] == [("docs/filters.rst", 36), ("setup.cfg", 1)]
    assert select_doc_context(None) == [] and select_doc_context(([], np.array([]))) == []


def test_docs_come_after_the_code_in_a_section_of_their_own():
    _, user = build_messages("Filtering crashes on None", [CHUNKS[0], DOCS[0]])
    code_part, docs_part = user["content"].split("## Docs and config files found by search")
    assert "[1] app/query.py :: QuerySet.filter" in code_part and "docs/filters.rst" not in code_part
    assert "[2] docs/filters.rst (lines 1-40)\n```\nFiltering" in docs_part  # no "python" fence on docs
    _, no_docs = build_messages("issue", [CHUNKS[0]])
    assert "Docs and config" not in no_docs["content"]


def test_a_plan_may_name_a_docs_file_it_was_shown():
    answer = {"summary": "s", "steps": [], "files": [
        {"path": "app/query.py", "functions": ["QuerySet.filter"], "reason": "r"},
        {"path": "docs/filters.rst", "functions": [], "reason": "documents the None rule"}]}

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer)}}]})

    client = LLMClient(LLMConfig("https://llm.example/", "m", "k"), transport=httpx.MockTransport(handler))
    plan = generate_plan(client, "None breaks filter", CHUNKS, np.array([0.9, 0.2, 0.1, 0.3]),
                         docs=(DOCS, np.array([0.9, 0.5, 0.1])))
    assert [f.path for f in plan.files] == ["app/query.py", "docs/filters.rst"]
    assert plan.hallucinations == []  # the docs file is known, not flagged as made up
    assert [c.file_path for c in plan.context][-2:] == ["docs/filters.rst", "setup.cfg"]
