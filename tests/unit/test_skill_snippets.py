import ast
import inspect
import re
import textwrap
from operator import attrgetter
from pathlib import Path

import datachain as dc
from datachain.cli.commands.skill import _skills_src


def _skill_docs() -> list[Path]:
    root = _skills_src()
    refs_dir = root / "datachain" / "references"
    assert refs_dir.is_dir(), f"Missing bundled references directory: {refs_dir}"
    refs = sorted(refs_dir.glob("*.md"))
    assert refs, f"No reference guides found in {refs_dir}"
    return [root / "datachain" / "SKILL.md", root / "datachain" / "SDK.md", *refs]


def _problems(source: str) -> set[str]:
    problems = set()
    for node in ast.walk(ast.parse(source)):
        call = node if isinstance(node, ast.Call) else None
        name = ast.unparse(call.func if call else node)
        if not re.fullmatch(r"dc(\.\w+)+", name):
            continue
        try:
            obj = attrgetter(name[3:])(dc)
        except AttributeError as error:
            problems.add(f"{ast.unparse(node)}: {error}")
            continue
        if not call or not (
            inspect.isfunction(obj) or inspect.ismethod(obj) or inspect.isclass(obj)
        ):
            continue
        try:
            sig = inspect.signature(obj)
        except (TypeError, ValueError):
            continue
        keywords = {k.arg: k for k in call.keywords if k.arg}
        starred = any(isinstance(arg, ast.Starred) for arg in call.args)
        if not starred and len(keywords) == len(call.keywords):
            try:
                sig.bind(*call.args, **keywords)
            except TypeError as error:
                problems.add(f"{ast.unparse(node)}: {error}")
    return problems


def _inline_symbol_problems(text: str) -> set[str]:
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    problems = set()
    for span in re.findall(r"`([^`]+)`", prose):
        for symbol in re.findall(r"\bdc(?:\.[A-Za-z_]\w*)+", span):
            try:
                attrgetter(symbol[3:])(dc)
            except AttributeError as error:
                problems.add(f"{symbol}: {error}")
    return problems


def test_skill_snippets_use_datachain_names_and_arguments_that_exist():
    failures = []
    for doc in _skill_docs():
        text = doc.read_text(encoding="utf-8")
        for idx, block in enumerate(
            re.findall(r"```python\n(.*?)```", text, re.DOTALL), start=1
        ):
            problems = _problems(textwrap.dedent(block))
            if problems:
                failures.append((doc.name, idx, sorted(problems)))
    assert not failures


def test_skill_inline_backtick_symbols_exist():
    failures = []
    for doc in _skill_docs():
        problems = _inline_symbol_problems(doc.read_text(encoding="utf-8"))
        if problems:
            failures.append((doc.name, sorted(problems)))
    assert not failures


def test_skill_markdown_links_and_syntax():
    root = _skills_src()
    refs_dir = root / "datachain" / "references"
    assert refs_dir.is_dir(), f"Missing bundled references directory: {refs_dir}"
    refs = sorted(refs_dir.glob("*.md"))
    assert refs, f"No reference guides found in {refs_dir}"

    bundled = {
        "SKILL.md": root / "datachain" / "SKILL.md",
        "SDK.md": root / "datachain" / "SDK.md",
        **{f"references/{ref.name}": ref for ref in refs},
    }

    linked_from_entry: set[str] = set()
    for doc in _skill_docs():
        text = doc.read_text(encoding="utf-8")
        for block in re.findall(r"```python\n(.*?)```", text, re.DOTALL):
            ast.parse(textwrap.dedent(block))
        for raw_rel in re.findall(r"\{skill_dir\}/([^\s`'\"),;>]+)", text):
            rel = raw_rel.rstrip(".")
            assert rel in bundled and bundled[rel].is_file(), (
                f"{doc.name}: broken link {{skill_dir}}/{rel}"
            )
            if doc.name in ("SKILL.md", "SDK.md"):
                linked_from_entry.add(rel)

    expected_refs = {f"references/{ref.name}" for ref in refs}
    orphans = expected_refs - linked_from_entry
    assert not orphans, f"Unlinked reference guide(s): {sorted(orphans)}"


def test_snippet_check_reports_bad_names_and_arguments_but_not_unpacked_ones():
    assert _problems("dc.func.path.extension")
    assert _problems("dc.read_dataset()")
    assert _problems("dc.read_storage(uri, version=False)")
    assert _problems("dc.McapSlice(nonexistent_kw=1)")
    assert _inline_symbol_problems("Use `dc.func.timestamp_diff` here.")
    assert not _inline_symbol_problems("Check `dc.checks.*` and `dc.<name>`.")
    assert not _problems("dc.func.string.split(*args)\ndc.read_storage(**options)")
