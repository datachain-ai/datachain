import ast
import inspect
import json
import re
import textwrap
from operator import attrgetter
from pathlib import Path

import yaml

import datachain as dc
from datachain.cli.commands.skill import _skills_src, _split_frontmatter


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
    root = (_skills_src() / "datachain").resolve()
    docs = _skill_docs()
    bundled = {doc.resolve().relative_to(root).as_posix(): doc for doc in docs}

    linked_from_entry: set[str] = set()
    link_count = 0
    for doc in docs:
        text = doc.read_text(encoding="utf-8")
        assert "{skill_dir}" not in text, f"{doc.name}: legacy {{skill_dir}} found"
        prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for raw_target in re.findall(r"\[[^\]]+\]\(([^)\s]+)\)", prose):
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = raw_target.split("#", 1)[0]
            resolved = (doc.parent / rel).resolve()
            assert resolved.is_file(), f"{doc.name}: broken link ({raw_target})"
            rel_from_root = resolved.relative_to(root).as_posix()
            assert rel_from_root in bundled, (
                f"{doc.name}: link escapes bundled skill ({raw_target})"
            )
            link_count += 1
            if doc.name in ("SKILL.md", "SDK.md"):
                linked_from_entry.add(rel_from_root)

    assert link_count > 0
    assert "SDK.md" in linked_from_entry
    expected_refs = {rel for rel in bundled if rel.startswith("references/")}
    orphans = expected_refs - linked_from_entry
    assert not orphans, f"Unlinked reference guide(s): {sorted(orphans)}"


def test_skill_frontmatter_and_skills_sh_manifest():
    skill_md = (_skills_src() / "datachain" / "SKILL.md").read_text(encoding="utf-8")
    raw_fm, _ = _split_frontmatter(skill_md)
    parsed = yaml.safe_load(raw_fm)
    assert isinstance(parsed, dict)
    assert parsed["name"] == "datachain"
    description = parsed["description"]
    assert isinstance(description, str)
    assert "Use when" in description
    assert len(description) < 1024

    repo_root = Path(__file__).resolve().parents[2]
    manifest_path = repo_root / "skills.sh.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(manifest.get("$schema"), str) and manifest["$schema"]
    paths = manifest.get("paths")
    assert isinstance(paths, list) and paths
    found_skill = False
    for raw_path in paths:
        assert isinstance(raw_path, str)
        resolved = (repo_root / raw_path).resolve()
        assert resolved.is_dir(), f"skills.sh.json path missing: {raw_path}"
        if (resolved / "datachain" / "SKILL.md").is_file():
            found_skill = True
    assert found_skill, "skills.sh.json paths do not contain datachain/SKILL.md"


def test_snippet_check_reports_bad_names_and_arguments_but_not_unpacked_ones():
    assert _problems("dc.func.path.extension")
    assert _problems("dc.read_dataset()")
    assert _problems("dc.read_storage(uri, version=False)")
    assert _problems("dc.McapSlice(nonexistent_kw=1)")
    assert _inline_symbol_problems("Use `dc.func.timestamp_diff` here.")
    assert not _inline_symbol_problems("Check `dc.checks.*` and `dc.<name>`.")
    assert not _problems("dc.func.string.split(*args)\ndc.read_storage(**options)")
