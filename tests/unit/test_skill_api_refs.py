import ast
import importlib
import inspect
import re
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

import datachain as dc
from datachain.cli.commands.skill import _skills_src, install_skills, uninstall_skills

_DATACHAIN_SKILL_DIR = _skills_src() / "datachain"
_SDK_MD = _skills_src() / "core" / "SDK.md"

_ROOT_MODULES = {"func", "evals", "checks", "llm"}
_FILE_CLASSES = {
    "File",
    "TreeFile",
    "ZipVFile",
    "TextFile",
    "ImageFile",
    "VideoFile",
    "AudioFile",
    "VideoFrame",
    "VideoFragment",
    "AudioFragment",
    "McapFile",
    "McapSlice",
}
_ROOT_ATTRS = _ROOT_MODULES | _FILE_CLASSES
_WILDCARD_PREFIXES = ("dc.read_", "dc.to_")
_NON_CHAIN_TERMINALS = {
    "to_values",
    "to_list",
    "to_iter",
    "to_pandas",
    "to_parquet",
    "to_csv",
    "to_json",
    "to_jsonl",
    "to_records",
    "to_database",
    "to_storage",
    "to_pytorch",
    "to_lerobot",
    "column",
    "c",
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "show",
    "exec",
}
_CHAIN_ROOT_CALLS = {
    "dc.read_storage",
    "dc.read_dataset",
    "dc.read_csv",
    "dc.read_json",
    "dc.read_parquet",
    "dc.read_pandas",
    "dc.read_values",
    "dc.read_records",
    "dc.read_database",
    "dc.read_hf",
    "dc.read_lance",
    "dc.read_lerobot",
    "dc.read_mcap",
    "dc.read_webdataset",
    "dc.read_zarr",
    "dc.evals.compare",
    "dc.evals.diff",
    "dc.evals.validate_detector",
    "evals.compare",
    "evals.diff",
    "evals.validate_detector",
}
_EXPLICIT_KWARGS: dict[str, set[str]] = {
    "dc.read_lerobot": {"missing", "delta", "update"},
    "dc.read_mcap": {"meta", "allow_full_scan", "delta", "update"},
    "dc.llm.complete": {"frames", "max_edge", "on_error"},
    "dc.llm.classify": {"frames", "max_edge", "on_error"},
    "dc.llm.score": {"frames", "max_edge", "on_error"},
    "DataChain.to_parquet": {"max_row_group_bytes", "max_shard_bytes"},
}
_ROOT_GROUP = (
    "dc|DataChain|func|evals|checks|llm|File|TreeFile|ZipVFile|"
    "ImageFile|VideoFile|AudioFile|McapFile|McapSlice"
)
_AST_CALL_RE = re.compile(rf"(?:{_ROOT_GROUP})(?:\.\w+)+")
_REF_PATTERN = re.compile(rf"\b((?:{_ROOT_GROUP})(?:\.[A-Za-z_]\w*)+)")


def _skill_markdown_files() -> list[Path]:
    files = [_DATACHAIN_SKILL_DIR / "SKILL.md", _SDK_MD]
    refs_dir = _DATACHAIN_SKILL_DIR / "references"
    if refs_dir.is_dir():
        files.extend(sorted(refs_dir.rglob("*.md")))
    return files


def _strip_counterexamples(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(("✗", "- ✗"))
    )


def _python_blocks(text: str) -> list[str]:
    cleaned = _strip_counterexamples(text)
    blocks = re.findall(
        r"^[ \t]*```python\n(.*?)^[ \t]*```", cleaned, re.DOTALL | re.MULTILINE
    )
    return [textwrap.dedent(block) for block in blocks]


def _inline_code_spans(text: str) -> list[str]:
    without_fences = re.sub(
        r"^[ \t]*```.*?^[ \t]*```", "", text, flags=re.DOTALL | re.MULTILINE
    )
    cleaned = _strip_counterexamples(without_fences)
    return re.findall(r"`([^`\n]+)`", cleaned)


def _resolve_root(root_name: str) -> tuple[object | None, str | None]:
    obj: object | None = None
    err: str | None = None
    if root_name == "dc":
        obj = dc
    elif root_name == "DataChain":
        obj = dc.DataChain
    elif root_name in _ROOT_ATTRS:
        try:
            obj = getattr(dc, root_name)
        except AttributeError:
            err = f"dc.{root_name}"
    return obj, err


def _has_member(obj: object, name: str) -> bool:
    if hasattr(obj, name):
        return True
    model_fields = getattr(obj, "model_fields", None)
    return isinstance(model_fields, dict) and name in model_fields


def _check_dotted_symbol(symbol: str, missing: set[str]) -> None:
    parts = symbol.split(".")
    if (
        len(parts) < 2
        or any(not part.isidentifier() for part in parts)
        or symbol.startswith(_WILDCARD_PREFIXES)
    ):
        return

    root_name = parts[0]
    cur, root_err = _resolve_root(root_name)
    if root_err:
        missing.add(root_err)
        if root_name in _ROOT_MODULES:
            missing.add(symbol)
        return

    prefix = root_name
    for idx, part in enumerate(parts[1:], start=1):
        if cur is None:
            break
        prefix = f"{prefix}.{part}"
        if not _has_member(cur, part):
            missing.add(prefix)
            if (
                root_name in {"dc", "func"}
                and idx == 1
                and part in (_ROOT_MODULES | {"json"})
                and len(parts) > 2
            ):
                missing.add(symbol)
            break
        cur = getattr(cur, part, None)
        if idx == 1 and root_name == "dc" and part == "DataChain":
            continue
        if isinstance(cur, type) and root_name in _ROOT_ATTRS | {"dc"}:
            if idx + 1 < len(parts) and not _has_member(cur, parts[idx + 1]):
                missing.add(f"{prefix}.{parts[idx + 1]}")
            break
        is_class_member = (
            root_name in _FILE_CLASSES
            or root_name == "DataChain"
            or (root_name == "dc" and parts[1] == "DataChain" and idx == 2)
        )
        if is_class_member:
            break


def _check_call_keywords(
    target: object, call: ast.Call, label: str, missing: set[str]
) -> None:
    if not callable(target) or any(k.arg is None for k in call.keywords):
        return
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    checked_explicit = _EXPLICIT_KWARGS.get(label, set())
    for kw in call.keywords:
        if (
            kw.arg
            and kw.arg not in sig.parameters
            and (not has_var_kw or kw.arg in checked_explicit)
        ):
            missing.add(f"{label}({kw.arg}=)")


def _root_chain_call(node: ast.AST, missing: set[str]) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func_name = ast.unparse(node.func)
    if func_name in _CHAIN_ROOT_CALLS:
        return True
    if isinstance(node.func, ast.Attribute):
        is_chain = (
            isinstance(node.func.value, ast.Name) and node.func.value.id == "chain"
        ) or _root_chain_call(node.func.value, missing)
        if is_chain:
            method = node.func.attr
            if not hasattr(dc.DataChain, method):
                missing.add(f"DataChain.{method}")
            else:
                _check_call_keywords(
                    getattr(dc.DataChain, method),
                    node,
                    f"DataChain.{method}",
                    missing,
                )
            return method not in _NON_CHAIN_TERMINALS
    return False


def _resolve_callable(expr: str) -> object | None:
    parts = expr.split(".")
    obj, err = _resolve_root(parts[0])
    if err or obj is None:
        return None
    cur: object = obj
    for part in parts[1:]:
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _check_datachain_import(node: ast.ImportFrom, missing: set[str]) -> None:
    if not node.module or not node.module.startswith("datachain"):
        return
    try:
        mod = importlib.import_module(node.module)
    except ImportError:
        missing.add(node.module)
        return
    for alias in node.names:
        if alias.name == "*" or hasattr(mod, alias.name):
            continue
        try:
            importlib.import_module(f"{node.module}.{alias.name}")
        except ImportError:
            missing.add(f"{node.module}.{alias.name}")


def _collect_ast_symbols(source: str, missing: set[str]) -> None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            _check_datachain_import(node, missing)
        elif isinstance(node, ast.Call):
            _root_chain_call(node, missing)
            func_expr = ast.unparse(node.func)
            if _AST_CALL_RE.fullmatch(func_expr):
                _check_dotted_symbol(func_expr, missing)
                target = _resolve_callable(func_expr)
                if target is not None:
                    _check_call_keywords(target, node, func_expr, missing)
        elif isinstance(node, ast.Attribute):
            expr = ast.unparse(node)
            if _AST_CALL_RE.fullmatch(expr):
                _check_dotted_symbol(expr, missing)


def _collect_inline_symbols(text: str, missing: set[str]) -> None:
    for span in _inline_code_spans(text):
        for match in _REF_PATTERN.finditer(span):
            sym = match.group(1)
            end = match.end(1)
            if end < len(span) and span[end : end + 2] == ".*":
                continue
            _check_dotted_symbol(sym, missing)


def collect_skill_api_drift(docs: list[Path] | None = None) -> set[str]:
    missing: set[str] = set()
    for path in _skill_markdown_files() if docs is None else docs:
        text = path.read_text(encoding="utf-8")
        _collect_inline_symbols(text, missing)
        for block in _python_blocks(text):
            _collect_ast_symbols(block, missing)
    return missing


def _make_fake_skills_with_refs(tmp_path: Path) -> Path:
    skills_src = tmp_path / "skills_src"
    datachain_dir = skills_src / "datachain"
    (datachain_dir / "references" / "sub").mkdir(parents=True)
    (skills_src / "core").mkdir(parents=True)
    (skills_src / "core" / "SDK.md").write_text("# DataChain SDK Rules\n")
    placeholder = "{skill_dir}"
    (datachain_dir / "SKILL.md").write_text(
        "---\nname: datachain\ndescription: Test skill\n---\n"
        f"Read `{placeholder}/SDK.md` and `{placeholder}/references/a.md`.\n"
    )
    (datachain_dir / "references" / "a.md").write_text(
        f"Ref A in `{placeholder}/references/sub/b.md`.\n"
    )
    (datachain_dir / "references" / "sub" / "b.md").write_text("Nested ref B.\n")
    (datachain_dir / "references" / "sub" / "notes.txt").write_text("plain asset\n")
    return skills_src


def test_install_copies_nested_references_resolves_placeholders_and_cleans_stale(
    tmp_path: Path,
):
    skills_src = _make_fake_skills_with_refs(tmp_path)
    fake_home = tmp_path / "home"

    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert install_skills(skills=None, target="claude", local=False) == 0
        dest = fake_home / ".claude" / "skills" / "datachain"
        assert (dest / "references" / "a.md").read_text(
            encoding="utf-8"
        ) == f"Ref A in `{dest.as_posix()}/references/sub/b.md`.\n"
        assert (dest / "references" / "sub" / "b.md").read_text(
            encoding="utf-8"
        ) == "Nested ref B.\n"
        assert (dest / "references" / "sub" / "notes.txt").read_text(
            encoding="utf-8"
        ) == "plain asset\n"

        (skills_src / "datachain" / "references" / "sub" / "b.md").unlink()
        (skills_src / "datachain" / "references" / "sub" / "c.md").write_text(
            "Nested ref C.\n"
        )
        assert install_skills(skills=None, target="claude", local=False) == 0
        assert not (dest / "references" / "sub" / "b.md").exists()
        assert (dest / "references" / "sub" / "c.md").read_text(
            encoding="utf-8"
        ) == "Nested ref C.\n"

        assert uninstall_skills(skills=None, target="claude", local=False) == 0
        assert not dest.exists()


def test_install_rejects_symlink_path_traversal_in_references(tmp_path: Path):
    skills_src = _make_fake_skills_with_refs(tmp_path)
    outside = tmp_path / "secret.md"
    outside.write_text("secret")
    (skills_src / "datachain" / "references" / "escape.md").symlink_to(outside)
    fake_home = tmp_path / "home"

    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
        pytest.raises(ValueError, match="Refusing symlink"),
    ):
        install_skills(skills=None, target="claude", local=False)

    assert not (fake_home / ".claude" / "skills" / "datachain").exists()


def test_install_rejects_destination_reference_symlink(tmp_path: Path):
    skills_src = _make_fake_skills_with_refs(tmp_path)
    fake_home = tmp_path / "home"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    with (
        patch("datachain.cli.commands.skill._skills_src", return_value=skills_src),
        patch("pathlib.Path.home", return_value=fake_home),
    ):
        assert install_skills(skills=None, target="claude", local=False) == 0
        dest_sub = fake_home / ".claude" / "skills" / "datachain" / "references" / "sub"
        for item in dest_sub.iterdir():
            item.unlink()
        dest_sub.rmdir()
        dest_sub.symlink_to(outside_dir)

        with pytest.raises(ValueError, match="Refusing symlink"):
            install_skills(skills=None, target="claude", local=False)

    assert not (outside_dir / "b.md").exists()


def test_real_package_references_bundled_and_installed(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_home = tmp_path / "home"
    bundled_refs = sorted((_DATACHAIN_SKILL_DIR / "references").rglob("*.md"))
    assert {p.name for p in bundled_refs} == {
        "evals_and_checks.md",
        "query_operators.md",
        "robotics.md",
    }

    with patch("pathlib.Path.home", return_value=fake_home):
        assert install_skills(skills=None, target="claude", local=True) == 0

    installed_refs = tmp_path / ".claude" / "skills" / "datachain" / "references"
    assert {p.name for p in installed_refs.rglob("*.md")} == {
        p.name for p in bundled_refs
    }


def test_skill_markdown_links_syntax_and_guardrails():
    forbidden = (
        "DataChain.trace",
        ".trace(",
        "to_spans",
        "Polars",
        "Pixeltable",
        "l2_distance",
        "## Verification",
    )
    for path in _skill_markdown_files():
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token.lower() not in text.lower(), f"{path.name} contains {token!r}"
        for rel in re.findall(r"\{skill_dir\}/([^\s)`'\"]+)", text):
            if rel == "SDK.md":
                assert _SDK_MD.is_file()
            else:
                assert (_DATACHAIN_SKILL_DIR / rel).is_file(), (
                    f"{path.name} references missing {{skill_dir}}/{rel}"
                )
        for idx, block in enumerate(_python_blocks(text), start=1):
            ast.parse(block, filename=f"{path.name}#block{idx}")


def test_drift_checker_detects_missing_symbols_and_ignores_counterexamples(
    tmp_path: Path,
):
    bad_doc = tmp_path / "bad.md"
    bad_doc.write_text(
        "Use `dc.nonexistent_fn`, `DataChain.no_such_method`, `func.no_such_fn`.\n"
        "- ✗ `DataChain.from_csv('x')`\n"
        "```python\n"
        "dc.read_storage('s3://b/').merge(other, on='id', how='inner')\n"
        "```\n",
        encoding="utf-8",
    )
    missing = collect_skill_api_drift([bad_doc])
    assert missing == {
        "dc.nonexistent_fn",
        "DataChain.no_such_method",
        "func.no_such_fn",
        "DataChain.merge(how=)",
    }


def test_skill_api_references_exist():
    missing = collect_skill_api_drift()
    assert not missing, f"Missing or drifted API references: {sorted(missing)}"
