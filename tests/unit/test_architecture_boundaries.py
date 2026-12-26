"""Mechanical architecture boundary checks for Milestone 1 layering.

Enforces:
- ``datachain.lib.schema.*`` and ``datachain.lib.signal_schema`` are pure
  Python L1 (zero SQLAlchemy, fsspec, File, query, func, or operation imports
  — both top-level and lazy).
- ``datachain.query.schema_sql`` only depends downward (no func, dataset, File,
  or high-level operation imports).
- ``File._ADDED_COLUMNS`` is never referenced outside File modules.
- High-level operations (``lib/dc/``, ``diff/``, ``delta.py``) never inspect
  ``_type_tag`` / ``is_type_tag`` / ``TYPE_TAG_FIELD`` directly.
- Zero runtime import cycles (top-level or lazy) involve L0/L1 or protected modules.
"""

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "datachain"


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_type_checking_if(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _resolve_from(node: ast.ImportFrom, pkg_parts: list[str]) -> str:
    if node.level == 0:
        return node.module or ""
    base = pkg_parts[: len(pkg_parts) - node.level + 1]
    if node.module:
        base = [*base, *node.module.split(".")]
    return ".".join(base)


def _collect_imports(
    stmts: list[ast.stmt],
    pkg_parts: list[str],
    out: set[str],
    *,
    recurse: bool,
) -> None:
    for stmt in stmts:
        if _is_type_checking_if(stmt):
            continue
        if isinstance(stmt, ast.Import):
            out.update(a.name for a in stmt.names)
        elif isinstance(stmt, ast.ImportFrom):
            target = _resolve_from(stmt, pkg_parts)
            if target:
                out.add(target)
            out.update(
                f"{target}.{a.name}" if target else a.name
                for a in stmt.names
                if a.name != "*"
            )
        elif recurse:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    _collect_imports([child], pkg_parts, out, recurse=True)
                elif hasattr(child, "body") and isinstance(child.body, list):
                    _collect_imports(child.body, pkg_parts, out, recurse=True)


def _runtime_imports(path: Path, *, top_level_only: bool = False) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mod = _module_name(path)
    pkg_parts = mod.split(".") if path.name == "__init__.py" else mod.split(".")[:-1]
    imports: set[str] = set()
    _collect_imports(tree.body, pkg_parts, imports, recurse=not top_level_only)
    return imports


def _matches_prefix(mod: str, prefixes: tuple[str, ...]) -> bool:
    return any(mod == p or mod.startswith(f"{p}.") for p in prefixes)


def test_error_module_is_pure_l0() -> None:
    err_path = SRC_ROOT / "error.py"
    forbidden = ("sqlalchemy", "pydantic", "fsspec", "datachain")
    violations = [
        imp
        for imp in sorted(_runtime_imports(err_path))
        if _matches_prefix(imp, forbidden)
    ]
    assert not violations, f"error.py must be pure L0 (no upward imports): {violations}"


def test_schema_package_is_pure_python() -> None:
    forbidden = (
        "sqlalchemy",
        "fsspec",
        "datachain.sql",
        "datachain.query",
        "datachain.func",
        "datachain.lib.file",
        "datachain.lib.dc",
        "datachain.diff",
        "datachain.delta",
        "datachain.data_storage",
    )
    violations: list[str] = []
    l1_files = [
        *sorted((SRC_ROOT / "lib" / "schema").glob("*.py")),
        SRC_ROOT / "lib" / "signal_schema.py",
    ]
    for path in l1_files:
        for imp in sorted(_runtime_imports(path)):
            if _matches_prefix(imp, forbidden):
                violations.append(f"{path.relative_to(SRC_ROOT)} -> {imp}")
    assert not violations, f"Pure L1 schema boundary violations: {violations}"


def test_schema_sql_bridge_depends_only_downward() -> None:
    forbidden = (
        "datachain.func",
        "datachain.query.dataset",
        "datachain.lib.file",
        "datachain.lib.dc",
        "datachain.diff",
        "datachain.delta",
        "datachain.data_storage",
    )
    for bridge_rel in (
        "query/schema_sql.py",
        "query/file_export.py",
    ):
        path = SRC_ROOT / bridge_rel
        violations = [
            imp
            for imp in sorted(_runtime_imports(path))
            if _matches_prefix(imp, forbidden)
        ]
        assert not violations, f"{bridge_rel} upward imports: {violations}"


def test_signal_schema_no_top_level_file_import_or_added_columns_leak() -> None:
    sig_path = SRC_ROOT / "lib" / "signal_schema.py"
    top_imports = _runtime_imports(sig_path, top_level_only=True)
    assert not any(
        _matches_prefix(imp, ("datachain.lib.file",)) for imp in top_imports
    ), "signal_schema.py must not import datachain.lib.file at module import time"

    check_dirs = (
        SRC_ROOT / "lib" / "schema",
        SRC_ROOT / "lib" / "dc",
        SRC_ROOT / "query",
        SRC_ROOT / "func",
        SRC_ROOT / "diff",
    )
    check_files = [
        sig_path,
        SRC_ROOT / "delta.py",
        *(p for d in check_dirs for p in sorted(d.rglob("*.py"))),
    ]
    leaks = [
        str(p.relative_to(SRC_ROOT))
        for p in check_files
        if "File._ADDED_COLUMNS" in p.read_text(encoding="utf-8")
    ]
    assert not leaks, (
        f"Direct File._ADDED_COLUMNS references outside File modules: {leaks}"
    )

    for file_mod in (SRC_ROOT / "lib" / "file.py", SRC_ROOT / "lib" / "file_export.py"):
        assert not any(
            _matches_prefix(imp, ("datachain.lib.dc.to_storage",))
            for imp in _runtime_imports(file_mod)
        ), f"{file_mod.relative_to(SRC_ROOT)} must not import lib.dc.to_storage"

    widening = SRC_ROOT / "lib" / "dc" / "schema_widening.py"
    widening_imps = _runtime_imports(widening)
    assert not any(
        _matches_prefix(imp, ("sqlalchemy", "datachain.lib.file"))
        for imp in widening_imps
    ), f"schema_widening.py must not import sqlalchemy or lib.file: {widening_imps}"
    assert "dialect.name" not in widening.read_text(encoding="utf-8"), (
        "schema_widening.py must delegate dialect null lowering to query/schema_sql.py"
    )


def test_no_discriminator_leakage_in_operations() -> None:
    op_files = [
        *sorted((SRC_ROOT / "lib" / "dc").glob("*.py")),
        *sorted((SRC_ROOT / "diff").glob("*.py")),
        SRC_ROOT / "delta.py",
    ]
    forbidden_names = {"is_type_tag", "TYPE_TAG_FIELD"}
    violations: list[str] = []
    for path in op_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_names:
                violations.append(
                    f"{path.relative_to(SRC_ROOT)}:{node.lineno} name {node.id}"
                )
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                violations.append(
                    f"{path.relative_to(SRC_ROOT)}:{node.lineno} attr .{node.attr}"
                )
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "_type_tag" in node.value
                # Ignore module/function/class docstrings
                and not _is_docstring_constant(tree, node)
            ):
                violations.append(
                    f"{path.relative_to(SRC_ROOT)}:{node.lineno} literal {node.value!r}"
                )
    assert not violations, f"Discriminator leaks in operations: {violations}"

    diff_forbidden = {
        "ArmGuard",
        "tag_node",
        "tagged_roots",
        "enclosing_guard",
        "guard_predicate",
        "optional_tag_expr",
    }
    diff_leaks: list[str] = []
    for path in sorted((SRC_ROOT / "diff").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in diff_forbidden:
                diff_leaks.append(f"{path.name}:{node.lineno} {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in diff_forbidden:
                diff_leaks.append(f"{path.name}:{node.lineno} .{node.attr}")
    assert not diff_leaks, f"diff/ must delegate tag/guard logic to L1/L2: {diff_leaks}"


def _is_docstring_constant(tree: ast.AST, target: ast.Constant) -> bool:
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and node.body[0].value is target
        ):
            return True
    return False


def test_func_and_sa_compat_boundaries() -> None:
    sa_compat = SRC_ROOT / "sql" / "sa_compat.py"
    frame_tokens = ("FrameClause", "lower_type", "upper_type")
    frame_leaks = [
        str(p.relative_to(SRC_ROOT))
        for p in sorted(SRC_ROOT.rglob("*.py"))
        if p != sa_compat
        and any(tok in p.read_text(encoding="utf-8") for tok in frame_tokens)
    ]
    assert not frame_leaks, (
        f"SQLAlchemy 2.0/2.1 frame internals outside sql/sa_compat.py: {frame_leaks}"
    )

    compiles_in_func = [
        str(p.relative_to(SRC_ROOT))
        for p in sorted((SRC_ROOT / "func").glob("*.py"))
        if "@compiles" in p.read_text(encoding="utf-8")
    ]
    assert not compiles_in_func, (
        f"Dialect @compiles hooks belong in datachain.sql, not func: {compiles_in_func}"
    )

    assert not any(
        _matches_prefix(imp, ("sqlalchemy",))
        for imp in _runtime_imports(SRC_ROOT / "lib" / "dc" / "group_by.py")
    ), "lib/dc/group_by.py must use func.window.inspect_expr instead of SQLAlchemy"

    assert not any(
        _matches_prefix(imp, ("sqlalchemy", "datachain.sql"))
        for imp in _runtime_imports(SRC_ROOT / "lib" / "dc" / "to_storage.py")
    ), "lib/dc/to_storage.py must delegate SQL preflight to query/file_export.py"


def test_schema_package_has_no_import_cycles() -> None:
    all_files = sorted(SRC_ROOT.rglob("*.py"))
    mods = {_module_name(p): p for p in all_files}
    graph: dict[str, set[str]] = {}
    for mod, path in mods.items():
        edges: set[str] = set()
        for imp in _runtime_imports(path):
            cur = imp
            while cur:
                if cur in mods and cur != mod:
                    edges.add(cur)
                    break
                cur = cur.rpartition(".")[0]
        graph[mod] = edges

    # Tarjan's strongly connected components
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph.get(v, ()):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for m in sorted(graph):
        if m not in indices:
            strongconnect(m)

    protected_prefixes = (
        "datachain.lib.schema",
        "datachain.lib.signal_schema",
        "datachain.error",
        "datachain.func",
        "datachain.sql.sa_compat",
        "datachain.query.merge_validate",
        "datachain.query.projection",
        "datachain.query.file_export",
        "datachain.data_storage.codec",
    )
    bad_cycles = [
        comp
        for comp in sccs
        if any(_matches_prefix(m, protected_prefixes) for m in comp)
    ]
    assert not bad_cycles, (
        f"Runtime import cycles involving protected modules: {bad_cycles}"
    )
