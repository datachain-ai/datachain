"""Mechanical architecture boundary checks for the L0-L4 schema layering."""

import ast
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "datachain"


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC_ROOT.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _is_type_checking(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
        isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
    )


def _resolve_from(node: ast.ImportFrom, pkg: list[str]) -> str:
    if node.level == 0:
        return node.module or ""
    base = pkg[: len(pkg) - node.level + 1]
    return ".".join([*base, *(node.module.split(".") if node.module else ())])


def _collect_imports(stmts: list[ast.stmt], pkg: list[str], out: set[str]) -> None:
    for stmt in stmts:
        if _is_type_checking(stmt):
            continue
        if isinstance(stmt, ast.Import):
            out.update(a.name for a in stmt.names)
        elif isinstance(stmt, ast.ImportFrom):
            target = _resolve_from(stmt, pkg)
            if target:
                out.add(target)
            out.update(
                f"{target}.{a.name}" if target else a.name
                for a in stmt.names
                if a.name != "*"
            )
        else:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    _collect_imports([child], pkg, out)
                elif isinstance(body := getattr(child, "body", None), list):
                    _collect_imports(body, pkg, out)


def _runtime_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    mod = _module_name(path)
    pkg = mod.split(".") if path.name == "__init__.py" else mod.split(".")[:-1]
    out: set[str] = set()
    _collect_imports(tree.body, pkg, out)
    return out


def _matches(mod: str, prefixes: tuple[str, ...]) -> bool:
    return any(mod == p or mod.startswith(f"{p}.") for p in prefixes)


def _paths(globs: tuple[str, ...]) -> list[Path]:
    return [
        p
        for g in globs
        for p in (sorted(SRC_ROOT.glob(g)) if "*" in g else [SRC_ROOT / g])
    ]


IMPORT_RULES: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    (
        "L0 error.py",
        ("error.py",),
        ("sqlalchemy", "pydantic", "fsspec", "datachain"),
    ),
    (
        "L1 pure Python schema",
        ("lib/schema/*.py", "lib/signal_schema.py"),
        (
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
        ),
    ),
    (
        "L2/L3 schema bridges",
        ("query/schema_sql.py", "query/file_export.py"),
        (
            "datachain.func",
            "datachain.query.dataset",
            "datachain.lib.file",
            "datachain.lib.dc",
            "datachain.diff",
            "datachain.delta",
            "datachain.data_storage",
        ),
    ),
    (
        "L2 expression binding",
        ("func/binder.py", "func/window.py"),
        (
            "datachain.query.dataset",
            "datachain.lib.file",
            "datachain.lib.dc",
            "datachain.diff",
            "datachain.delta",
            "datachain.data_storage",
        ),
    ),
    (
        "File modules downward",
        ("lib/file.py", "lib/file_export.py"),
        ("datachain.lib.dc.to_storage",),
    ),
    (
        "schema_widening L4",
        ("lib/dc/schema_widening.py",),
        ("sqlalchemy", "datachain.lib.file"),
    ),
    (
        "group_by L4",
        ("lib/dc/group_by.py",),
        ("sqlalchemy",),
    ),
    (
        "to_storage L4",
        ("lib/dc/to_storage.py",),
        ("sqlalchemy", "datachain.sql"),
    ),
]


@pytest.mark.parametrize(
    ("rule", "globs", "forbidden"),
    IMPORT_RULES,
    ids=[r[0] for r in IMPORT_RULES],
)
def test_layer_import_boundaries(
    rule: str,
    globs: tuple[str, ...],
    forbidden: tuple[str, ...],
) -> None:
    violations = [
        f"{p.relative_to(SRC_ROOT)} -> {imp}"
        for p in _paths(globs)
        for imp in sorted(_runtime_imports(p))
        if _matches(imp, forbidden)
    ]
    assert not violations, f"{rule} boundary violations: {violations}"


def test_source_token_and_tag_boundaries() -> None:
    op_files = _paths(("lib/dc/*.py", "diff/*.py", "delta.py"))
    tag_violations: list[str] = []
    for path in op_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings = {
            n.body[0].value
            for n in ast.walk(tree)
            if isinstance(
                n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and n.body
            and isinstance(n.body[0], ast.Expr)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Name)
                and node.id in {"is_type_tag", "TYPE_TAG_FIELD"}
            ) or (
                isinstance(node, ast.Attribute)
                and node.attr in {"is_type_tag", "TYPE_TAG_FIELD"}
            ):
                tag_violations.append(f"{path.relative_to(SRC_ROOT)}:{node.lineno}")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "_type_tag" in node.value
                and node not in docstrings
            ):
                tag_violations.append(
                    f"{path.relative_to(SRC_ROOT)}:{node.lineno} {node.value!r}"
                )
    assert not tag_violations, f"Tag leaks in operations: {tag_violations}"

    diff_forbidden = {
        "ArmGuard",
        "tag_node",
        "tagged_roots",
        "enclosing_guard",
        "guard_predicate",
        "optional_tag_expr",
    }
    diff_leaks = [
        f"{p.name}:{n.lineno}"
        for p in _paths(("diff/*.py",))
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        if (isinstance(n, ast.Name) and n.id in diff_forbidden)
        or (isinstance(n, ast.Attribute) and n.attr in diff_forbidden)
    ]
    assert not diff_leaks, f"diff/ must delegate tag/guard logic: {diff_leaks}"

    check_files = _paths(
        (
            "lib/signal_schema.py",
            "delta.py",
            "lib/schema/**/*.py",
            "lib/dc/**/*.py",
            "query/**/*.py",
            "func/**/*.py",
            "diff/**/*.py",
        )
    )
    added_leaks = [
        str(p.relative_to(SRC_ROOT))
        for p in check_files
        if "File._ADDED_COLUMNS" in p.read_text(encoding="utf-8")
    ]
    assert not added_leaks, f"File._ADDED_COLUMNS leaks: {added_leaks}"

    assert "dialect.name" not in (
        SRC_ROOT / "lib" / "dc" / "schema_widening.py"
    ).read_text(encoding="utf-8")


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


def test_schema_package_has_no_import_cycles() -> None:
    mods = {_module_name(p): p for p in sorted(SRC_ROOT.rglob("*.py"))}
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

    protected = (
        "datachain.lib.schema",
        "datachain.lib.signal_schema",
        "datachain.error",
        "datachain.func",
        "datachain.sql.sa_compat",
        "datachain.query.merge_validate",
        "datachain.query.file_export",
        "datachain.data_storage.codec",
    )
    bad_cycles = [c for c in sccs if any(_matches(m, protected) for m in c)]
    assert not bad_cycles, f"Runtime import cycles: {bad_cycles}"
