"""File export (``DataChain.to_storage()``) with union/Optional arm support."""

import os
from collections.abc import Sequence
from contextlib import closing
from typing import TYPE_CHECKING, Any, Literal, cast

import sqlalchemy

from datachain.lib.file import EXPORT_FILES_MAX_THREADS, File, FileError, FileExporter
from datachain.lib.file import ExportPlacement as FileExportPlacement
from datachain.lib.schema.graph import SchemaGraph, SchemaNode
from datachain.lib.schema.resolver import resolve_node
from datachain.lib.utils import DataChainParamsError
from datachain.progress import tqdm
from datachain.query.schema import Column
from datachain.sql.functions import path as pathfunc

if TYPE_CHECKING:
    from .datachain import DataChain


def _file_arms(node: SchemaNode) -> list[SchemaNode]:
    candidates = node.data_children if node.is_multiarm_union else (node,)
    return [
        c
        for c in candidates
        if c.model_cls is not None and issubclass(c.model_cls, File)
    ]


def _suggest_file_paths(node: SchemaNode) -> list[str]:
    return (
        [node.dotted]
        if _file_arms(node)
        else [p for c in node.data_children for p in _suggest_file_paths(c)]
    )


def _resolve_file_export_arms(
    graph: SchemaGraph, signal: str
) -> tuple[SchemaNode, list[SchemaNode]]:
    node = resolve_node(graph, signal)
    if arms := _file_arms(node):
        return node, arms
    suggestions = _suggest_file_paths(node)
    hint = f"; did you mean {', '.join(suggestions)}?" if suggestions else ""
    raise DataChainParamsError(f"Signal '{signal}' is not a file{hint}")


def _arm_field_expr(
    arms: Sequence[SchemaNode],
    field: str,
    cols: Any,
    *,
    inherited_only: bool = False,
) -> Any:
    whens = []
    for arm in arms:
        child = arm.child(field)
        if (
            child is None
            or (inherited_only and child.added_file_owner is None)
            or child.db_name not in cols
        ):
            continue
        val = cols[child.db_name]
        if not arm.guards or (len(arms) == 1 and not arm.guards[-1].is_multiarm):
            return val
        whens.append((arm.presence_expr(cols), val))
    return sqlalchemy.case(*whens, else_=None) if whens else None


def _etag_ext_expr(pth: Any) -> Any:
    """Match ``PurePosixPath(path).suffix.lstrip('.')`` for dotfiles."""
    ext = pathfunc.file_ext(pth)
    return sqlalchemy.case(
        (
            sqlalchemy.and_(
                ext != "",
                ~pathfunc.name(pth).like("..%"),
                pathfunc.file_stem(pth) == "",
            ),
            "",
        ),
        else_=ext,
    )


def _export_filter(
    sig_node: SchemaNode, file_arms: Sequence[SchemaNode]
) -> sqlalchemy.ColumnElement[bool] | None:
    preds: list[sqlalchemy.ColumnElement[bool]] = (
        [sig_node.presence_expr()]
        if sig_node.guards or sig_node.is_multiarm_union
        else []
    )
    if sig_node.is_multiarm_union and (
        other := [c for c in sig_node.data_children if c not in file_arms]
    ):
        is_other = sqlalchemy.or_(*(c.presence_expr() for c in other))
        preds.append(~sqlalchemy.func.coalesce(is_other, sqlalchemy.false()))
    if not preds:
        return None
    return preds[0] if len(preds) == 1 else sqlalchemy.and_(*preds)


def _preflight_exprs(
    file_arms: Sequence[SchemaNode], cols: Any
) -> tuple[Any, Any, Any, Any, Any]:
    return (
        _arm_field_expr(file_arms, "is_deleted", cols, inherited_only=True),
        _arm_field_expr(file_arms, "source", cols),
        _arm_field_expr(file_arms, "path", cols),
        _arm_field_expr(file_arms, "version", cols),
        _arm_field_expr(file_arms, "etag", cols),
    )


def _check_collisions(
    db: Any,
    proj: Any,
    output: str | os.PathLike[str],
    placement: FileExportPlacement,
) -> None:
    from datachain.client.fsspec import Client
    from datachain.client.local import FileClient

    src, pth, ver, etg = proj.c.src, proj.c.pth, proj.c.ver, proj.c.etg
    where = [pth.isnot(None), pth != ""]
    if Client.get_implementation(output) is FileClient and placement != "etag":
        where.append(~pth.contains("//"))

    base_diff = (sqlalchemy.func.min(src) != sqlalchemy.func.max(src)) | (
        sqlalchemy.func.min(ver) != sqlalchemy.func.max(ver)
    )
    if placement == "fullpath":
        dest_src = sqlalchemy.case((src.like("file://%"), ""), else_=src)
        select_cols: tuple[Any, ...] = (sqlalchemy.func.min(src), pth)
        group_cols: tuple[Any, ...] = (dest_src, pth)
        having = base_diff | (sqlalchemy.func.min(etg) != sqlalchemy.func.max(etg))
    elif placement == "etag":
        select_cols = (etg, sqlalchemy.func.min(pth))
        group_cols = (etg, _etag_ext_expr(pth))
        having = base_diff | (sqlalchemy.func.min(pth) != sqlalchemy.func.max(pth))
    else:
        select_cols = (pth,)
        group_cols = (pth,)
        having = base_diff | (sqlalchemy.func.min(etg) != sqlalchemy.func.max(etg))

    stmt = (
        sqlalchemy.select(*select_cols)
        .where(*where)
        .group_by(*group_cols)
        .having(having)
        .limit(1)
    )
    if (row := next(iter(db.execute(stmt)), None)) is not None:
        if placement == "fullpath":
            dest = File(source=row[0] or "", path=row[1])._get_destination_suffix(
                placement
            )
        elif placement == "etag":
            dest = File(path=row[1] or "", etag=row[0] or "")._get_destination_suffix(
                placement
            )
        else:
            dest = str(row[0]).lstrip("/")
        raise ValueError(f"Multiple files map to the same destination path: '{dest}'")


def _preflight(
    chain: "DataChain",
    file_arms: Sequence[SchemaNode],
    output: str | os.PathLike[str],
    placement: FileExportPlacement,
) -> None:
    check_filename = placement == "filename"
    check_collision = placement in ("filepath", "fullpath", "etag")
    db = chain._query.catalog.warehouse.db
    base_q = chain._query.apply_steps().select()
    base_cols = {c.name: c for c in base_q.selected_columns}
    raw_exprs = _preflight_exprs(file_arms, base_cols)
    if raw_exprs[0] is None and not check_filename and not check_collision:
        return
    needed = {
        el.name
        for expr in raw_exprs
        if expr is not None
        for el in sqlalchemy.sql.visitors.iterate(expr)
        if isinstance(el, sqlalchemy.sql.elements.ColumnClause)
    }
    narrow = [c for c in base_q.selected_columns if c.name in needed]
    subq = base_q.with_only_columns(*narrow).subquery() if narrow else base_q.subquery()
    del_e, src_e, pth_e, ver_e, etg_e = _preflight_exprs(file_arms, subq.c)
    cols = [
        sqlalchemy.func.coalesce(src_e, "").label("src")
        if src_e is not None
        else sqlalchemy.literal("").label("src"),
        (pth_e if pth_e is not None else sqlalchemy.literal("")).label("pth"),
    ]
    if ver_e is not None:
        cols.append(sqlalchemy.func.coalesce(ver_e, "").label("ver"))
    if etg_e is not None:
        cols.append(sqlalchemy.func.coalesce(etg_e, "").label("etg"))
    if del_e is not None:
        cols.append(del_e.label("deleted"))
    proj = sqlalchemy.select(*cols).subquery()

    if check_filename and pth_e is not None:
        dup_stmt = (
            sqlalchemy.select(sqlalchemy.literal(1))
            .where(proj.c.pth.isnot(None))
            .group_by(pathfunc.name(proj.c.pth))
            .having(sqlalchemy.func.count() > 1)
            .limit(1)
        )
        if next(iter(db.execute(dup_stmt)), None) is not None:
            raise ValueError("Files with the same name found")

    if del_e is not None:
        del_stmt = (
            sqlalchemy.select(proj.c.src, proj.c.pth)
            .where(proj.c.deleted == sqlalchemy.true())
            .limit(1)
        )
        if (row := next(iter(db.execute(del_stmt)), None)) is not None:
            raise FileError("object was deleted", row[0] or "", row[1] or "")

    if check_collision and all(e is not None for e in (src_e, pth_e, ver_e, etg_e)):
        _check_collisions(db, proj, output, placement)


def export_to_storage(
    chain: "DataChain",
    output: str | os.PathLike[str],
    signal: str | Column = "file",
    placement: FileExportPlacement = "fullpath",
    link_type: Literal["copy", "symlink"] = "copy",
    num_threads: int | None = EXPORT_FILES_MAX_THREADS,
    anon: bool | None = None,
    client_config: dict | None = None,
) -> None:
    """Validate and export files from ``signal`` (including union/Optional arms)."""
    sig_name = chain._signal_names((signal,), "to_storage()")[0]
    sig_node, file_arms = _resolve_file_export_arms(
        chain.signals_schema.graph, sig_name
    )
    select_root = chain.signals_schema.graph.multiarm_root_for(sig_node) or sig_node
    export_chain = (
        chain._evolve(query=chain._query.filter(pred))
        if (pred := _export_filter(sig_node, file_arms)) is not None
        else chain
    )
    if set(export_chain.signals_schema.values) - {select_root.dotted, "sys"}:
        export_chain = export_chain.select(select_root.dotted)
        sig_node, file_arms = _resolve_file_export_arms(
            export_chain.signals_schema.graph, sig_node.dotted
        )
    export_chain = export_chain.persist()
    count = export_chain.count()
    if count == 0:
        return

    _preflight(export_chain, file_arms, output, placement)

    if anon is not None:
        client_config = (client_config or {}) | {"anon": anon}

    progress_bar = tqdm(
        desc=f"Exporting files to {output}: ",
        unit=" files",
        unit_scale=True,
        unit_divisor=10,
        total=count,
        leave=False,
    )
    file_exporter = FileExporter(
        output,
        placement,
        chain._settings.cache if chain._settings else False,
        link_type,
        max_threads=num_threads or 1,
        client_config=client_config,
    )
    with closing(export_chain.to_iter(sig_node.dotted)) as rows_iter:
        file_exporter.run((cast("File", row[0]) for row in rows_iter), progress_bar)
