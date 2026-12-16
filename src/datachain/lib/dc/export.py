"""File export (``DataChain.to_storage()``) with union/Optional arm support."""

import os
from collections.abc import Generator as IteratorGenerator
from collections.abc import Iterable, Sequence
from contextlib import closing
from typing import TYPE_CHECKING, Any, Literal, cast

import sqlalchemy

from datachain.lib.file import EXPORT_FILES_MAX_THREADS, File, FileError, FileExporter
from datachain.lib.file import ExportPlacement as FileExportPlacement
from datachain.lib.schema.codec import make_arm_subset_reader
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
    """SQL expression reading ``field`` across one or more active union arms."""
    single = len(arms) == 1
    whens = []
    for arm in arms:
        child = arm.child(field)
        if child is None or (inherited_only and child.added_file_owner is None):
            continue
        if child.db_name not in cols:
            continue
        val = cols[child.db_name]
        if single or not arm.guards:
            return val
        whens.append((arm.presence_expr(cols), val))
    return sqlalchemy.case(*whens, else_=None) if whens else None


def _arm_needed_cols(arms: Sequence[SchemaNode], fields: Iterable[str]) -> set[str]:
    needed: set[str] = set()
    field_list = tuple(fields)
    for arm in arms:
        if len(arms) > 1 and (guard := arm.innermost_guard) is not None:
            needed.add(guard.tag_db_col)
        for name in field_list:
            if (child := arm.child(name)) is not None:
                needed.add(child.db_name)
    return needed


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


def _iter_export_files(
    chain: "DataChain", sig_node: SchemaNode, file_arms: Sequence[SchemaNode]
) -> IteratorGenerator[File, None, None]:
    if not sig_node.is_multiarm_union or len(file_arms) == len(sig_node.data_children):
        with closing(chain.to_iter(sig_node.dotted)) as rows_iter:
            for (file_obj,) in rows_iter:
                yield cast("File", file_obj)
        return

    db_cols, read_row = make_arm_subset_reader(
        sig_node, file_arms, chain.session.catalog, chain._settings.cache
    )
    with chain._query.ordered_select(*db_cols).as_iterable() as rows:
        for row in rows:
            if (obj := read_row(row)) is not None:
                yield cast("File", obj)


def _check_collisions(
    db: Any,
    subq: Any,
    file_arms: Sequence[SchemaNode],
    src_col: Any,
    pth_col: Any,
    output: str | os.PathLike[str],
    placement: FileExportPlacement,
) -> None:
    ver_col = _arm_field_expr(file_arms, "version", subq.c)
    etg_col = _arm_field_expr(file_arms, "etag", subq.c)
    if any(c is None for c in (src_col, pth_col, ver_col, etg_col)):
        return

    from datachain.client.fsspec import Client
    from datachain.client.local import FileClient

    is_local = Client.get_implementation(output) is FileClient
    proj = sqlalchemy.select(
        sqlalchemy.func.coalesce(src_col, "").label("src"),
        pth_col.label("pth"),
        sqlalchemy.func.coalesce(ver_col, "").label("ver"),
        sqlalchemy.func.coalesce(etg_col, "").label("etg"),
    ).subquery()
    src, pth, ver, etg = proj.c.src, proj.c.pth, proj.c.ver, proj.c.etg

    where = [pth.isnot(None), pth != ""]
    if is_local and placement != "etag":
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

    collision_stmt = (
        sqlalchemy.select(*select_cols)
        .where(*where)
        .group_by(*group_cols)
        .having(having)
        .limit(1)
    )
    if (row := next(iter(db.execute(collision_stmt)), None)) is not None:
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
    needed = _arm_needed_cols(
        file_arms, ("is_deleted", "source", "path", "version", "etag")
    )
    base_q = chain._query.apply_steps().select()
    narrow_cols = [c for c in base_q.selected_columns if c.name in needed]
    subq = (
        base_q.with_only_columns(*narrow_cols).subquery()
        if narrow_cols
        else base_q.subquery()
    )
    deleted_expr = _arm_field_expr(file_arms, "is_deleted", subq.c, inherited_only=True)
    if deleted_expr is None and not check_filename and not check_collision:
        return

    src_expr = _arm_field_expr(file_arms, "source", subq.c)
    pth_expr = _arm_field_expr(file_arms, "path", subq.c)

    if check_filename and pth_expr is not None:
        pth_sub = sqlalchemy.select(pth_expr.label("pth")).subquery()
        dup_stmt = (
            sqlalchemy.select(sqlalchemy.literal(1))
            .where(pth_sub.c.pth.isnot(None))
            .group_by(pathfunc.name(pth_sub.c.pth))
            .having(sqlalchemy.func.count() > 1)
            .limit(1)
        )
        if next(iter(db.execute(dup_stmt)), None) is not None:
            raise ValueError("Files with the same name found")

    if deleted_expr is not None:
        stmt = (
            sqlalchemy.select(
                sqlalchemy.literal("") if src_expr is None else src_expr,
                sqlalchemy.literal("") if pth_expr is None else pth_expr,
            )
            .where(deleted_expr == sqlalchemy.true())
            .limit(1)
        )
        if (deleted_row := next(iter(db.execute(stmt)), None)) is not None:
            raise FileError(
                "object was deleted", deleted_row[0] or "", deleted_row[1] or ""
            )

    if check_collision:
        _check_collisions(db, subq, file_arms, src_expr, pth_expr, output, placement)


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
        if (pred := sig_node.active_arms_filter(file_arms)) is not None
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
    with closing(_iter_export_files(export_chain, sig_node, file_arms)) as rows_iter:
        file_exporter.run(rows_iter, progress_bar)
