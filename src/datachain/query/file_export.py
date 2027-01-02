"""L3 SQL preflight queries for ``DataChain.to_storage()``."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import sqlalchemy

from datachain.lib.schema.graph import SchemaNode
from datachain.query.schema_sql import node_presence_expr
from datachain.sql.functions import path as pathfunc
from datachain.sql.functions import string as stringfunc
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.lib.file_export import ExportPlacement
    from datachain.query.dataset import DatasetQuery


def active_arms_predicate(
    sig_node: SchemaNode, arms: Sequence[SchemaNode]
) -> sqlalchemy.ColumnElement[bool] | None:
    """SQL predicate keeping rows where one of ``arms`` is active on ``sig_node``."""
    if not (sig_node.guards or sig_node.is_multiarm_union):
        return None
    preds = [node_presence_expr(arm) for arm in arms]
    return preds[0] if len(preds) == 1 else sqlalchemy.or_(*preds)


def _coalesce_arm_field(
    arms: Sequence[SchemaNode],
    field: str,
    cols: Any,
    *,
    inherited_only: bool = False,
) -> Any:
    """SQL expression extracting ``field`` from whichever model arm is active."""
    whens = []
    for arm in arms:
        child = arm.children_by_name.get(field)
        if (
            child is None
            or (inherited_only and child.added_file_owner is None)
            or child.db_name not in cols
        ):
            continue
        val = cols[child.db_name]
        if len(arms) == 1:
            return val
        whens.append((node_presence_expr(arm, cols), val))
    return sqlalchemy.case(*whens, else_=None) if whens else None


def _norm_basename_expr(pth: Any) -> Any:
    """SQL equivalent of ``PurePosixPath(path).name``."""
    cleaned = stringfunc.regexp_replace(pth, r"(/\.?)+$", "")
    name = pathfunc.name(cleaned)
    return sqlalchemy.case((name == ".", ""), else_=name)


def _dest_suffix_expr(src: Any, pth: Any, placement: "ExportPlacement") -> Any:
    """SQL equivalent of ``File._get_destination_suffix`` for filepath/fullpath."""
    clean_pth = stringfunc.regexp_replace(pth, "^/+", "")
    if placement == "filepath":
        return clean_pth
    netloc = stringfunc.regexp_replace(
        stringfunc.regexp_replace(src, "^[^:]+://", ""), "[/?#].*$", ""
    )
    return sqlalchemy.case(
        (
            sqlalchemy.and_(
                src.like("%://%"),
                ~sqlalchemy.func.lower(src).like("file://%"),
                netloc != "",
            ),
            netloc.concat("/").concat(clean_pth),
        ),
        else_=clean_pth,
    )


def _fetch_first(warehouse: Any, stmt: Any) -> Any:
    with safe_closing(warehouse.execute(stmt)) as rows:
        return next(iter(rows), None)


def _check_filename_collisions(
    warehouse: Any,
    subq: Any,
    *,
    is_local: bool,
    case_insensitive: bool,
    relpath_key: Callable[[str], str],
) -> None:
    pth = subq.c.pth
    name_expr = _norm_basename_expr(pth)
    group_expr = sqlalchemy.func.lower(name_expr) if case_insensitive else name_expr
    dup_stmt = (
        sqlalchemy.select(sqlalchemy.literal(1))
        .select_from(subq)
        .where(pth.isnot(None))
        .group_by(group_expr)
        .having(sqlalchemy.func.count() > 1)
        .limit(1)
    )
    if _fetch_first(warehouse, dup_stmt) is not None:
        raise ValueError("Files with the same name found")

    if not is_local:
        return

    # ClickHouse lower() is ASCII-only and SQL does not normalize Unicode (NFC/NFD);
    # only check Python canonical keys when non-ASCII basenames exist.
    non_ascii_stmt = (
        sqlalchemy.select(sqlalchemy.literal(1))
        .select_from(subq)
        .where(
            pth.isnot(None),
            stringfunc.regexp_replace(name_expr, "[ -~]+", "") != "",
        )
        .limit(1)
    )
    if _fetch_first(warehouse, non_ascii_stmt) is None:
        return

    names_stmt = sqlalchemy.select(name_expr).select_from(subq).where(pth.isnot(None))
    seen: set[str] = set()
    with safe_closing(warehouse.execute(names_stmt)) as rows:
        for (name,) in rows:
            key = relpath_key(str(name))
            if key in seen:
                raise ValueError("Files with the same name found")
            seen.add(key)


def _check_destination_collisions(
    warehouse: Any,
    proj: Any,
    *,
    is_local: bool,
    placement: "ExportPlacement",
) -> None:
    src, pth, ver, etg = proj.c.src, proj.c.pth, proj.c.ver, proj.c.etg
    dest_expr = _dest_suffix_expr(src, pth, placement)
    where = [pth.isnot(None), pth != ""]
    if is_local:
        where.append(~dest_expr.contains("//"))

    id_cols = (
        src,
        pth,
        ver,
        etg,
        *((sqlalchemy.func.nullif(proj.c.md5, ""),) if "md5" in proj.c else ()),
    )
    has_conflict = sqlalchemy.or_(
        *(sqlalchemy.func.min(c) != sqlalchemy.func.max(c) for c in id_cols)
    )
    dest_col = dest_expr.label("_dest")
    stmt = (
        sqlalchemy.select(dest_col)
        .where(*where)
        .group_by(dest_col)
        .having(has_conflict)
        .limit(1)
    )
    if (row := _fetch_first(warehouse, stmt)) is not None:
        raise ValueError(f"Multiple files map to the same destination path: '{row[0]}'")


def preflight_file_export_sql(
    query: "DatasetQuery",
    file_arms: Sequence[SchemaNode],
    placement: "ExportPlacement",
    *,
    is_local: bool,
    case_insensitive: bool,
    relpath_key: Callable[[str], str],
) -> tuple[str, str] | None:
    """Run SQL filename/destination collision and deleted-object preflight checks.

    Raises ``ValueError`` on filename or destination collisions.
    Returns ``(source, path)`` of the first deleted file if any, else ``None``.
    """
    check_filename = placement == "filename"
    check_collision = placement in ("filepath", "fullpath")
    has_deleted = any(
        (c := arm.children_by_name.get("is_deleted")) is not None
        and c.added_file_owner is not None
        for arm in file_arms
    )
    if not (check_filename or check_collision or has_deleted):
        return None
    field_specs = (
        ("src", "source", False),
        ("pth", "path", False),
        *(
            (("ver", "version", False), ("etg", "etag", False), ("md5", "md5", True))
            if check_collision
            else ()
        ),
        ("deleted", "is_deleted", True),
    )
    needed = {
        child.db_name
        for arm in file_arms
        for _, field, inherited in field_specs
        if (child := arm.children_by_name.get(field)) is not None
        and (not inherited or child.added_file_owner is not None)
    }
    if len(file_arms) > 1:
        needed.update(p[0] for arm in file_arms if (p := arm.presence) is not None)
    if not needed:
        return None

    warehouse = query.catalog.warehouse
    try:
        subq = query.apply_steps().select(needed).subquery()
        exprs = {
            alias: _coalesce_arm_field(
                file_arms, field, subq.c, inherited_only=inherited
            )
            for alias, field, inherited in field_specs
        }
        del_e = exprs.pop("deleted")
        if del_e is None and not check_filename and not check_collision:
            return None

        cols = [
            (
                sqlalchemy.func.coalesce(e, "")
                if alias != "pth" and e is not None
                else (e if e is not None else sqlalchemy.literal(""))
            ).label(alias)
            for alias, e in exprs.items()
            if alias in ("src", "pth") or e is not None
        ]
        if del_e is not None:
            cols.append(del_e.label("deleted"))
        proj = sqlalchemy.select(*cols).subquery()

        if check_filename and exprs["pth"] is not None:
            _check_filename_collisions(
                warehouse,
                proj,
                is_local=is_local,
                case_insensitive=case_insensitive,
                relpath_key=relpath_key,
            )

        if del_e is not None:
            stmt = (
                sqlalchemy.select(proj.c.src, proj.c.pth)
                .where(proj.c.deleted == sqlalchemy.true())
                .limit(1)
            )
            if (deleted_row := _fetch_first(warehouse, stmt)) is not None:
                return deleted_row[0] or "", deleted_row[1] or ""

        if check_collision and all(
            exprs[k] is not None for k in ("src", "pth", "ver", "etg")
        ):
            _check_destination_collisions(
                warehouse, proj, is_local=is_local, placement=placement
            )
        return None
    finally:
        query.cleanup()
