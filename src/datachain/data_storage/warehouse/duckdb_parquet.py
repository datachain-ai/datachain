"""DuckDB implementation of ``AbstractWarehouse.insert_native_files``."""

import logging
import os
import threading
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy import Table, func
from sqlalchemy.ext.compiler import compiles

from datachain.error import DataChainError
from datachain.lib.parquet_urls import redact_url_secrets
from datachain.lib.settings import SettingsError
from datachain.sql import types as dc_types
from datachain.sql.duckdb.base import DeriveSysRand, sql_str_literal

if TYPE_CHECKING:
    from datachain.data_storage.warehouse.duckdb import DuckDBWarehouse
    from datachain.lib.arrow_native import FileScanPlan
    from datachain.query.parquet import FileScanBatch

logger = logging.getLogger("datachain")

HTTPFS_ENV_VAR = "DATACHAIN_DUCKDB_HTTPFS"
_HTTPFS_MODES = frozenset({"auto", "off", "install"})
_HTTP_SECRET_NAME = "__dc_http_hdr"  # noqa: S105
_HTTPFS_UNAVAILABLE_MSG = (
    "DuckDB remote reader unavailable; using slower fallback reader."
)
_HTTPFS_STATE_LOCK = threading.Lock()
_HTTPFS_STATE: dict[str, bool] = {"warned": False, "install_failed": False}


def _is_interrupt(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "InterruptException" or (
        isinstance(exc, RuntimeError) and "Query interrupted" in str(exc)
    )


def _warn_httpfs_unavailable(
    *, mark_install_failed: bool = False, emit_warning: bool = True
) -> None:
    emit = False
    with _HTTPFS_STATE_LOCK:
        if mark_install_failed:
            _HTTPFS_STATE["install_failed"] = True
        if emit_warning and not _HTTPFS_STATE["warned"]:
            _HTTPFS_STATE["warned"] = True
            emit = True
    if emit:
        logger.warning(_HTTPFS_UNAVAILABLE_MSG)


def ensure_httpfs(warehouse: "DuckDBWarehouse") -> bool:  # noqa: PLR0911
    """Ensure DuckDB's ``httpfs`` extension is installed and loaded."""
    from datachain.query.parquet import _SUPPRESS_REMOTE_SCAN_WARNING

    raw = os.environ.get(HTTPFS_ENV_VAR)
    mode = raw.strip().lower() if raw else "auto"
    if mode not in _HTTPFS_MODES:
        raise SettingsError(
            f"{HTTPFS_ENV_VAR} must be one of {sorted(_HTTPFS_MODES)}, got {raw!r}"
        )
    if mode == "off":
        return False
    should_warn = not _SUPPRESS_REMOTE_SCAN_WARNING.get()
    db = warehouse.db
    with db._root.lock:
        db._ensure_open()
        conn = db._root.conn
        try:
            row = conn.execute(
                "SELECT installed, loaded FROM duckdb_extensions() "
                "WHERE extension_name = 'httpfs'"
            ).fetchone()
            if not row:
                _warn_httpfs_unavailable(emit_warning=should_warn)
                return False
            installed, loaded = bool(row[0]), bool(row[1])
            if loaded:
                return True
            if installed:
                conn.execute("LOAD httpfs")
                return True
        except Exception as exc:
            if _is_interrupt(exc):
                raise KeyboardInterrupt from exc
            logger.debug(
                "Failed to load DuckDB httpfs: %s", redact_url_secrets(str(exc))
            )
            _warn_httpfs_unavailable(emit_warning=should_warn)
            return False

        with _HTTPFS_STATE_LOCK:
            install_failed = _HTTPFS_STATE["install_failed"]
        if install_failed:
            _warn_httpfs_unavailable(emit_warning=should_warn)
            return False

        try:
            conn.execute("INSTALL httpfs; LOAD httpfs")
            return True
        except Exception as exc:
            if _is_interrupt(exc):
                raise KeyboardInterrupt from exc
            logger.debug(
                "Failed to install DuckDB httpfs: %s", redact_url_secrets(str(exc))
            )
            _warn_httpfs_unavailable(mark_install_failed=True, emit_warning=should_warn)
            return False


def _sql_error_if_null(
    expr: Any, sql_t: dc_types.SQLType, msg: str, *, else_expr: Any = None
) -> Any:
    err = sa.cast(sa.literal_column(f"error({sql_str_literal(msg)})"), sql_t)
    return sa.case(
        (expr.is_(None), err), else_=expr if else_expr is None else else_expr
    )


def _enforce_not_null(expr: Any, col: Any) -> Any:
    if col.not_null:
        return _sql_error_if_null(
            expr, col.sql_type, f"NULL value in non-nullable column {col.name!r}"
        )
    return expr


def _strict_expr(col: Any, ok: Any, value: Any, col_spec: Any, err_msg: str) -> Any:
    st = col_spec.sql_type
    parsed: Any = sa.case(
        (ok, value),
        (col.is_not(None), sa.cast(func.error(sa.literal(err_msg)), st)),
    )
    return _enforce_not_null(parsed, col_spec)


def _parquet_col_expr(src_col: Any, col: Any) -> Any:
    sql_t = col.sql_type
    if isinstance(sql_t, dc_types.DateTime):
        expr: Any = sa.cast(src_col, sa.DateTime(timezone=True))
    elif col.needs_cast:
        expr = sa.cast(src_col, sql_t)
    else:
        expr = sa.type_coerce(src_col, sql_t)
    return _enforce_not_null(expr, col)


@contextmanager
def _http_headers(warehouse: "DuckDBWarehouse", batch: "FileScanBatch"):
    if not batch.is_remote:
        yield
        return
    with warehouse.db._root.lock:
        if not (batch.headers and batch.origin):
            yield
            return
        hdr_pairs = ", ".join(
            f"{sql_str_literal(k)}: {sql_str_literal(v)}" for k, v in batch.headers
        )
        ddl = (
            f"CREATE OR REPLACE TEMPORARY SECRET {_HTTP_SECRET_NAME} ("
            f"TYPE HTTP, SCOPE {sql_str_literal(f'{batch.origin}/')}, "
            f"EXTRA_HTTP_HEADERS MAP {{{hdr_pairs}}})"
        )
        warehouse.db.execute_str(ddl)
        try:
            yield
        finally:
            with suppress(Exception):
                warehouse.db.execute_str(
                    f"DROP TEMPORARY SECRET IF EXISTS {_HTTP_SECRET_NAME}"
                )


def _execute_with_http_headers(
    warehouse: "DuckDBWarehouse",
    build_ins: Any,
    batch: "FileScanBatch",
    *,
    verify_args: tuple[Any, int, "FileScanPlan"] | None = None,
    compute_row_offsets: bool = False,
) -> int:
    try:
        with _http_headers(warehouse, batch):
            if verify_args is not None:
                uri_array, expected_count, plan = verify_args
                _verify_parquet_batch_schemas(
                    warehouse, uri_array, expected_count, plan
                )
            row_offsets = (
                _parquet_file_row_offsets(warehouse, [f.uri for f in batch.files])
                if compute_row_offsets
                else None
            )
            row = next(warehouse.db.execute(build_ins(row_offsets)), None)
            return int(row[0]) if row and row[0] is not None else 0
    except Exception as exc:
        if _is_interrupt(exc):
            raise KeyboardInterrupt from exc
        if batch.is_remote:
            redacted = redact_url_secrets(str(exc))
            if redacted != str(exc):
                raise DataChainError(f"Remote native scan failed: {redacted}") from None
        raise


def _parquet_int_logical_sig(logical: str, *, max_bits: int) -> str | None:
    """Parse DuckDB's ``IntType(bitWidth=..., isSigned=...)`` string."""
    prefix, sep = "IntType(bitWidth=", ", isSigned="
    if (
        not logical.startswith(prefix)
        or sep not in logical
        or not logical.endswith(")")
    ):
        return None
    bw_raw, signed_raw = logical[len(prefix) : -1].split(sep, 1)
    if not bw_raw:
        return None
    bits = int(bw_raw) if bw_raw.isdigit() else (ord(bw_raw) if len(bw_raw) == 1 else 0)
    if bits not in (8, 16, 32, 64) or bits > max_bits or signed_raw not in ("0", "1"):
        return None
    return f"{'int' if signed_raw == '1' else 'uint'}{bits}"


def _parquet_int64_sig(converted: str | None, logical: str | None) -> str | None:  # noqa: PLR0911
    if logical:
        if logical.startswith("TimestampType("):
            if "NANOS=NanoSeconds()" in logical:
                return None
            if "MILLIS=MilliSeconds()" in logical:
                unit = "ms"
            elif "MICROS=MicroSeconds()" in logical:
                unit = "us"
            else:
                return None
            tz = "tz" if "isAdjustedToUTC=1" in logical else "naive"
            return f"timestamp[{unit},{tz}]"
        if logical.startswith("IntType("):
            return _parquet_int_logical_sig(logical, max_bits=64)
        return None
    if converted == "UINT_64":
        return "uint64"
    if converted == "TIMESTAMP_MILLIS":
        return "timestamp[ms,tz]"
    if converted == "TIMESTAMP_MICROS":
        return "timestamp[us,tz]"
    if converted in (None, "INT_64"):
        return "int64"
    return None


def _parquet_leaf_sig(  # noqa: PLR0911
    ptype: str | None,
    type_len: str | None,
    converted: str | None,
    logical: str | None,
) -> str | None:
    """Map one Parquet schema leaf node to the canonical ``arrow_type_sig`` string."""
    plain = not converted and not logical
    if ptype == "BOOLEAN":
        return "bool" if plain else None
    if ptype == "INT32":
        if logical:
            return (
                _parquet_int_logical_sig(logical, max_bits=32)
                if logical.startswith("IntType(")
                else None
            )
        if converted in ("INT_8", "INT_16", "UINT_8", "UINT_16", "UINT_32"):
            return converted.lower().replace("_", "")
        return "int32" if converted in (None, "INT_32") else None
    if ptype == "INT64":
        return _parquet_int64_sig(converted, logical)
    if ptype == "FLOAT":
        return "float32" if plain else None
    if ptype == "DOUBLE":
        return "float64" if plain else None
    if ptype == "BYTE_ARRAY":
        if converted == "UTF8" or logical == "StringType()":
            return "string"
        return "binary" if plain else None
    if ptype == "FIXED_LEN_BYTE_ARRAY":
        if logical == "Float16Type()":
            return "float16"
        return "binary" if (plain and type_len != "12") else None
    return None


def _parse_parquet_node(
    rows: Sequence[tuple[Any, ...]], idx: int
) -> tuple[str | None, int]:
    """Parse one Parquet Dremel schema subtree starting at ``idx``."""
    name, ptype, type_len, rep, num_children, converted, logical = rows[idx]
    sig: str | None = None
    if num_children is not None and num_children > 0:
        is_list = converted == "LIST" or logical == "ListType()"
        if is_list and num_children == 1 and idx + 1 < len(rows):
            c_row = rows[idx + 1]
            c_name, c_rep, c_children, c_conv, c_log = (
                str(c_row[0]),
                c_row[3],
                c_row[4],
                c_row[5],
                c_row[6],
            )
            c_is_list = c_conv == "LIST" or c_log == "ListType()"
            # Standard 3-level list: LIST -> REPEATED 1-child group -> element.
            # Per Parquet spec backward-compat rules, a 1-field REPEATED group
            # named 'array' or '<parent>_tuple' is a 2-level list of a struct.
            if (
                c_rep == "REPEATED"
                and c_children == 1
                and not c_is_list
                and c_name not in ("array", f"{name}_tuple")
            ):
                if idx + 2 >= len(rows):
                    return None, len(rows)
                elem_sig, next_idx = _parse_parquet_node(rows, idx + 2)
                sig = f"list<{elem_sig}>" if elem_sig else None
            else:
                # Legacy 2-level list requires a REPEATED child (leaf or LIST).
                child_sig, next_idx = _parse_parquet_node(rows, idx + 1)
                sig = child_sig if c_rep == "REPEATED" else None
        else:
            next_idx = idx + 1
            for _ in range(num_children):
                if next_idx >= len(rows):
                    break
                _, next_idx = _parse_parquet_node(rows, next_idx)
    else:
        sig = _parquet_leaf_sig(ptype, type_len, converted, logical)
        next_idx = idx + 1

    if rep == "REPEATED" and sig is not None:
        sig = f"list<{sig}>"
    return sig, next_idx


def _parse_parquet_schema_rows(
    rows: Sequence[tuple[Any, ...]],
) -> dict[str, dict[str, str | None]]:
    """Parse ``parquet_schema(...)`` rows into ``{file_name: {col: type_sig}}``."""
    by_file: dict[str, list[tuple[Any, ...]]] = {}
    for row in rows:
        by_file.setdefault(str(row[0]), []).append(row[1:])

    out: dict[str, dict[str, str | None]] = {}
    for fname, frows in by_file.items():
        cols: dict[str, str | None] = {}
        if frows:
            root_children = frows[0][4] or 0
            cur = 1
            for _ in range(root_children):
                if cur >= len(frows):
                    break
                col_name = str(frows[cur][0])
                sig, cur = _parse_parquet_node(frows, cur)
                cols[col_name] = sig
        out[fname] = cols
    return out


def _verify_parquet_batch_schemas(
    warehouse: "DuckDBWarehouse",
    uri_array: Any,
    expected_file_count: int,
    plan: "FileScanPlan",
) -> None:
    """Verify every file's Parquet footer column types match ``plan``."""
    from datachain.query.parquet import NativeScanDeclined

    expected: list[tuple[str, str]] = [
        (c.physical_name, c.expected_type) for c in plan.columns
    ]
    if plan.stored_rand:
        expected.append(("sys.rand", "int64"))
    if not expected:
        return

    ps_cols = (
        sa.column("file_name", dc_types.String()),
        sa.column("name", dc_types.String()),
        sa.column("type", dc_types.String()),
        sa.column("type_length", dc_types.String()),
        sa.column("repetition_type", dc_types.String()),
        sa.column("num_children", dc_types.Int64()),
        sa.column("converted_type", dc_types.String()),
        sa.column("logical_type", dc_types.String()),
    )
    ps_src = func.parquet_schema(uri_array).table_valued(*ps_cols, name="__dc_pq_ps")
    ps_q = sa.select(*(ps_src.c[c.name] for c in ps_cols)).select_from(ps_src)
    rows = list(warehouse.db.execute(ps_q))
    schemas_by_file = _parse_parquet_schema_rows(rows)
    if len(schemas_by_file) != expected_file_count:
        msg = (
            f"Parquet footer schema count mismatch: expected "
            f"{expected_file_count}, got {len(schemas_by_file)}"
        )
        raise NativeScanDeclined((msg,))

    for col_sigs in schemas_by_file.values():
        for phys_name, exp_sig in expected:
            actual = col_sigs.get(phys_name)
            if not exp_sig or actual != exp_sig:
                msg = (
                    f"Parquet file schema mismatch for column {phys_name!r}: "
                    f"expected {exp_sig!r}, got {actual!r}"
                )
                raise NativeScanDeclined((msg,))


def _parquet_file_row_offsets(
    warehouse: "DuckDBWarehouse",
    uris: Sequence[str],
) -> list[int] | None:
    """Read per-file row counts from Parquet footers and return cumulative
    0-based offsets matching ``uris`` order, or ``None`` to fall back."""
    uri_array = sa.cast(
        sa.bindparam("dc_pq_fm_uris", list(uris), type_=sa.types.NullType()),
        dc_types.Array(dc_types.String()),
    )
    fm_cols = (
        sa.column("file_name", dc_types.String()),
        sa.column("num_rows", dc_types.Int64()),
    )
    fm_src = func.parquet_file_metadata(uri_array).table_valued(
        *fm_cols, name="__dc_pq_fm"
    )
    fm_q = sa.select(*(fm_src.c[c.name] for c in fm_cols)).select_from(fm_src)
    try:
        rows = list(warehouse.db.execute(fm_q))
    except Exception as exc:
        if _is_interrupt(exc):
            raise KeyboardInterrupt from exc
        return None
    if len(rows) != len(uris):
        return None
    counts: dict[str, int] = {}
    for fn, n_rows in rows:
        if fn is None or n_rows is None or int(n_rows) < 0:
            return None
        fn_s = str(fn)
        if fn_s in counts:
            return None
        counts[fn_s] = int(n_rows)
    offsets: list[int] = []
    total = 0
    for uri in uris:
        n = counts.get(uri)
        if n is None:
            return None
        offsets.append(total)
        total += n
    return offsets


def _unique_name(base: str, used_lower: set[str]) -> str:
    name = base
    while name.lower() in used_lower:
        name += "_"
    return name


def _build_hive_join(
    src_q: Any,
    uri_array: Any,
    fn_col: str,
    plan: "FileScanPlan",
    batch: "FileScanBatch",
    *,
    need_fn: bool,
    row_offsets: Sequence[int] | None = None,
) -> tuple[Any, Any, list[Any], Any | None, Any | None]:
    if need_fn:
        used_hive = {h.name.lower() for h in plan.hive}
        if row_offsets is not None:
            # Map-index lookup stays inside the projection pipeline (no Hash Join),
            # preserving read_parquet's exact file + row order with O(1) RAM.
            used_src = {c.name.lower() for c in src_q.c} | used_hive
            idx_col = _unique_name("__dc_meta_idx", used_src)
            idx_bp = sa.bindparam(
                "dc_pq_idxs",
                list(range(1, len(batch.files) + 1)),
                type_=sa.types.NullType(),
                unique=True,
            )
            idx_expr = func.map_extract_value(
                func.map(uri_array, sa.cast(idx_bp, dc_types.Array(dc_types.Int64()))),
                src_q.c[fn_col],
            ).label(idx_col)
            src_indexed = (
                sa.select(*(src_q.c[c.name] for c in src_q.c), idx_expr)
                .select_from(src_q)
                .subquery("__dc_pq_idx")
            )
            off_bp = sa.bindparam(
                "dc_pq_row_offsets",
                list(row_offsets),
                type_=sa.types.NullType(),
                unique=True,
            )
            row_offset_expr = func.list_extract(
                sa.cast(off_bp, dc_types.Array(dc_types.Int64())),
                src_indexed.c[idx_col],
            )
            hive_exprs = []
            for idx, h in enumerate(plan.hive):
                vals = [f.hive_values[h.name] for f in batch.files]
                bp = sa.bindparam(
                    f"dc_h_{idx}", vals, type_=sa.types.NullType(), unique=True
                )
                hive_exprs.append(
                    _sql_error_if_null(
                        src_indexed.c[idx_col],
                        h.sql_type,
                        "Unmatched filename in native scan",
                        else_expr=func.list_extract(
                            sa.cast(bp, dc_types.Array(h.sql_type)),
                            src_indexed.c[idx_col],
                        ),
                    ).label(h.name)
                )
            return src_indexed, src_indexed, hive_exprs, None, row_offset_expr

        meta_uri_col = _unique_name("__dc_meta_uri", used_hive)
        ord_col = _unique_name("__dc_meta_ord", used_hive | {meta_uri_col.lower()})
        ord_bp = sa.bindparam(
            "dc_pq_ords",
            list(range(len(batch.files))),
            type_=sa.types.NullType(),
            unique=True,
        )
        meta_cols_sel: list[Any] = [
            func.unnest(uri_array).label(meta_uri_col),
            func.unnest(sa.cast(ord_bp, dc_types.Array(dc_types.Int64()))).label(
                ord_col
            ),
        ]
        for idx, h in enumerate(plan.hive):
            vals = [f.hive_values[h.name] for f in batch.files]
            bp = sa.bindparam(
                f"dc_h_{idx}", vals, type_=sa.types.NullType(), unique=True
            )
            meta_cols_sel.append(
                func.unnest(sa.cast(bp, dc_types.Array(h.sql_type))).label(h.name)
            )
        meta_sub = sa.select(*meta_cols_sel).subquery("__dc_pq_meta")
        from_clause = src_q.outerjoin(
            meta_sub, src_q.c[fn_col] == meta_sub.c[meta_uri_col]
        )
        hive_exprs = [
            _sql_error_if_null(
                meta_sub.c[meta_uri_col],
                h.sql_type,
                "Unmatched filename in native scan",
                else_expr=meta_sub.c[h.name],
            ).label(h.name)
            for h in plan.hive
        ]
        return from_clause, src_q, hive_exprs, meta_sub.c[ord_col], None
    if plan.hive:
        hvals = batch.files[0].hive_values
        return (
            src_q,
            src_q,
            [
                sa.cast(sa.literal(hvals[h.name]), h.sql_type).label(h.name)
                for h in plan.hive
            ],
            None,
            None,
        )
    return src_q, src_q, [], None, None


_CSV_TRUE_LITS = ("1", "True", "TRUE", "true")
_CSV_FALSE_LITS = ("0", "False", "FALSE", "false")
_CSV_BAD_WS = ("\n", "\r", "\x0b", "\x0c")
_CSV_BAD_FLOAT_CHARS = ("_", "+-", *_CSV_BAD_WS)
_CSV_BAD_INT_CHARS = (".", "+", "_", *_CSV_BAD_WS)
_CSV_BAD_DEC_CHARS = ("e", "E", "b", "B", "x", "X")


class _TryCast(sa.Cast):
    inherit_cache = True


@compiles(_TryCast)
@compiles(_TryCast, "duckdb")
def _compile_try_cast(element: _TryCast, compiler: Any, **kw: Any) -> str:
    clause_kw = {**kw, "within_columns_clause": False}
    return (
        f"TRY_CAST({compiler.process(element.clause, **clause_kw)} "
        f"AS {compiler.visit_typeclause(element.typeclause, **kw)})"
    )


def _no_chars(col: Any, chars: tuple[str, ...]) -> Any:
    return sa.and_(*(sa.not_(func.contains(col, sa.literal(ch))) for ch in chars))


def _csv_col_expr(col: Any, col_spec: Any) -> Any:
    """Strictly parse a VARCHAR CSV token into ``col_spec.sql_type``, raising
    a DuckDB ``error()`` on tokens that PyArrow would reject."""
    st = col_spec.sql_type
    null_msg = f"NULL value in non-nullable column {col_spec.name}"
    if isinstance(st, dc_types.String):
        return _sql_error_if_null(col, st, null_msg) if col_spec.not_null else col

    def _err(msg: str) -> Any:
        return sa.cast(func.error(sa.literal(msg)), st)

    null_val = _err(null_msg) if col_spec.not_null else sa.cast(sa.null(), st)
    if isinstance(st, dc_types.Boolean):
        return sa.case(
            (col.in_(_CSV_TRUE_LITS), sa.literal(True)),
            (col.in_(_CSV_FALSE_LITS), sa.literal(False)),
            (col.is_not(None), _err(f"Invalid CSV boolean in {col_spec.name}")),
            else_=null_val,
        )
    if type(st) in (dc_types.Int, dc_types.Int64):
        tried = _TryCast(col, st)
        trimmed = func.trim(col, sa.literal(" \t"))
        is_hex = sa.and_(
            func.length(trimmed) <= 18,
            func.left(trimmed, 2).in_(("0x", "0X")),
        )
        slow_ok = sa.and_(
            _no_chars(col, _CSV_BAD_INT_CHARS),
            sa.or_(_no_chars(col, _CSV_BAD_DEC_CHARS), is_hex),
        )
        return sa.case(
            (sa.cast(tried, dc_types.String()) == col, tried),
            (col.is_(None), null_val),
            (slow_ok, sa.cast(trimmed, st)),
            else_=_err(f"Invalid CSV integer in {col_spec.name}"),
        )
    if type(st) in (dc_types.Float, dc_types.Float64):
        return sa.case(
            (col.is_(None), null_val),
            (_no_chars(col, _CSV_BAD_FLOAT_CHARS), sa.cast(col, st)),
            else_=_err(f"Invalid CSV float in {col_spec.name}"),
        )
    raise NotImplementedError(f"Unsupported native CSV type: {st!r}")


class _DuckJSONArray(sa.types.UserDefinedType):
    cache_ok = True

    def get_col_spec(self, **kw: Any) -> str:
        return "JSON[]"


def _jsonl_scalar_types(st: dc_types.SQLType) -> tuple[str, ...]:
    if isinstance(st, dc_types.Boolean):
        return ("BOOLEAN",)
    if isinstance(st, dc_types.Int):
        return ("BIGINT", "UBIGINT")
    if isinstance(st, dc_types.Float):
        return ("DOUBLE", "BIGINT", "UBIGINT")
    if isinstance(st, dc_types.String):
        return ("VARCHAR",)
    raise NotImplementedError(f"Unsupported native JSONL scalar type: {st!r}")


def _jsonl_col_expr(col: Any, col_spec: Any) -> Any:
    """Strictly validate a DuckDB JSON value against ``col_spec.sql_type`` so
    any type mismatch raises ``error()`` and falls back to Python Pydantic."""
    st = col_spec.sql_type
    err_msg = f"Invalid JSONL value in {col_spec.name}"
    if isinstance(st, dc_types.Array):
        elem_types = _jsonl_scalar_types(st.item_type)
        types_sql = ", ".join(sql_str_literal(t) for t in elem_types)
        elem_ok: Any = sa.literal_column(
            f"lambda x: coalesce(json_type(x) IN ({types_sql}), false)"
        )
        ok_cond: Any = sa.and_(
            func.json_type(col) == sa.literal("ARRAY"),
            func.coalesce(
                func.list_bool_and(
                    func.list_transform(sa.cast(col, _DuckJSONArray()), elem_ok)
                ),
                sa.literal(True),
            ),
        )
        val_expr: Any = sa.cast(col, st)
    else:
        allowed = _jsonl_scalar_types(st)
        ok_cond = func.json_type(col).in_(allowed)
        val_expr = (
            func.json_extract_string(col, sa.literal("$"))
            if isinstance(st, dc_types.String)
            else sa.cast(col, st)
        )
    return _strict_expr(col, ok_cond, val_expr, col_spec, err_msg)


def _render_opt_val(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, str):
        return sql_str_literal(val)
    if isinstance(val, dict):
        pairs = ", ".join(
            f"{sql_str_literal(k)}: {sql_str_literal(v)}" for k, v in val.items()
        )
        return f"{{{pairs}}}"
    return f"[{', '.join(sql_str_literal(v) for v in val)}]"


def _reader_opts(**opts: Any) -> list[Any]:
    return [sa.literal_column(f"{k}={_render_opt_val(v)}") for k, v in opts.items()]


def _build_reader_call(
    plan: "FileScanPlan",
    uri_array: Any,
    fn_col: str,
    *,
    need_fn: bool,
    need_rn: bool,
    compression: str = "uncompressed",
) -> Any:
    args: list[Any] = [uri_array, *_reader_opts(hive_partitioning=False)]
    if need_fn:
        args.extend(_reader_opts(filename=fn_col))
    if plan.format == "parquet":
        if need_rn:
            args.extend(_reader_opts(file_row_number=True))
        return func.read_parquet(*args)

    text_common = {
        "compression": compression,
        "auto_detect": False,
        "ignore_errors": False,
    }
    if plan.format == "csv":
        opts = dict(plan.format_options)
        # Read as VARCHAR so _csv_col_expr enforces strict PyArrow-compatible parsing.
        args.extend(
            _reader_opts(
                delim=opts["delim"],
                header=opts["header"],
                quote=opts["quote"],
                escape=opts["escape"],
                columns=dict.fromkeys(opts["csv_columns"], "VARCHAR"),
                nullstr=opts["nullstr"],
                allow_quoted_nulls=opts["allow_quoted_nulls"],
                strict_mode=True,
                **text_common,
            )
        )
        return func.read_csv(*args)

    if plan.format == "jsonl":
        # Read as JSON so _jsonl_col_expr enforces strict JSON type validation.
        all_names = [c.physical_name for c in (*plan.columns, *plan.validate_only)]
        args.extend(
            _reader_opts(
                format="newline_delimited",
                records=True,
                columns=dict.fromkeys(all_names, "JSON"),
                **text_common,
            )
        )
        return func.read_json(*args)

    raise NotImplementedError(f"Unsupported native scan format: {plan.format!r}")


def insert_native_files(
    warehouse: "DuckDBWarehouse",
    table: Table,
    plan: "FileScanPlan",
    batch: "FileScanBatch",
    *,
    first_id: int = 1,
) -> int:
    """Insert one bounded ``FileScanBatch`` into ``table`` via DuckDB
    ``INSERT INTO ... SELECT ... FROM read_<format>(...)``."""
    if not batch.files:
        return 0

    uris = [f.uri for f in batch.files]
    need_fn = len(batch.files) > 1 and (bool(plan.hive) or bool(plan.source_index_col))
    supports_rn = plan.format == "parquet"
    need_rn = supports_rn and (need_fn or bool(plan.source_index_col))
    fn_col = _unique_name("__dc_fn", {n.lower() for n in plan.physical_names})

    read_cols: list[sa.ColumnClause[Any]] = [
        sa.column(
            c.physical_name,
            dc_types.String() if plan.format in ("csv", "jsonl") else c.sql_type,
        )
        for c in (*plan.columns, *plan.validate_only)
    ]
    if plan.stored_rand:
        read_cols.append(sa.column("sys.rand", dc_types.Int64()))
    if need_fn:
        read_cols.append(sa.column(fn_col, dc_types.String()))
    if need_rn:
        read_cols.append(sa.column("file_row_number", dc_types.Int64()))

    uri_array = sa.cast(
        sa.bindparam("dc_pq_uris", uris, type_=sa.types.NullType()),
        dc_types.Array(dc_types.String()),
    )
    rp_call = _build_reader_call(
        plan,
        uri_array,
        fn_col,
        need_fn=need_fn,
        need_rn=need_rn,
        compression=batch.compression,
    )
    raw_src: Any = (
        rp_call.table_valued(*read_cols, name="__dc_pq_src")
        if read_cols
        else rp_call.alias("__dc_pq_src")
    )

    # For readers without file_row_number (CSV), assign a scan-order tie-breaker
    # BEFORE joining metadata so intra-file row order stays deterministic.
    tie_name = "file_row_number"
    if need_fn and not need_rn:
        tie_name = _unique_name("__dc_scan_ord", {c.name.lower() for c in read_cols})
        src_q: Any = (
            sa.select(
                *(raw_src.c[c.name] for c in read_cols),
                func.row_number().over().label(tie_name),
            )
            .select_from(raw_src)
            .subquery("__dc_pq_src_ord")
        )
    else:
        src_q = raw_src

    def _build_ins(row_offsets: Sequence[int] | None) -> Any:
        from_clause, scan_src, hive_exprs, ord_expr, row_offset_expr = _build_hive_join(
            src_q,
            uri_array,
            fn_col,
            plan,
            batch,
            need_fn=need_fn,
            row_offsets=row_offsets,
        )

        # Preserve manifest file order + intra-file row order when joining
        # metadata so sys__id / sys__rand stay identical with and without source=True.
        # Use footer row offsets + file_row_number when available (O(1) RAM, no sort).
        if row_offset_expr is not None:
            checked_offset = _sql_error_if_null(
                row_offset_expr,
                dc_types.Int64(),
                "Unmatched filename in native scan",
            )
            sys_id_expr = (
                sa.cast(sa.literal(first_id), dc_types.Int64())
                + checked_offset
                + sa.cast(scan_src.c["file_row_number"], dc_types.Int64())
            ).label("sys__id")
        else:
            rn_over = (
                func.row_number().over(order_by=[ord_expr, scan_src.c[tie_name]])
                if ord_expr is not None
                else func.row_number().over()
            )
            sys_id_expr = (sa.cast(rn_over, dc_types.Int64()) + (first_id - 1)).label(
                "sys__id"
            )
        col_fn = (
            _csv_col_expr
            if plan.format == "csv"
            else _jsonl_col_expr
            if plan.format == "jsonl"
            else _parquet_col_expr
        )
        data_exprs = [
            col_fn(scan_src.c[c.physical_name], c).label(c.name) for c in plan.columns
        ]
        inner_cols: list[Any] = [sys_id_expr, *data_exprs, *hive_exprs]
        if plan.source_index_col:
            if supports_rn:
                idx_expr: Any = sa.cast(scan_src.c["file_row_number"], dc_types.Int64())
            elif ord_expr is not None:
                idx_expr = _sql_error_if_null(
                    ord_expr,
                    dc_types.Int64(),
                    "Unmatched filename in native scan",
                    else_expr=sa.cast(
                        func.row_number().over(
                            partition_by=[ord_expr], order_by=[scan_src.c[tie_name]]
                        ),
                        dc_types.Int64(),
                    )
                    - 1,
                )
            else:
                idx_expr = sa.cast(func.row_number().over(), dc_types.Int64()) - 1
            inner_cols.append(idx_expr.label(plan.source_index_col))
        if plan.stored_rand:
            inner_cols.append(scan_src.c["sys.rand"].label("__dc_stored_rand"))

        inner_stmt = sa.select(*inner_cols).select_from(from_clause)
        if plan.validate_only:
            val_preds: list[Any] = []
            for c in plan.validate_only:
                v_expr = col_fn(src_q.c[c.physical_name], c)
                val_preds.append(sa.or_(v_expr.is_(None), v_expr.is_not(None)))
            inner_stmt = inner_stmt.where(sa.and_(*val_preds))
        inner = inner_stmt.subquery("__dc_pq_id")
        rand_expr: Any = (
            _sql_error_if_null(
                inner.c["__dc_stored_rand"],
                dc_types.Int64(),
                "NULL sys.rand in DataChain Parquet file",
            )
            if plan.stored_rand
            else DeriveSysRand(inner.c["sys__id"])
        )

        out_names = [
            *(c.name for c in plan.columns),
            *(h.name for h in plan.hive),
            *((plan.source_index_col,) if plan.source_index_col else ()),
        ]
        select_q = sa.select(
            inner.c["sys__id"],
            rand_expr.label("sys__rand"),
            *(inner.c[n] for n in out_names),
        ).select_from(inner)
        if not supports_rn and plan.source_index_col and ord_expr is not None:
            select_q = select_q.order_by(inner.c["sys__id"])

        return table.insert().from_select(
            ["sys__id", "sys__rand", *out_names], select_q
        )

    verify_args = (
        (uri_array, len(uris), plan)
        if plan.format == "parquet" and not plan.all_schemas_verified
        else None
    )
    return _execute_with_http_headers(
        warehouse,
        _build_ins,
        batch,
        verify_args=verify_args,
        compute_row_offsets=need_rn and need_fn,
    )
