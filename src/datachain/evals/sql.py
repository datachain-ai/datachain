"""Shared SQL helpers, scalar column validation, and metric extraction."""

from __future__ import annotations

import math
import types
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Union,
    get_args,
    get_origin,
)

import sqlalchemy as sa
from pydantic import BaseModel

from datachain import func
from datachain.checks.types import Check
from datachain.evals.types import Score
from datachain.lib.data_model import unwrap_optional
from datachain.lib.signal_schema import SignalSchema
from datachain.sql.types import DateTime, Float64, SQLType, String

if TYPE_CHECKING:
    from sqlalchemy.sql.elements import ColumnElement

    from datachain.lib.dc import DataChain

ErrorPolicy = Literal["exclude", "as_failure"]

_SCALAR_PRIMS = (bool, int, float, str, datetime)
_NULL_F64 = sa.cast(sa.null(), SQLType.as_nullable(Float64()))
_NULL_STR = sa.cast(sa.null(), SQLType.as_nullable(String()))


# ---------------------------------------------------------------------------
# Portable standard-SQL & DataChain query helpers
# ---------------------------------------------------------------------------


def is_finite_sql(col: ColumnElement[Any]) -> ColumnElement[Any]:
    """Standard SQL predicate true iff ``col`` is non-NULL, non-NaN, and finite."""
    return sa.and_(col.is_not(None), (col - col) == 0)


def sum_bool(cond: ColumnElement[Any]) -> ColumnElement[Any]:
    return sa.func.coalesce(sa.func.sum(sa.case((cond, 1), else_=0)), 0)


def datetime_sql_literal(dt: datetime) -> ColumnElement[Any]:
    """UTC literal preserving microseconds across SQLite, ClickHouse, and DuckDB."""
    utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return sa.cast(sa.literal(utc.strftime("%Y-%m-%d %H:%M:%S.%f")), DateTime())


def same_arm(a: Any, b: Any) -> bool:
    if (
        isinstance(a, float)
        and isinstance(b, float)
        and math.isnan(a)
        and math.isnan(b)
    ):
        return True
    return (type(a) is bool) == (type(b) is bool) and a == b


def arm_sort_key(x: Any) -> tuple[int, Any]:
    """Total-order sort key for scalar arms/groups (ints exact, NaN/None last)."""
    if x is None:
        return (2, 0)
    if isinstance(x, float) and math.isnan(x):
        return (2, 1)
    if isinstance(x, bool):
        return (0, int(x))
    if isinstance(x, (int, float)):
        return (0, x)
    return (1, str(x))


def records_like(
    chain: DataChain,
    records: list[dict[str, Any]],
    schema: dict[str, Any],
) -> DataChain:
    """Create a record-backed DataChain preserving session, project, and settings."""
    from datachain.lib.dc.records import read_records

    return read_records(
        records,
        schema=schema,
        session=chain.session,
        settings=chain._settings.to_dict(),
    )._evolve(settings=chain._settings)


def _col_map(schema: SignalSchema) -> dict[str, Any]:
    return {
        c.name: c for c in schema.db_signals(as_columns=True) if not isinstance(c, str)
    }


def project_typed(
    chain: DataChain,
    specs: Sequence[tuple[str, ColumnElement[Any], Any]],
    *,
    group_by: Sequence[ColumnElement[Any]] = (),
) -> DataChain:
    """Project (and optionally GROUP BY) typed expressions via DatasetQuery."""
    out_schema = SignalSchema({name: py_t for name, _, py_t in specs})
    cols = _col_map(out_schema)
    labeled = [
        sa.type_coerce(expr, cols[name].type).label(name)
        if name in cols
        else expr.label(name)
        for name, expr, _ in specs
    ]
    q = chain._query.clone()
    q = (
        q.group_by(labeled, list(group_by)).select()
        if group_by
        else q.select(*labeled).select()
    )
    return chain._evolve(query=q, signal_schema=out_schema, _sys=False)


def snapshot_cols(
    chain: DataChain, cols: Sequence[str], *, persist: bool = False
) -> DataChain:
    """Prune unused root columns; persist only when multi-pass & upstream has steps."""
    schema = chain.signals_schema
    had_steps = bool(chain._query.steps)
    roots = list(dict.fromkeys(schema.to_db_col(c).split("__", 1)[0] for c in cols))
    non_sys = [k for k in schema.values if k != "sys"]
    if len(roots) < len(non_sys):
        chain = chain.select(*roots)
    return chain.persist() if (persist and had_steps) else chain


# ---------------------------------------------------------------------------
# Scalar column resolution & validation
# ---------------------------------------------------------------------------


class ScalarCol(NamedTuple):
    name: str
    db_col: str
    py_type: Any
    prim: type
    is_nullable: bool
    expr: ColumnElement[Any]


def normalize_col_list(cols: Any, *, param: str, required: bool = False) -> list[str]:
    if cols is None:
        if required:
            raise ValueError(f"{param} is required")
        return []
    if isinstance(cols, str):
        raw: list[Any] = [cols]
    elif isinstance(cols, Sequence) and not isinstance(cols, (bytes, bytearray)):
        raw = list(cols)
    else:
        raise TypeError(f"{param} must be a column name or sequence of names")
    if required and not raw:
        raise ValueError(f"{param} must not be empty")
    out: list[str] = []
    for c in raw:
        if not isinstance(c, str) or not c.strip():
            raise ValueError(
                f"{param} column names must be non-empty strings, got {c!r}"
            )
        if c not in out:
            out.append(c)
    return out


def _unwrap_scalar_prim(py_type: Any) -> tuple[type, bool] | None:
    inner, opt = unwrap_optional(py_type)
    for prim in _SCALAR_PRIMS:
        if inner is prim:
            return prim, opt
    lit_vals: list[Any] | None = None
    if get_origin(inner) is Literal:
        lit_vals = list(get_args(inner))
    elif get_origin(inner) in (Union, types.UnionType):
        arms = [a for a in get_args(inner) if a is not type(None)]
        if arms and all(get_origin(a) is Literal for a in arms):
            lit_vals = [v for a in arms for v in get_args(a)]
    if lit_vals is not None:
        has_none = any(v is None for v in lit_vals)
        vals = [v for v in lit_vals if v is not None]
        if not vals:
            return None
        prims = {
            next((p for p in _SCALAR_PRIMS if isinstance(v, p)), None) for v in vals
        }
        if len(prims) == 1 and None not in prims:
            return next(iter(prims)), opt or has_none  # type: ignore[return-value]
    return None


def _lookup_col_type(schema: SignalSchema, col: str) -> tuple[Any, str]:
    if not isinstance(col, str) or not col.strip():
        raise ValueError(f"column name must be a non-empty string, got {col!r}")
    if col == "sys" or col.startswith(("sys.", "sys__")):
        raise TypeError(f"system column {col!r} is not supported; pass a data column")
    try:
        py_t = schema.get_column_type(col, with_subtree=True)
    except Exception as exc:
        raise ValueError(f"column {col!r} not found in schema") from exc
    db_col = schema.to_db_col(col)
    if db_col == "sys" or db_col.startswith("sys__"):
        raise TypeError(f"system column {col!r} is not supported; pass a data column")
    return py_t, db_col


def resolve_scalar_col(schema: SignalSchema, col: str, *, param: str) -> ScalarCol:
    py_t, db_col = _lookup_col_type(schema, col)
    unwrapped = _unwrap_scalar_prim(py_t)
    if unwrapped is None:
        inner, _ = unwrap_optional(py_t)
        hint = (
            f" (pass a scalar subfield like '{col}.<field>')"
            if isinstance(inner, type) and issubclass(inner, BaseModel)
            else ""
        )
        raise TypeError(
            f"{param} column {col!r} must be a scalar "
            f"(str, int, bool, float, or datetime), got {py_t!r}{hint}"
        )
    prim, is_opt = unwrapped
    is_null = is_opt or schema.is_nullable_column(db_col, py_t)
    cols = _col_map(schema)
    expr = sa.column(db_col, type_=cols[db_col].type)
    out_t = (prim | None) if is_null else prim
    return ScalarCol(col, db_col, out_t, prim, is_null, expr)


def valid_key_cond(cols: Sequence[ScalarCol]) -> ColumnElement[Any]:
    conds: list[ColumnElement[Any]] = []
    for c in cols:
        conds.append(c.expr.is_not(None))
        if c.prim is str:
            conds.append(c.expr != "")
        elif c.prim is float:
            conds.append(c.expr == c.expr)
    return sa.and_(*conds) if conds else sa.true()


def validate_errors_and_threshold(
    *, errors: ErrorPolicy = "exclude", threshold: float | None = None
) -> None:
    if errors not in ("exclude", "as_failure"):
        raise ValueError(f"errors must be 'exclude' or 'as_failure', got {errors!r}")
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
    ):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")


# ---------------------------------------------------------------------------
# Metric extraction (Score / Check / bool / int / float + threshold)
# ---------------------------------------------------------------------------


class MetricSpec(NamedTuple):
    val_expr: ColumnElement[Any]
    status_expr: ColumnElement[Any]
    reason_expr: ColumnElement[Any]
    is_binary: bool
    is_continuous: bool
    is_pass_fail_model: bool = False


def _field_prim(cls: type[BaseModel], name: str) -> type | None:
    if name not in cls.model_fields:
        return None
    unwrapped = _unwrap_scalar_prim(cls.model_fields[name].annotation)
    return unwrapped[0] if unwrapped is not None else None


def _is_score_model(cls: Any, db_col: str, cols: dict[str, Any]) -> bool:
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        return False
    leaves = (f"{db_col}__value", f"{db_col}__status", f"{db_col}__reason")
    if not all(lf in cols for lf in leaves):
        return False
    if issubclass(cls, Score):
        return True
    return (
        _field_prim(cls, "value") in (int, float)
        and _field_prim(cls, "status") is str
        and _field_prim(cls, "reason") is str
    )


def _is_check_model(cls: Any, db_col: str, cols: dict[str, Any]) -> bool:
    if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
        return False
    leaves = (f"{db_col}__passed", f"{db_col}__rules", f"{db_col}__error")
    if not all(lf in cols for lf in leaves):
        return False
    if issubclass(cls, Check):
        return True
    return _field_prim(cls, "passed") is bool and _field_prim(cls, "error") is str


def _numeric_val_status(
    val_f64: ColumnElement[Any],
    valid_cond: ColumnElement[Any],
    threshold: float | None,
    *,
    cmp_col: ColumnElement[Any] | None = None,
    int_col: bool = False,
) -> tuple[ColumnElement[Any], ColumnElement[Any]]:
    if threshold is not None:
        if int_col and cmp_col is not None:
            passed = cmp_col >= math.ceil(threshold)
        else:
            passed = (cmp_col if cmp_col is not None else val_f64) >= float(threshold)
        val_e = sa.case(
            (valid_cond, sa.case((passed, 1.0), else_=0.0)), else_=_NULL_F64
        )
        st_e = sa.case(
            (valid_cond, sa.case((passed, "pass"), else_="fail")), else_="abstain"
        )
        return val_e, st_e
    val_e = sa.case((valid_cond, val_f64), else_=_NULL_F64)
    st_e = sa.case((valid_cond, "ok"), else_="abstain")
    return val_e, st_e


def metric_sql_spec(
    chain: DataChain,
    col: str,
    *,
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
    param: str = "metric",
) -> MetricSpec:
    """Build portable SQL expressions extracting ``(value, status, reason)``."""
    schema = chain.signals_schema
    py_t, db_col = _lookup_col_type(schema, col)
    inner, _ = unwrap_optional(py_t)
    cols = _col_map(schema)
    err_val = sa.literal(0.0) if errors == "as_failure" else _NULL_F64

    if _is_score_model(inner, db_col, cols):
        v_col = sa.column(f"{db_col}__value", type_=cols[f"{db_col}__value"].type)
        s_col = sa.column(f"{db_col}__status", type_=cols[f"{db_col}__status"].type)
        r_col = sa.column(f"{db_col}__reason", type_=cols[f"{db_col}__reason"].type)
        is_err = s_col == "error"
        is_ok = sa.and_(s_col == "ok", is_finite_sql(v_col))
        ok_val, ok_st = _numeric_val_status(v_col, is_ok, threshold)
        return MetricSpec(
            sa.case((is_err, err_val), else_=ok_val),
            sa.case((is_err, "error"), else_=ok_st),
            sa.func.nullif(r_col, ""),
            is_binary=threshold is not None,
            is_continuous=True,
            is_pass_fail_model=True,
        )

    if _is_check_model(inner, db_col, cols):
        if threshold is not None:
            raise ValueError(
                f"threshold= is not supported for Check {param} column {col!r}"
            )
        p_col = sa.column(f"{db_col}__passed", type_=cols[f"{db_col}__passed"].type)
        err_col = sa.column(f"{db_col}__error", type_=cols[f"{db_col}__error"].type)
        rules_joined = sa.func.nullif(
            func.array.join(f"{col}.rules", ", ").get_column(schema), ""
        )
        # Preserve confirmed failures (passed=False) even when partial read error exists
        is_fail = p_col == sa.false()
        has_err = sa.and_(err_col.is_not(None), err_col != "")
        is_pass = p_col == sa.true()
        val_e = sa.case(
            (is_fail, 0.0), (has_err, err_val), (is_pass, 1.0), else_=_NULL_F64
        )
        st_e = sa.case(
            (is_fail, "fail"), (has_err, "error"), (is_pass, "pass"), else_="abstain"
        )
        rsn_e = sa.case(
            (is_fail, sa.func.coalesce(rules_joined, sa.func.nullif(err_col, ""))),
            (has_err, err_col),
            else_=_NULL_STR,
        )
        return MetricSpec(
            val_e,
            st_e,
            rsn_e,
            is_binary=True,
            is_continuous=False,
            is_pass_fail_model=True,
        )

    unwrapped = _unwrap_scalar_prim(py_t)
    if unwrapped is None or unwrapped[0] not in (bool, int, float):
        raise TypeError(
            f"{param} column {col!r} must be Score, Check, bool, int, or float; "
            f"got {py_t!r}"
        )
    prim, _ = unwrapped
    raw_col = sa.column(db_col, type_=cols[db_col].type)

    if prim is bool:
        if threshold is not None:
            raise ValueError(
                f"threshold= is not supported for bool {param} column {col!r}"
            )
        is_t, is_f = raw_col == sa.true(), raw_col == sa.false()
        return MetricSpec(
            sa.case((is_t, 1.0), (is_f, 0.0), else_=_NULL_F64),
            sa.case((is_t, "pass"), (is_f, "fail"), else_="abstain"),
            _NULL_STR,
            is_binary=True,
            is_continuous=False,
        )

    valid_c = is_finite_sql(raw_col) if prim is float else raw_col.is_not(None)
    # Use raw_col * 1.0 for int -> 64-bit double (avoids 32-bit CAST AS FLOAT on DuckDB)
    val_f64 = raw_col if prim is float else (raw_col * 1.0)
    num_val, num_st = _numeric_val_status(
        val_f64, valid_c, threshold, cmp_col=raw_col, int_col=(prim is int)
    )
    return MetricSpec(
        num_val, num_st, _NULL_STR, is_binary=threshold is not None, is_continuous=True
    )
