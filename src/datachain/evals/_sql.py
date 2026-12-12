from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args, get_origin

import attrs
import sqlalchemy as sa
from attrs import frozen
from pydantic import BaseModel
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import ColumnClause
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import SelectBase
from sqlalchemy.sql.visitors import replacement_traverse

from datachain.checks.types import Check
from datachain.evals.types import Outcome, Score
from datachain.func.func import _datetime_literal_expr
from datachain.lib.convert.flatten import flatten_value
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    arm_selector,
    union_layout,
    unwrap_optional,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.query.dataset import (
    RowGenerator,
    Step,
    UDFSignal,
    step_result,
)
from datachain.query.schema import Column
from datachain.sql.types import Boolean, Float, Int64, SQLType, String
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from sqlalchemy.sql.elements import ColumnElement

    from datachain.lib.dc import DataChain
    from datachain.query.dataset import (
        DatasetQuery,
        QueryGenerator,
        QueryState,
        StepResult,
    )

ErrorPolicy = Literal["exclude", "as_failure"]

_DIAGNOSTIC_RULES_SQL = ", ".join(
    f"'{r}'"
    for r in (
        "insufficient_episode_metadata",
        "invalid_duration",
        "invalid_summary",
        "missing_canaries",
        "missing_input",
        "missing_source",
        "no_summary",
    )
)

_NULL_F64 = sa.cast(sa.null(), SQLType.as_nullable(Float()))
_NULL_I64 = sa.cast(sa.null(), SQLType.as_nullable(Int64()))
_NULL_STR = sa.cast(sa.null(), SQLType.as_nullable(String()))
_NULL_BOOL = sa.type_coerce(sa.null(), SQLType.as_nullable(Boolean()))
_SQL_TRUE = sa.literal(1) == 1
_SQL_FALSE = sa.literal(1) == 0
_EPOCH_ZERO = datetime(1970, 1, 1, tzinfo=UTC)
_SQL_DEFAULTS: dict[Any, Any] = {
    bool: False,
    int: 0,
    float: 0.0,
    datetime: _EPOCH_ZERO,
}
_SCALAR_PRIMS = (bool, int, float, str, datetime)


# ---------------------------------------------------------------------------
# Portable SQLite + ClickHouse + DuckDB FunctionElements
# ---------------------------------------------------------------------------


def _proc(el: Any, compiler: Any, kw: dict[str, Any], idx: int = 0) -> str:
    return compiler.process(
        el.clauses.clauses[idx], **{**kw, "within_columns_clause": False}
    )


def _trim_ws(s: str, d: str) -> str:
    if d == "clickhouse":
        return f"trim(BOTH ' \\t\\n\\r\\f\\v' FROM assumeNotNull({s}))"
    if d == "duckdb":
        return f"trim({s}, E' \\t\\n\\r\\f\\v')"
    return f"TRIM({s}, ' ' || char(9, 10, 11, 12, 13))"


def _json_dialect(d: str) -> tuple[str, str]:
    return (
        ("'ARRAY'", "json_extract_string")
        if d == "duckdb"
        else ("'array'", "json_extract")
    )


def _ch_norm_int(t: str) -> str:
    return f"if(startsWith({t}, '+'), substring({t}, 2), {t})"


def _json_arr_case(s: str, d: str, pred: str, then_sql: str, else_sql: str) -> str:
    if d == "duckdb":
        return (
            f"(CASE WHEN json_valid({s}) THEN "
            f"(CASE WHEN {pred} THEN {then_sql} ELSE {else_sql} END) "
            f"ELSE {else_sql} END)"
        )
    return f"(CASE WHEN json_valid({s}) AND {pred} THEN {then_sql} ELSE {else_sql} END)"


class _IsFiniteBool(FunctionElement):
    type = Int64()
    inherit_cache = True


@compiles(_IsFiniteBool)
def _c_is_finite(el: Any, compiler: Any, **kw: Any) -> str:
    s, d = _proc(el, compiler, kw), compiler.dialect.name
    if d == "clickhouse":
        return f"coalesce(isFinite({s}), 0)"
    if d == "duckdb":
        return f"(CASE WHEN isfinite({s}) THEN 1 ELSE 0 END)"
    return f"(CASE WHEN ({s}) - ({s}) = 0 THEN 1 ELSE 0 END)"


class _IsUnknownFloat(FunctionElement):
    type = Int64()
    inherit_cache = True


@compiles(_IsUnknownFloat)
def _c_is_unknown_float(el: Any, compiler: Any, **kw: Any) -> str:
    s, d = _proc(el, compiler, kw), compiler.dialect.name
    if d == "sqlite":
        return f"(CASE WHEN ({s}) IS NULL THEN 1 ELSE 0 END)"
    if d == "clickhouse":
        return f"if(isNull({s}), 1, isNaN(assumeNotNull({s})))"
    if d == "duckdb":
        return (
            f"(CASE WHEN ({s}) IS NULL OR isnan(CAST({s} AS DOUBLE)) THEN 1 ELSE 0 END)"
        )
    return f"(CASE WHEN ({s}) IS NULL OR ({s}) <> ({s}) THEN 1 ELSE 0 END)"


class _IsDiagnosticCheck(FunctionElement):
    type = Int64()
    inherit_cache = True


@compiles(_IsDiagnosticCheck)
def _c_is_diag(el: Any, compiler: Any, **kw: Any) -> str:
    s, d = _proc(el, compiler, kw), compiler.dialect.name
    if d == "clickhouse":
        return (
            f"if(notEmpty({s}) AND arrayAll(x -> JSONExtractString("
            f"coalesce(x, '{{}}'), 'rule') IN ({_DIAGNOSTIC_RULES_SQL}), {s}), 1, 0)"
        )
    arr_t, ext = _json_dialect(d)
    pred = (
        f"json_type({s}) = {arr_t} AND json_array_length({s}) > 0 "  # noqa: S608
        f"AND NOT EXISTS (SELECT 1 FROM json_each({s}) "
        f"WHERE COALESCE({ext}(value, '$.rule'), '') NOT IN ({_DIAGNOSTIC_RULES_SQL}))"
    )
    return _json_arr_case(s, d, pred, "1", "0")


class _CheckFindingsCause(FunctionElement):
    type = SQLType.as_nullable(String())
    inherit_cache = True


@compiles(_CheckFindingsCause)
def _c_findings_cause(el: Any, compiler: Any, **kw: Any) -> str:
    s, d = _proc(el, compiler, kw), compiler.dialect.name
    if d == "clickhouse":
        return (
            "nullIf(arrayStringConcat(arrayMap(x -> JSONExtractString("
            f"coalesce(x, '{{}}'), 'rule'), {s}), ', '), '')"
        )
    arr_t, ext = _json_dialect(d)
    sub = (
        f"(SELECT NULLIF(group_concat(COALESCE({ext}(value, '$.rule'), ''), ', '), '')"  # noqa: S608
        f" FROM json_each({s}))"
    )
    return _json_arr_case(s, d, f"json_type({s}) = {arr_t}", sub, "NULL")


class _IsIntStr(FunctionElement):
    type = Int64()
    inherit_cache = True


@compiles(_IsIntStr)
def _c_is_int_str(el: Any, compiler: Any, **kw: Any) -> str:
    s, d = _proc(el, compiler, kw), compiler.dialect.name
    t = _trim_ws(s, d)
    if d == "clickhouse":
        return (
            f"if(isNull({s}), 1, if(and(match({t}, '^[+-]?[0-9]+$'), "
            f"isNotNull(toInt64OrNull({_ch_norm_int(t)}))), 1, 0))"
        )
    if d == "duckdb":
        return (
            f"(CASE WHEN ({s}) IS NULL THEN 1 "
            f"WHEN regexp_matches({t}, '^[+-]?[0-9]+$') "
            f"AND TRY_CAST({t} AS BIGINT) IS NOT NULL THEN 1 ELSE 0 END)"
        )
    sign = f"SUBSTR({t}, 1, 1)"
    mag = (
        f"LTRIM((CASE WHEN {sign} IN ('+', '-') THEN SUBSTR({t}, 2) ELSE {t} END), '0')"
    )
    syn = (
        f"(({t} GLOB '[0-9]*' AND {t} NOT GLOB '*[^0-9]*' AND LENGTH({t}) > 0) "
        f"OR ({sign} IN ('+', '-') AND LENGTH({t}) > 1 "
        f"AND SUBSTR({t}, 2) NOT GLOB '*[^0-9]*'))"
    )
    bnd = (
        f"(LENGTH({mag}) < 19 OR (LENGTH({mag}) = 19 AND "
        f"(({sign} != '-' AND {mag} <= '9223372036854775807') "
        f"OR ({sign} = '-' AND {mag} <= '9223372036854775808'))))"
    )
    return f"(CASE WHEN ({s}) IS NULL THEN 1 WHEN ({syn} AND {bnd}) THEN 1 ELSE 0 END)"


class _ParseIntStr(FunctionElement):
    type = Int64()
    inherit_cache = True


@compiles(_ParseIntStr)
def _c_parse_int_str(el: Any, compiler: Any, **kw: Any) -> str:
    s, d = _proc(el, compiler, kw), compiler.dialect.name
    t = _trim_ws(s, d)
    if d == "clickhouse":
        return f"if(isNull({s}), 1, coalesce(toInt64OrNull({_ch_norm_int(t)}), 1))"
    if d == "duckdb":
        return f"COALESCE(TRY_CAST({t} AS BIGINT), 1)"
    return f"COALESCE(CAST({t} AS INTEGER), 1)"


class _SqlRepr(FunctionElement):
    type = String()
    inherit_cache = False

    def __init__(self, col: ColumnElement[Any], kind: str) -> None:
        super().__init__(col, sa.literal(kind))


@compiles(_SqlRepr)
def _c_sql_repr(el: Any, compiler: Any, **kw: Any) -> str:
    s, kind = _proc(el, compiler, kw), el.clauses.clauses[1].value
    if compiler.dialect.name == "clickhouse":
        nn = f"assumeNotNull({s})"
        ch = {
            "str": (
                f"if(position({nn}, '\\'') > 0 AND position({nn}, '\"') = 0, "
                f"concat('\"', {nn}, '\"'), concat('\\'', {nn}, '\\''))"
            ),
            "bool": f"if({nn}, 'True', 'False')",
            "float": f"if(isNaN({nn}), 'nan', toString({nn}))",
        }
        return f"if(isNull({s}), 'None', {ch.get(kind, f'toString({nn})')})"
    if kind == "str":
        return (
            f"CASE WHEN ({s}) IS NULL THEN 'None' "
            f"WHEN INSTR({s}, '''') > 0 AND INSTR({s}, '\"') = 0 "
            f"THEN '\"' || ({s}) || '\"' ELSE '''' || ({s}) || '''' END"
        )
    if kind == "bool":
        return (
            f"CASE WHEN ({s}) IS NULL THEN 'None' "
            f"WHEN ({s}) THEN 'True' ELSE 'False' END"
        )
    return f"CASE WHEN ({s}) IS NULL THEN 'None' ELSE CAST({s} AS TEXT) END"


class _ToStringNullable(FunctionElement):
    type = SQLType.as_nullable(String())
    inherit_cache = False

    def __init__(self, col: ColumnElement[Any], is_bool: bool = False) -> None:
        super().__init__(col, sa.literal(is_bool))


@compiles(_ToStringNullable)
def _c_to_str(el: Any, compiler: Any, **kw: Any) -> str:
    s, is_b = _proc(el, compiler, kw), bool(el.clauses.clauses[1].value)
    if compiler.dialect.name == "clickhouse":
        nn = f"assumeNotNull({s})"
        body = f"if({nn}, 'True', 'False')" if is_b else f"toString({nn})"
        return f"if(isNull({s}), CAST(NULL AS Nullable(String)), {body})"
    if is_b:
        return (
            f"CASE WHEN ({s}) IS NULL THEN NULL WHEN ({s}) THEN 'True' ELSE 'False' END"
        )
    return f"CASE WHEN ({s}) IS NULL THEN NULL ELSE CAST({s} AS TEXT) END"


class _JoinNonNull(FunctionElement):
    type = SQLType.as_nullable(String())
    inherit_cache = False

    def __init__(self, sep: str, *exprs: ColumnElement[Any]) -> None:
        super().__init__(sa.literal(sep), *exprs)


@compiles(_JoinNonNull)
def _c_join_nn(el: Any, compiler: Any, **kw: Any) -> str:
    sep_sql, sep_len = _proc(el, compiler, kw, 0), len(el.clauses.clauses[0].value)
    parts = [_proc(el, compiler, kw, i) for i in range(1, len(el.clauses.clauses))]
    is_ch = compiler.dialect.name == "clickhouse"
    if not parts:
        return "CAST(NULL AS Nullable(String))" if is_ch else "NULL"
    if is_ch:
        items = ", ".join(
            f"if(isNull({p}), '', concat({sep_sql}, assumeNotNull({p})))" for p in parts
        )
        return f"nullIf(substring(concat({items}), {sep_len + 1}), '')"
    items = " || ".join(f"COALESCE({sep_sql} || ({p}), '')" for p in parts)
    return f"NULLIF(SUBSTR({items}, {sep_len + 1}), '')"


class _PairPick(FunctionElement):
    inherit_cache = True

    def __init__(self, val: ColumnElement[Any], cond: ColumnElement[Any]) -> None:
        super().__init__(val, cond)
        self.type = val.type


@compiles(_PairPick)
def _c_pair_pick(el: Any, compiler: Any, **kw: Any) -> str:
    val, cond, d = (
        _proc(el, compiler, kw, 0),
        _proc(el, compiler, kw, 1),
        compiler.dialect.name,
    )
    if d == "clickhouse":
        return f"anyIf({val}, {cond})"
    agg = "max" if d == "sqlite" else "any_value"
    return f"{agg}(CASE WHEN {cond} THEN {val} END)"


# ---------------------------------------------------------------------------
# Custom Step implementations & shared query helpers
# ---------------------------------------------------------------------------


def _bind_to_subquery(expr: ColumnElement[Any], sub: sa.Subquery) -> ColumnElement[Any]:
    """Bind unbound ColumnClause references inside ``expr`` to ``sub.c``."""

    def bind(element: Any, **_kwargs: Any) -> Any:
        if isinstance(element, SelectBase):
            return element
        if (
            isinstance(element, ColumnClause)
            and element.table is None
            and element.name in sub.c
        ):
            return sub.c[element.name]
        return None

    return replacement_traverse(expr, {}, bind)


def _step_result_from_selectable(selectable: Any, state: QueryState) -> StepResult:
    out_src = selectable.subquery()
    new_query = sa.select(*out_src.c).select_from(out_src)
    state.reset()
    return step_result(
        lambda *c: new_query.with_only_columns(*c) if c else new_query,
        new_query.selected_columns,
    )


@frozen
class _SQLSelect(Step):
    """Project or GROUP BY bound ColumnElements wrapped in a subquery."""

    cols: tuple[ColumnElement[Any], ...]
    group_by: tuple[ColumnElement[Any], ...] = ()
    out_types: tuple[tuple[str, Any], ...] = ()

    def hash_inputs(self) -> str:
        from datachain.hash_utils import hash_column_elements

        tk = "|".join(
            f"{n}:{t.to_dict() if isinstance(t, SQLType) else t!r}"
            for n, t in self.out_types
        )
        raw = (
            f"{hash_column_elements(self.cols)}|"
            f"{hash_column_elements(self.group_by)}|{tk}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def apply(
        self,
        query_generator: QueryGenerator,
        temp_tables: list[str],
        state: QueryState,
        **kwargs: Any,
    ) -> StepResult:
        if state.has_finalizing_clause:
            query_generator = state.emit_boundary(query_generator)
        src, tmap = query_generator.select().subquery(), dict(self.out_types)
        bound: list[ColumnElement[Any]] = []
        for c in self.cols:
            bc = _bind_to_subquery(c, src)
            if (tt := tmap.get(bc.name)) is not None:
                bc = sa.type_coerce(
                    bc.element if isinstance(bc, sa.Label) else bc, tt
                ).label(bc.name)
            bound.append(bc)
        stmt = sa.select(*bound).select_from(src)
        if self.group_by:
            stmt = stmt.group_by(*(_bind_to_subquery(g, src) for g in self.group_by))
        return _step_result_from_selectable(stmt, state)


def apply_step(
    chain: DataChain, step: Step, out_schema: Mapping[str, Any] | SignalSchema
) -> DataChain:
    schema = (
        out_schema
        if isinstance(out_schema, SignalSchema)
        else SignalSchema(dict(out_schema))
    )
    if isinstance(step, _SQLSelect) and not step.out_types:
        lt = [
            (lf, schema._db_leaf_sql_type(lf.split("__"), schema.get_column_type(lf)))
            for lf in db_leaves(schema)
            if not lf.startswith("sys__")
        ]
        step = attrs.evolve(step, out_types=tuple(lt))
    q = chain._query.clone()
    q.steps.append(step)
    return chain._evolve(query=q, signal_schema=schema, _sys=False)


def sql_select(
    chain: DataChain,
    cols: Sequence[ColumnElement[Any]],
    out_schema: Mapping[str, Any] | SignalSchema,
    *,
    group_by: Sequence[ColumnElement[Any]] = (),
) -> DataChain:
    return apply_step(chain, _SQLSelect(tuple(cols), tuple(group_by)), out_schema)


def sql_project(
    chain: DataChain,
    specs: Sequence[tuple[str, ColumnElement[Any], Any]],
    *,
    group_by: Sequence[ColumnElement[Any]] = (),
) -> DataChain:
    return sql_select(
        chain,
        [e.label(n) for n, e, _ in specs],
        {n: t for n, _, t in specs},
        group_by=group_by,
    )


def tcol_specs(
    schema: SignalSchema, names: Sequence[str]
) -> list[tuple[str, ColumnElement[Any], Any]]:
    return [(n, typed_col(schema, n), schema.get_column_type(n)) for n in names]


class ColLeaf(NamedTuple):
    db_col: str
    py_type: Any
    expr: Column
    is_nullable: bool


@frozen
class ColLayout:
    canon: str
    source_type: Any
    out_type: Any
    db_col: str
    leaves: tuple[ColLeaf, ...]

    @property
    def leaf_names(self) -> tuple[str, ...]:
        return tuple(lf.db_col for lf in self.leaves)

    def out_leaves(self, out_name: str) -> tuple[str, ...]:
        return tuple(
            f"{out_name}{lf.db_col.removeprefix(self.db_col)}" for lf in self.leaves
        )

    def group_spec(
        self,
        out_name: str | None = None,
        in_leaves: Sequence[str] | None = None,
        *,
        use_source_type: bool = False,
    ) -> tuple[str, Any, tuple[str, ...], tuple[str, ...]]:
        name = self.canon if out_name is None else out_name
        return (
            name,
            self.source_type if use_source_type else self.out_type,
            self.leaf_names if in_leaves is None else tuple(in_leaves),
            self.leaf_names if out_name is None else self.out_leaves(name),
        )


def resolve_col_layout(schema: SignalSchema, col: str) -> ColLayout:
    canon, src_t = next(iter(schema.resolve(col).values.items()))
    inner, opt = unwrap_optional(src_t)
    out_t = (str | None if opt else str) if get_origin(inner) is Literal else src_t
    db_col = schema.to_db_col(canon)
    leaves = tuple(
        ColLeaf(
            lf,
            lt := schema.get_column_type(lf),
            typed_col(schema, lf),
            unwrap_optional(lt)[1] or schema.is_nullable_column(lf, lt),
        )
        for lf in db_leaves(schema, canon)
    )
    return ColLayout(canon, src_t, out_t, db_col, leaves)


def sql_group_project(
    chain: DataChain,
    groups: Sequence[tuple[str, Any, Sequence[str], Sequence[str]]],
    specs: Sequence[tuple[str, ColumnElement[Any], Any]] = (),
    *,
    group_by: bool = True,
) -> DataChain:
    s = chain.signals_schema
    cols: list[ColumnElement[Any]] = []
    out_schema: dict[str, Any] = {}
    grp_cols: list[ColumnElement[Any]] = []
    for out_name, out_type, in_l, out_l in groups:
        cols.extend(typed_col(s, i).label(o) for i, o in zip(in_l, out_l, strict=True))
        out_schema[out_name] = out_type
        if group_by:
            grp_cols.extend(typed_col(s, lf) for lf in in_l)
    cols.extend(e.label(n) for n, e, _ in specs)
    out_schema.update({n: t for n, _, t in specs})
    return sql_select(chain, cols, out_schema, group_by=grp_cols if group_by else ())


def resolve_col(schema: SignalSchema, col: str) -> tuple[str, Any, str]:
    canon, src_t = next(iter(schema.resolve(col).values.items()))
    return canon, src_t, schema.to_db_col(canon)


def db_leaves(schema: SignalSchema, name: str | None = None) -> list[str]:
    return [
        lf
        for lf in schema.db_signals(name=name, include_sentinels=True)
        if isinstance(lf, str)
    ]


def typed_col(schema: SignalSchema, db_col: str) -> Column:
    return Column(
        db_col,
        schema._db_leaf_sql_type(db_col.split("__"), schema.get_column_type(db_col)),
    )


def is_true(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    return sa.func.coalesce(expr, False) == True  # noqa: E712


def null_safe_ne(a: ColumnElement[Any], b: ColumnElement[Any]) -> ColumnElement[Any]:
    return sa.or_(
        sa.and_(a.is_(None), b.is_not(None)),
        sa.and_(a.is_not(None), b.is_(None)),
        sa.and_(a.is_not(None), b.is_not(None), a != b),
    )


def sql_null(py_type: Any) -> ColumnElement[Any]:
    inner, _ = unwrap_optional(py_type)
    nt = SQLType.as_nullable(python_to_sql(inner))
    return (
        sa.cast(sa.null(), nt)
        if inner in (str, int, float, datetime, bytes)
        else sa.type_coerce(sa.null(), nt)
    )


def sum_i64(expr: ColumnElement[Any]) -> ColumnElement[Any]:
    return sa.type_coerce(sa.func.coalesce(sa.func.sum(expr), 0), Int64())


def sum_bool_i64(cond: ColumnElement[Any]) -> ColumnElement[Any]:
    return sum_i64(sa.case((cond, 1), else_=0))


def safe_div_f64(
    num: ColumnElement[Any], denom: ColumnElement[Any]
) -> ColumnElement[Any]:
    safe_d = sa.case((denom > 0, denom), else_=1)
    return sa.type_coerce(
        sa.case(
            (denom > 0, sa.cast(num, Float()) / sa.cast(safe_d, Float())),
            else_=_NULL_F64,
        ),
        SQLType.as_nullable(Float()),
    )


def _query_has_unmaterialized_udf(query: DatasetQuery) -> bool:
    return any(
        isinstance(s, (UDFSignal, RowGenerator))
        or any(_query_has_unmaterialized_udf(sq) for sq in s.sub_queries)
        for s in query.steps
    )


def has_unmaterialized_udf(chain: DataChain) -> bool:
    return _query_has_unmaterialized_udf(chain._query)


def project_and_persist_if_udf(chain: DataChain, cols: Sequence[str]) -> DataChain:
    """Project needed root signals and materialize once if upstream has UDFs."""
    roots = list(dict.fromkeys(c.split(".", 1)[0] for c in cols))
    if len(roots) < len([k for k in chain.signals_schema.values if k != "sys"]):
        chain = chain.select(*roots)
    return chain.persist() if has_unmaterialized_udf(chain) else chain


def hydrate_rows(
    chain: DataChain,
    cols: Sequence[str] = (),
    *,
    limit: int | None = None,
    ordered: bool = False,
) -> Iterator[tuple[Any, ...]]:
    """Hydrate selected columns from SQL with optional LIMIT and ordering."""
    sub = (
        chain.signals_schema.resolve(
            *(next(iter(chain.signals_schema.resolve(c).values)) for c in cols)
        )
        if cols
        else None
    )
    db_cols = db_leaves(sub) if sub is not None else ()
    q = (
        chain._query.ordered_select(*db_cols)
        if ordered
        else chain._query.select(*db_cols)
    )
    if limit is not None:
        q = q.limit(limit)
    with q.as_iterable() as rows:
        if sub is None or sub.plain_columns() is not None:
            yield from map(tuple, rows)
            return
        read = sub.row_reader(db_cols)
        for row in rows:
            yield tuple(read(row))


def run_limit1(
    chain: DataChain, cond: ColumnElement[Any] | None, *cols: str
) -> tuple[Any, ...] | None:
    """Execute an O(1) LIMIT 1 check without calling DataChain.to_iter()."""
    f = chain if (cond is None or cond is _SQL_TRUE) else chain.filter(cond)
    return next(hydrate_rows(f, cols, limit=1), None)


def is_plain_scalar_type(py_type: Any) -> bool:
    return union_layout(py_type) is None and not (
        isinstance(inner := unwrap_optional(py_type)[0], type)
        and issubclass(inner, BaseModel)
    )


def distinct_arms_sql(chain: DataChain, by: str) -> list[Any]:
    """Fetch only the distinct arm values (`O(num_arms)`) via SQL GROUP BY."""
    lay = resolve_col_layout(chain.signals_schema, by)
    if not lay.leaves:
        return []
    sub = sql_group_project(chain, [lay.group_spec(use_source_type=True)])
    return [row[0] for row in hydrate_rows(sub, [lay.canon], ordered=True)]


def check_dup_keys_sql(
    chain: DataChain, key_cols: Sequence[tuple[str, ColumnElement[Any], Any]]
) -> tuple[Any, ...] | None:
    """Return one duplicate key tuple if any key occurs > 1 time (O(1) LIMIT 1)."""
    src = sql_project(chain, key_cols)._query.apply_steps().select().subquery()
    gcols = [src.c[n] for n, _, _ in key_cols]
    q = (
        sa.select(*gcols)
        .select_from(src)
        .group_by(*gcols)
        .having(sa.func.count() > 1)
        .limit(1)
    )
    with safe_closing(chain.session.catalog.warehouse.db.execute(q)) as rows:
        row = next(iter(rows), None)
    return tuple(row) if row is not None else None


def flatten_arm_values(
    schema: SignalSchema, canon: str, arm_val: Any
) -> tuple[Any, ...]:
    return flatten_value(arm_val, schema.get_column_type(canon, with_subtree=True))


def arm_eq_ne_exprs(
    schema: SignalSchema, col_names: Sequence[str], flat_vals: Sequence[Any]
) -> tuple[ColumnElement[Any], ColumnElement[Any]]:
    eqs, nes = [], []
    for name, val in zip(col_names, flat_vals, strict=True):
        c = typed_col(schema, name)
        eqs.append(c.is_(None) if val is None else (c == val))
        nes.append(c.is_not(None) if val is None else sa.or_(c.is_(None), c != val))
    return (sa.and_(*eqs) if eqs else _SQL_TRUE, sa.or_(*nes) if nes else _SQL_FALSE)


def arm_filter_expr(schema: SignalSchema, by: str, arm_val: Any) -> ColumnElement[Any]:
    canon, arm_type, db_col = resolve_col(schema, by)
    leaves = db_leaves(schema, canon)
    if is_plain_scalar_type(arm_type) and len(leaves) == 1:
        col = typed_col(schema, leaves[0])
        return col.is_(None) if arm_val is None else (col == arm_val)
    if arm_val is None and (tag := f"{db_col}__{TYPE_TAG_FIELD}") in leaves:
        return typed_col(schema, tag).is_(None)
    return arm_eq_ne_exprs(schema, leaves, flatten_arm_values(schema, canon, arm_val))[
        0
    ]


def col_presence(schema: SignalSchema, db_col: str) -> ColumnElement[Any]:
    """Return non-NULL predicate checking db_col and tagged ancestors exist."""
    parts, conds = db_col.split("__"), []
    for i in range(1, len(parts) + 1):
        prefix = "__".join(parts[:i])
        if (layout := schema._tagged_db_cols.get(prefix)) is None:
            continue
        tc = typed_col(schema, f"{prefix}__{TYPE_TAG_FIELD}")
        conds.append(
            sa.and_(tc.is_not(None), tc == parts[i])
            if layout.use_slots and i < len(parts)
            else tc.is_not(None)
        )
    return sa.and_(*conds) if conds else _SQL_TRUE


# ---------------------------------------------------------------------------
# Metric SQL specifications (Score, Score_v*, Outcome, Check, bool/int/float)
# ---------------------------------------------------------------------------


def _is_score_like_cls(typ: Any) -> bool:
    return (
        isinstance(typ, type)
        and issubclass(typ, BaseModel)
        and (
            issubclass(typ, Score)
            or typ.__name__ == "Score"
            or typ.__name__.startswith("Score_v")
        )
        and {"value", "passed", "error"} <= set(typ.model_fields)
    )


class _MetricSQL(NamedTuple):
    status: ColumnElement[Any]  # 1=valid, 2=error, 3=unscored (non-null Int64)
    value: ColumnElement[Any] = _NULL_F64
    passed: ColumnElement[Any] = _NULL_BOOL
    exact_int: ColumnElement[Any] = _NULL_I64
    m_status: ColumnElement[Any] = _NULL_STR
    m_cause: ColumnElement[Any] = _NULL_STR
    can_be_continuous: bool = False
    invalid_type_cond: ColumnElement[Any] | None = None
    invalid_type_name: str | None = None


def _passed_to_status(passed: ColumnElement[Any]) -> ColumnElement[Any]:
    return sa.case(
        (passed.is_(None), _NULL_STR), (is_true(passed), "pass"), else_="fail"
    )


def _thr_passed(
    c: ColumnElement[Any], threshold: float | None, one: Any = 1.0, zero: Any = 0.0
) -> ColumnElement[Any]:
    return (
        (c >= threshold)
        if threshold is not None
        else sa.case((c == one, True), (c == zero, False), else_=_NULL_BOOL)
    )


def _score_metric_sql(
    schema: SignalSchema,
    inner: Any,
    db_col: str,
    present: ColumnElement[Any],
    err_tup: tuple[int, ColumnElement[Any], ColumnElement[Any]],
    threshold: float | None,
) -> _MetricSQL:
    e_st, e_val, e_pas = err_tup
    err_c, pas_c, val_c = (
        typed_col(schema, f"{db_col}__{f}") for f in ("error", "passed", "value")
    )
    fields = inner.model_fields
    ver_c = typed_col(schema, f"{db_col}__verdict") if "verdict" in fields else None
    rat_c = typed_col(schema, f"{db_col}__rationale") if "rationale" in fields else None

    val_fin, pas_t = _IsFiniteBool(val_c) == 1, is_true(pas_c)
    has_err = sa.and_(present, err_c.is_not(None))
    has_pas = sa.and_(present, pas_c.is_not(None))
    has_v = sa.and_(present, ver_c.is_not(None)) if ver_c is not None else _SQL_FALSE
    is_abs = sa.and_(has_v, ver_c == "abstain") if ver_c is not None else _SQL_FALSE
    has_ver = (
        sa.and_(has_v, ver_c.in_(("pass", "fail"))) if ver_c is not None else _SQL_FALSE
    )
    ver_ok = sa.and_(has_v, ver_c == "pass") if ver_c is not None else _SQL_FALSE
    no_val = sa.not_(val_fin)

    def _scase(
        abs_v: Any, err_v: Any, p_v: Any, v_v: Any, d_v: Any
    ) -> ColumnElement[Any]:
        return sa.case(
            (sa.not_(present), abs_v),
            (has_err, err_v),
            (is_abs, abs_v),
            (has_pas, p_v),
            (has_ver, v_v),
            (no_val, abs_v),
            else_=d_v,
        )

    status = _scase(3, e_st, 1, 1, 1)
    value = _scase(
        _NULL_F64,
        e_val,
        sa.case((val_fin, val_c), (pas_t, 1.0), else_=0.0),
        sa.case((val_fin, val_c), (ver_ok, 1.0), else_=0.0),
        val_c,
    )
    passed = (
        sa.case(
            (sa.not_(present), _NULL_BOOL),
            (has_err, e_pas),
            (is_abs, _NULL_BOOL),
            (val_fin, val_c >= threshold),
            (has_pas, pas_t),
            (has_ver, ver_ok),
            else_=_NULL_BOOL,
        )
        if threshold is not None
        else _scase(_NULL_BOOL, e_pas, pas_t, ver_ok, _thr_passed(val_c, None))
    )
    m_status = sa.case(
        (sa.not_(present), _NULL_STR),
        (has_err, "error"),
        else_=_passed_to_status(passed),
    )
    m_cause = (
        sa.case((sa.not_(present), _NULL_STR), (has_err, err_c), else_=rat_c)
        if rat_c is not None
        else sa.case((has_err, err_c), else_=_NULL_STR)
    )
    return _MetricSQL(status, value, passed, _NULL_I64, m_status, m_cause, True)


def _single_metric_sql(
    schema: SignalSchema,
    inner: Any,
    db_col: str,
    present: ColumnElement[Any],
    *,
    errors: ErrorPolicy,
    threshold: float | None,
    is_opt: bool,
) -> _MetricSQL:
    err_tup = (
        (1, sa.literal(0.0), sa.literal(False))
        if errors == "as_failure"
        else (2, _NULL_F64, _NULL_BOOL)
    )
    e_st, e_val, e_pas = err_tup
    res: _MetricSQL | None = None
    if isinstance(inner, type) and issubclass(inner, Outcome):
        st_c, cs_c = (
            typed_col(schema, f"{db_col}__status"),
            typed_col(schema, f"{db_col}__cause"),
        )
        ok_p = sa.and_(present, st_c.is_not(None))
        is_err, is_inc, is_ok = (
            sa.and_(ok_p, st_c == s) for s in ("error", "incomplete", "success")
        )
        res = _MetricSQL(
            sa.case((sa.not_(ok_p), 3), (is_err, e_st), (is_inc, 3), else_=1),
            sa.case(
                (sa.not_(ok_p), _NULL_F64),
                (is_err, e_val),
                (is_inc, _NULL_F64),
                (is_ok, 1.0),
                else_=0.0,
            ),
            sa.case(
                (sa.not_(ok_p), _NULL_BOOL),
                (is_err, e_pas),
                (is_inc, _NULL_BOOL),
                else_=is_ok,
            ),
            m_status=sa.case((ok_p, st_c), else_=_NULL_STR),
            m_cause=sa.case((ok_p, cs_c), else_=_NULL_STR),
        )
    elif _is_score_like_cls(inner):
        res = _score_metric_sql(schema, inner, db_col, present, err_tup, threshold)
    elif isinstance(inner, type) and issubclass(inner, Check):
        pas_c, fin_c = (
            typed_col(schema, f"{db_col}__passed"),
            typed_col(schema, f"{db_col}__findings"),
        )
        ok_p, pas_t = sa.and_(present, pas_c.is_not(None)), is_true(pas_c)
        diag = sa.and_(ok_p, sa.not_(pas_t), _IsDiagnosticCheck(fin_c) == 1)
        passed = sa.case((sa.not_(ok_p), _NULL_BOOL), (diag, _NULL_BOOL), else_=pas_t)
        res = _MetricSQL(
            sa.case((sa.not_(ok_p), 3), (diag, 3), else_=1),
            sa.case(
                (sa.not_(ok_p), _NULL_F64), (diag, _NULL_F64), (pas_t, 1.0), else_=0.0
            ),
            passed,
            m_status=_passed_to_status(passed),
            m_cause=sa.case((ok_p, _CheckFindingsCause(fin_c)), else_=_NULL_STR),
        )
    elif inner is bool:
        c = typed_col(schema, db_col)
        ok_p, c_t = sa.and_(present, c.is_not(None)), is_true(c)
        res = _MetricSQL(
            sa.case((ok_p, 1), else_=3),
            sa.case((sa.not_(ok_p), _NULL_F64), (c_t, 1.0), else_=0.0),
            sa.case((ok_p, c_t), else_=_NULL_BOOL),
            m_status=sa.case((sa.not_(ok_p), _NULL_STR), (c_t, "pass"), else_="fail"),
        )
    elif inner in (int, float):
        is_int, c = inner is int, typed_col(schema, db_col)
        ok_p = sa.and_(present, c.is_not(None) if is_int else (_IsFiniteBool(c) == 1))
        passed = sa.case(
            (
                ok_p,
                _thr_passed(c, threshold, 1 if is_int else 1.0, 0 if is_int else 0.0),
            ),
            else_=_NULL_BOOL,
        )
        res = _MetricSQL(
            sa.case((ok_p, 1), else_=3),
            sa.case((ok_p, sa.cast(c, Float()) if is_int else c), else_=_NULL_F64),
            passed,
            sa.case((ok_p, c), else_=_NULL_I64) if is_int else _NULL_I64,
            _passed_to_status(passed),
            can_be_continuous=True,
        )
    if res is not None:
        return res
    ok_p = (
        sa.and_(present, typed_col(schema, db_col).is_not(None))
        if (is_opt and db_col in set(schema.db_signals()))
        else present
    )
    return _MetricSQL(
        sa.literal(3),
        invalid_type_cond=ok_p,
        invalid_type_name=getattr(inner, "__name__", str(inner)),
    )


def metric_sql_spec(
    chain: DataChain,
    col: str,
    *,
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
) -> _MetricSQL:
    """Build portable SQL expressions mirroring metric extraction semantics."""
    schema = chain.signals_schema
    _, col_type, db_col = resolve_col(schema, col)
    layout, parent_ok = union_layout(col_type), col_presence(schema, db_col)
    if layout is not None and layout.use_slots:
        tag = typed_col(schema, f"{db_col}__{TYPE_TAG_FIELD}")
        arms = [
            (
                cond := sa.and_(parent_ok, tag == (an := arm_selector(arm))),
                _single_metric_sql(
                    schema,
                    arm,
                    f"{db_col}__{an}",
                    cond,
                    errors=errors,
                    threshold=threshold,
                    is_opt=False,
                ),
            )
            for arm in layout.arms
        ]
        bad_c = [
            sp.invalid_type_cond for _, sp in arms if sp.invalid_type_cond is not None
        ]
        bad_n = [
            sp.invalid_type_name
            for _, sp in arms
            if sp.invalid_type_cond is not None and sp.invalid_type_name
        ]

        def _comb(attr: str, default: Any) -> ColumnElement[Any]:
            return sa.case(*((c, getattr(sp, attr)) for c, sp in arms), else_=default)

        return _MetricSQL(
            _comb("status", 3),
            _comb("value", _NULL_F64),
            _comb("passed", _NULL_BOOL),
            _comb("exact_int", _NULL_I64),
            _comb("m_status", _NULL_STR),
            _comb("m_cause", _NULL_STR),
            can_be_continuous=any(sp.can_be_continuous for _, sp in arms),
            invalid_type_cond=sa.or_(*bad_c) if bad_c else None,
            invalid_type_name="|".join(bad_n) if bad_n else None,
        )
    inner, is_opt = unwrap_optional(col_type)
    return _single_metric_sql(
        schema,
        inner,
        db_col,
        parent_ok,
        errors=errors,
        threshold=threshold,
        is_opt=is_opt,
    )


def validate_metric_runtime(
    chain: DataChain,
    spec: _MetricSQL,
    *,
    extra_cond: ColumnElement[Any] | None = None,
    err_prefix: str = "",
) -> None:
    if spec.invalid_type_cond is None:
        return
    cond = (
        sa.and_(extra_cond, spec.invalid_type_cond)
        if extra_cond is not None
        else spec.invalid_type_cond
    )
    if run_limit1(chain, cond) is not None:
        raise TypeError(
            f"{err_prefix}unsupported metric value type {spec.invalid_type_name}"
        )


# ---------------------------------------------------------------------------
# Key canonicalization & validation SQL helpers
# ---------------------------------------------------------------------------


def _is_str_or_str_literal(py_type: Any) -> bool:
    return py_type is str or (
        get_origin(py_type) is Literal
        and bool(args := get_args(py_type))
        and all(isinstance(a, str) for a in args)
    )


def _default_for_sql(py_type: Any) -> Any:
    return _SQL_DEFAULTS.get(unwrap_optional(py_type)[0], "")


def _default_expr_for_sql(py_type: Any) -> ColumnElement[Any]:
    if unwrap_optional(py_type)[0] is datetime:
        return _datetime_literal_expr(_EPOCH_ZERO)
    return sa.literal(_default_for_sql(py_type))


def valid_key_sql(chain: DataChain, cols: Sequence[str]) -> ColumnElement[Any]:
    """Return SQL predicate for non-null, non-empty, non-NaN key columns."""
    schema, conds = chain.signals_schema, []
    for c in cols:
        _, py_type, db_col = resolve_col(schema, c)
        layout, parent_ok = union_layout(py_type), col_presence(schema, db_col)
        if layout is not None and layout.use_slots:
            tag = typed_col(schema, f"{db_col}__{TYPE_TAG_FIELD}")
            conds.append(sa.and_(parent_ok, tag.is_not(None)))
            if str in layout.arms:
                sl = typed_col(schema, f"{db_col}__str")
                conds.append(sa.or_(tag != "str", sa.and_(sl.is_not(None), sl != "")))
            if float in layout.arms:
                conds.append(
                    sa.or_(
                        tag != "float",
                        _IsUnknownFloat(typed_col(schema, f"{db_col}__float")) == 0,
                    )
                )
            continue
        inner, is_opt = unwrap_optional(py_type)
        if isinstance(inner, type) and issubclass(inner, BaseModel):
            if parent_ok is not _SQL_TRUE:
                conds.append(parent_ok)
            continue
        col_c = typed_col(schema, db_col)
        if inner is float:
            conds.append(sa.and_(parent_ok, _IsUnknownFloat(col_c) == 0))
        elif is_opt or parent_ok is not _SQL_TRUE:
            conds.append(sa.and_(parent_ok, col_c.is_not(None)))
        if _is_str_or_str_literal(inner):
            conds.append(sa.and_(col_c.is_not(None), col_c != ""))
    return sa.and_(*conds) if conds else _SQL_TRUE


def can_have_invalid_key(chain: DataChain, cols: Sequence[str]) -> bool:
    schema = chain.signals_schema
    for c in cols:
        _, py_type, db_col = resolve_col(schema, c)
        inner, is_opt = unwrap_optional(py_type)
        if (
            is_opt
            or union_layout(py_type) is not None
            or inner in (str, float)
            or _is_str_or_str_literal(inner)
            or col_presence(schema, db_col) is not _SQL_TRUE
        ):
            return True
    return False


def _canonical_leaf_cols(
    alias: str,
    col_c: ColumnElement[Any],
    py_type: Any,
    *,
    is_nullable: bool = False,
    emit_np: bool = False,
) -> list[tuple[str, ColumnElement[Any], Any]]:
    inner, _ = unwrap_optional(py_type)
    if inner is float:
        # State tag: 0=NULL, 1=normal, 2=NaN (prevents NULL/NaN colliding with 0.0)
        norm_f = sa.case((_IsUnknownFloat(col_c) == 1, sa.literal(0.0)), else_=col_c)
        state_f = sa.case(
            (col_c.is_(None), 0), (_IsUnknownFloat(col_c) == 1, 2), else_=1
        )
        return [(alias, norm_f, float), (f"{alias}_np", state_f, int)]
    if inner in _SCALAR_PRIMS or _is_str_or_str_literal(inner):
        expr: ColumnElement[Any] = sa.func.coalesce(
            col_c, _default_expr_for_sql(py_type)
        )
        res_t: Any = str if _is_str_or_str_literal(inner) else inner
    else:
        expr, res_t = sa.func.coalesce(_ToStringNullable(col_c), sa.literal("")), str
    cols: list[tuple[str, ColumnElement[Any], Any]] = [(alias, expr, res_t)]
    if emit_np and is_nullable:
        cols.append((f"{alias}_np", sa.case((col_c.is_not(None), 1), else_=0), int))
    return cols


def canonical_key_cols(
    chain: DataChain, cols: Sequence[str], prefix: str, *, allow_null_keys: bool = False
) -> list[tuple[str, ColumnElement[Any], Any]]:
    """Build non-nullable scalar columns for SQL GROUP BY / JOIN on arbitrary keys."""
    schema, out, seen = chain.signals_schema, [], set()
    idx = 0
    for c in cols:
        lay = resolve_col_layout(schema, c)
        if lay.canon in seen:
            continue
        seen.add(lay.canon)
        if not is_plain_scalar_type(lay.source_type):
            for li, lf in enumerate(lay.leaves):
                out.extend(
                    _canonical_leaf_cols(
                        f"{prefix}_{idx}_{li}",
                        lf.expr,
                        lf.py_type,
                        is_nullable=lf.is_nullable,
                        emit_np=True,
                    )
                )
        else:
            lf = lay.leaves[0]
            out.extend(
                _canonical_leaf_cols(
                    f"{prefix}_{idx}",
                    lf.expr,
                    lay.source_type,
                    is_nullable=lf.is_nullable,
                    emit_np=allow_null_keys,
                )
            )
        idx += 1
    return out


# ---------------------------------------------------------------------------
# Retry column SQL builders (attempt, epoch, finished, uid)
# ---------------------------------------------------------------------------


@frozen
class RetryCols:
    attempt: str | None = None
    finished: str | None = None
    epoch: str | None = None
    uid: str | None = None

    def cols(self) -> list[str]:
        return [c for c in (self.attempt, self.finished, self.epoch, self.uid) if c]

    def excluding(self, chain: DataChain, col: str) -> RetryCols:
        """Return a copy omitting retry fields equal to or nested under ``col``."""
        canon = resolve_col_layout(chain.signals_schema, col).canon
        prefix = f"{canon}."
        drop = {
            f: None
            for f in ("attempt", "finished", "epoch", "uid")
            if (c := getattr(self, f)) is not None
            and (
                (rc := resolve_col_layout(chain.signals_schema, c).canon) == canon
                or rc.startswith(prefix)
            )
        }
        return attrs.evolve(self, **drop) if drop else self


def find_col(chain: DataChain, *candidates: str) -> str | None:
    for cand in candidates:
        try:
            chain.signals_schema.resolve(cand)
        except Exception:  # noqa: BLE001, S112
            continue
        return cand
    return None


def discover_retry_cols(
    chain: DataChain, *, need_retry: bool = True, need_uid: bool = True
) -> RetryCols:
    return RetryCols(
        attempt=find_col(chain, "run.attempt", "attempt") if need_retry else None,
        finished=find_col(chain, "run.finished", "finished") if need_retry else None,
        epoch=find_col(chain, "run.epoch", "epoch") if need_retry else None,
        uid=find_col(chain, "uid") if need_uid else None,
    )


def parse_int_col_sql(
    chain: DataChain,
    col: str | None,
    *,
    validate: bool = True,
) -> ColumnElement[Any]:
    """Build Int64 SQL expression for attempt/epoch and validate if needed."""
    if col is None:
        return sa.literal(1)
    schema = chain.signals_schema
    canon, _, db_col = resolve_col(schema, col)
    inner, _ = unwrap_optional(schema.get_column_type(canon))
    c = typed_col(schema, db_col)
    if inner is int:
        return sa.func.coalesce(c, 1)
    if inner is str:
        if validate and (bad := run_limit1(chain, _IsIntStr(c) == 0, col)) is not None:
            raise ValueError(f"invalid integer in {col!r}: {bad[0]!r}")
        return _ParseIntStr(c)
    if inner is float:
        in_rng = sa.and_(
            _IsFiniteBool(c) == 1,
            c >= sa.literal(float(-(1 << 63))),
            c < sa.literal(float(1 << 63)),
        )
        if validate:
            ok_f = sa.case(
                (
                    in_rng,
                    sa.case((c == sa.cast(sa.cast(c, Int64()), Float()), 1), else_=0),
                ),
                else_=0,
            )
            if (
                bad := run_limit1(chain, sa.and_(c.is_not(None), ok_f == 0), col)
            ) is not None:
                raise ValueError(f"invalid integer in {col!r}: {bad[0]!r}")
        return sa.case((sa.and_(c.is_not(None), in_rng), sa.cast(c, Int64())), else_=1)
    if validate and (bad := run_limit1(chain, c.is_not(None), col)) is not None:
        raise ValueError(f"invalid integer in {col!r}: {bad[0]!r}")
    return sa.literal(1)


def finished_sql_exprs(
    chain: DataChain, fin_c: str | None
) -> tuple[ColumnElement[Any], ColumnElement[Any], Any]:
    if fin_c is None:
        return sa.literal(0), sa.literal(0), int
    schema = chain.signals_schema
    canon, _, db_col = resolve_col(schema, fin_c)
    inner, _ = unwrap_optional(schema.get_column_type(canon))
    c = typed_col(schema, db_col)
    if inner in (datetime, int):
        return (
            sa.case((c.is_not(None), 1), else_=0),
            sa.func.coalesce(
                c, _datetime_literal_expr(_EPOCH_ZERO) if inner is datetime else 0
            ),
            inner,
        )
    if inner is float:
        ok = _IsFiniteBool(c) == 1
        return sa.case((ok, 1), else_=0), sa.case((ok, c), else_=0.0), float
    return sa.literal(0), sa.literal(0), int


def uid_tie_sql_exprs(
    chain: DataChain, uid_c: str | None
) -> tuple[ColumnElement[Any], ColumnElement[Any]]:
    if uid_c is None:
        return sa.literal(0), sa.literal("")
    schema = chain.signals_schema
    canon, _, db_col = resolve_col(schema, uid_c)
    inner, _ = unwrap_optional(schema.get_column_type(canon))
    c = typed_col(schema, db_col)
    s_e = c if inner is str else _ToStringNullable(c, is_bool=(inner is bool))
    return sa.case((c.is_not(None), 1), else_=0), sa.func.coalesce(s_e, "")


def retry_tie_specs(
    chain: DataChain, rcols: RetryCols, prefix: str
) -> list[tuple[str, ColumnElement[Any], Any]]:
    fp, fv, fv_t = finished_sql_exprs(chain, rcols.finished)
    up, us = uid_tie_sql_exprs(chain, rcols.uid)
    return [
        (f"{prefix}att", parse_int_col_sql(chain, rcols.attempt, validate=False), int),
        (f"{prefix}fp", fp, int),
        (f"{prefix}fv", fv, fv_t),
        (f"{prefix}up", up, int),
        (f"{prefix}us", us, str),
    ]


def retry_order_cols(
    schema: SignalSchema, prefix: str, *, include_uid: bool = True
) -> list[ColumnElement[Any]]:
    cols = ("att", "fp", "fv", "up", "us") if include_uid else ("att", "fp", "fv")
    return [typed_col(schema, f"{prefix}{c}").desc() for c in cols]


def filter_max_attempt_sql(
    chain: DataChain,
    part_specs: Sequence[tuple[str, ColumnElement[Any], Any]],
    ep_expr: ColumnElement[Any],
    att_col: str | None,
    payload_specs: Sequence[tuple[str, ColumnElement[Any], Any]] = (),
) -> DataChain:
    cols = [
        *part_specs,
        *payload_specs,
        ("_ep", ep_expr, int),
        ("_att", parse_int_col_sql(chain, att_col, validate=False), int),
    ]
    s1 = sql_project(chain, cols)
    s1s = s1.signals_schema
    part_k = [*(typed_col(s1s, n) for n, _, _ in part_specs), typed_col(s1s, "_ep")]
    return sql_project(
        s1,
        [
            *tcol_specs(s1s, [n for n, _, _ in cols]),
            (
                "_matt",
                sa.func.max(typed_col(s1s, "_att")).over(partition_by=part_k),
                int,
            ),
        ],
    ).filter(sa.column("_att") == sa.column("_matt"))


# ---------------------------------------------------------------------------
# Metadata compatibility SQL builders (require_equal)
# ---------------------------------------------------------------------------


def _is_unk_meta(col: ColumnElement[Any], py_type: Any) -> ColumnElement[Any]:
    inner, _ = unwrap_optional(py_type)
    if inner is float:
        return _IsUnknownFloat(col) == 1
    if _is_str_or_str_literal(inner):
        return sa.or_(col.is_(None), col == "")
    return col.is_(None)


def _meta_repr(col: ColumnElement[Any], py_type: Any) -> ColumnElement[Any]:
    inner, _ = unwrap_optional(py_type)
    kind = (
        "str"
        if _is_str_or_str_literal(inner)
        else {bool: "bool", int: "int", float: "float"}.get(inner, "other")
    )
    return _SqlRepr(col, kind)


class MetaLeafSpec(NamedTuple):
    alias: str
    expr: ColumnElement[Any]
    py_type: Any


class MetaGroupSpec(NamedTuple):
    col_name: str
    is_composite: bool
    leaves: list[MetaLeafSpec]
    presence_alias: str | None = None
    union_tag_alias: str | None = None
    union_str_alias: str | None = None
    union_float_alias: str | None = None


def extract_meta_leaves(
    chain: DataChain, req_cols: Sequence[str], prefix: str
) -> tuple[list[MetaGroupSpec], list[MetaLeafSpec]]:
    schema = chain.signals_schema
    grouped: list[MetaGroupSpec] = []
    flat: list[MetaLeafSpec] = []
    for ci, col_name in enumerate(req_cols):
        lay = resolve_col_layout(schema, col_name)
        col_specs, lf_map = [], {}
        for li, lf in enumerate(lay.leaves):
            alias = f"{prefix}_{ci}_{li}"
            sp = MetaLeafSpec(alias, lf.expr, lf.py_type)
            col_specs.append(sp)
            flat.append(sp)
            lf_map[lf.db_col] = alias
        pres_e = col_presence(schema, lay.db_col)
        pres_a: str | None = None
        if pres_e is not _SQL_TRUE:
            pres_a = f"{prefix}_{ci}_pres"
            flat.append(MetaLeafSpec(pres_a, sa.case((pres_e, 1), else_=0), int))
        u_tag = u_str = u_flt = None
        if (layout := union_layout(lay.source_type)) is not None and layout.use_slots:
            u_tag = lf_map.get(f"{lay.db_col}__{TYPE_TAG_FIELD}")
            u_str = lf_map.get(f"{lay.db_col}__str") if str in layout.arms else None
            u_flt = lf_map.get(f"{lay.db_col}__float") if float in layout.arms else None
        grouped.append(
            MetaGroupSpec(
                col_name,
                not is_plain_scalar_type(lay.source_type),
                col_specs,
                pres_a,
                u_tag,
                u_str,
                u_flt,
            )
        )
    return grouped, flat


def check_meta_compat_sql(
    grouped_meta: Sequence[MetaGroupSpec],
    base_prefix: str = "_b_",
    cand_prefix: str = "_c_",
    *,
    with_reason: bool,
) -> tuple[ColumnElement[Any], ColumnElement[Any] | None]:
    if not grouped_meta:
        return (
            (sa.cast(sa.literal("matched"), String()), _NULL_STR)
            if with_reason
            else (_SQL_TRUE, None)
        )

    def _scol(pfx: str, name: str) -> ColumnElement[Any]:
        return sa.column(f"{pfx}{name}")

    mis_conds: list[ColumnElement[Any]] = [
        _scol(base_prefix, "amb") == 1,
        _scol(cand_prefix, "amb") == 1,
    ]
    unk_conds: list[ColumnElement[Any]] = []
    m_parts: list[ColumnElement[Any]] = (
        [
            sa.case(
                (
                    _scol(pfx, "amb") == 1,
                    f"ambiguous duplicate rows in {side} with conflicting metadata",
                ),
                else_=_NULL_STR,
            )
            for pfx, side in ((base_prefix, "baseline"), (cand_prefix, "candidate"))
        ]
        if with_reason
        else []
    )
    u_parts: list[ColumnElement[Any]] = []

    def _comp_unk(grp: MetaGroupSpec, pfx: str) -> ColumnElement[Any]:
        ps: list[ColumnElement[Any]] = (
            [_scol(pfx, grp.presence_alias) == 0] if grp.presence_alias else []
        )
        if grp.union_tag_alias:
            tag = _scol(pfx, grp.union_tag_alias)
            if grp.union_str_alias:
                sc = _scol(pfx, grp.union_str_alias)
                ps.append(sa.and_(tag == "str", sa.or_(sc.is_(None), sc == "")))
            if grp.union_float_alias:
                ps.append(
                    sa.and_(
                        tag == "float",
                        _IsUnknownFloat(_scol(pfx, grp.union_float_alias)) == 1,
                    )
                )
        return sa.or_(*ps) if ps else _SQL_FALSE

    def _msg(
        cond: ColumnElement[Any], *parts: ColumnElement[Any]
    ) -> ColumnElement[Any]:
        body = parts[0] if len(parts) == 1 else _JoinNonNull("", *parts)
        return sa.case((cond, body), else_=_NULL_STR)

    for grp in grouped_meta:
        cn = grp.col_name
        if not grp.is_composite:
            sp = grp.leaves[0]
            bc, cc = _scol(base_prefix, sp.alias), _scol(cand_prefix, sp.alias)
            b_u, c_u = _is_unk_meta(bc, sp.py_type), _is_unk_meta(cc, sp.py_type)
            if grp.presence_alias:
                b_u = sa.or_(_scol(base_prefix, grp.presence_alias) == 0, b_u)
                c_u = sa.or_(_scol(cand_prefix, grp.presence_alias) == 0, c_u)
            unk, mismatch = (
                sa.or_(b_u, c_u),
                sa.and_(sa.not_(sa.or_(b_u, c_u)), bc != cc),
            )
            if with_reason:
                br, cr = _meta_repr(bc, sp.py_type), _meta_repr(cc, sp.py_type)
                m_parts.append(
                    _msg(mismatch, sa.literal(f"{cn}: "), br, sa.literal(" != "), cr)
                )
                u_parts.append(
                    _msg(
                        unk,
                        sa.literal(f"{cn}: unknown ("),
                        br,
                        sa.literal(" vs "),
                        cr,
                        sa.literal(")"),
                    )
                )
        else:
            unk = sa.or_(_comp_unk(grp, base_prefix), _comp_unk(grp, cand_prefix))
            lm = [
                null_safe_ne(_scol(base_prefix, sp.alias), _scol(cand_prefix, sp.alias))
                for sp in grp.leaves
            ]
            mismatch = sa.and_(sa.not_(unk), sa.or_(*lm) if lm else _SQL_FALSE)
            if with_reason:
                m_parts.append(_msg(mismatch, sa.literal(f"{cn}: mismatch")))
                u_parts.append(_msg(unk, sa.literal(f"{cn}: unknown")))
        unk_conds.append(unk)
        mis_conds.append(mismatch)

    has_mis, has_unk = (
        sa.or_(*mis_conds),
        sa.or_(*unk_conds) if unk_conds else _SQL_FALSE,
    )
    if not with_reason:
        return sa.and_(sa.not_(has_mis), sa.not_(has_unk)), None
    return (
        sa.case(
            (has_mis, "incompatible"), (has_unk, "unknown_metadata"), else_="matched"
        ),
        _JoinNonNull("; ", *m_parts, *u_parts),
    )


# ---------------------------------------------------------------------------
# Signed Int64 overflow-safe regression delta & shared arm deduplication
# ---------------------------------------------------------------------------


def metric_val_expr(spec: _MetricSQL, threshold: float | None) -> ColumnElement[Any]:
    """Return raw metric value, or 1.0/0.0 pass indicator when threshold is set."""
    if threshold is None:
        return spec.value
    return sa.case(
        (
            spec.passed.is_not(None),
            sa.case((is_true(spec.passed), 1.0), else_=0.0),
        ),
        else_=spec.value,
    )


def diff_delta_change_sql(
    b_val: ColumnElement[Any],
    c_val: ColumnElement[Any],
    b_ei: ColumnElement[Any],
    c_ei: ColumnElement[Any],
    b_pas: ColumnElement[Any],
    c_pas: ColumnElement[Any],
    b_pr_num: ColumnElement[Any] | None = None,
    b_pr_den: ColumnElement[Any] | None = None,
    c_pr_num: ColumnElement[Any] | None = None,
    c_pr_den: ColumnElement[Any] | None = None,
) -> tuple[ColumnElement[Any], ColumnElement[Any]]:
    max_i64, min_i64 = (1 << 63) - 1, -(1 << 63)
    safe = sa.or_(
        sa.and_(c_ei >= 0, b_ei >= 0),
        sa.and_(c_ei < 0, b_ei < 0),
        sa.and_(c_ei >= 0, b_ei < 0, max_i64 + b_ei >= c_ei),
        sa.and_(c_ei < 0, b_ei >= 0, min_i64 + b_ei <= c_ei),
    )
    delta = sa.case(
        (
            sa.and_(b_ei.is_not(None), c_ei.is_not(None), safe),
            sa.cast(c_ei - b_ei, Float()),
        ),
        else_=sa.cast(c_val, Float()) - sa.cast(b_val, Float()),
    )
    both_pas = sa.and_(b_pas.is_not(None), c_pas.is_not(None))
    both_ei = sa.and_(b_ei.is_not(None), c_ei.is_not(None))
    b_pt, c_pt = is_true(b_pas), is_true(c_pas)
    pr_branches: list[tuple[ColumnElement[Any], ColumnElement[Any]]] = []
    if (
        b_pr_num is not None
        and b_pr_den is not None
        and c_pr_num is not None
        and c_pr_den is not None
    ):
        both_pr = sa.and_(
            b_pr_num.is_not(None),
            b_pr_den.is_not(None),
            c_pr_num.is_not(None),
            c_pr_den.is_not(None),
        )
        # Cross-multiply exact integer pass counts to avoid float division drift.
        c_lhs = sa.func.coalesce(c_pr_num, 0) * sa.func.coalesce(b_pr_den, 0)
        b_rhs = sa.func.coalesce(b_pr_num, 0) * sa.func.coalesce(c_pr_den, 0)
        pr_branches.append(
            (
                both_pr,
                sa.case(
                    (c_lhs < b_rhs, sa.literal("regressed")),
                    (c_lhs > b_rhs, sa.literal("improved")),
                    else_=sa.literal("same"),
                ),
            )
        )
    change = sa.case(
        *pr_branches,
        (
            both_pas,
            sa.case(
                (sa.and_(b_pt, sa.not_(c_pt)), sa.literal("regressed")),
                (sa.and_(sa.not_(b_pt), c_pt), sa.literal("improved")),
                else_=sa.literal("same"),
            ),
        ),
        (
            both_ei,
            sa.case(
                (c_ei < b_ei, sa.literal("regressed")),
                (c_ei > b_ei, sa.literal("improved")),
                else_=sa.literal("same"),
            ),
        ),
        else_=sa.case(
            (delta < 0.0, sa.literal("regressed")),
            (delta > 0.0, sa.literal("improved")),
            else_=sa.literal("same"),
        ),
    )
    return delta, change


class OrigKeyLeaf(NamedTuple):
    source_db: str
    alias: str
    py_type: Any


class OrigKeyMapping(NamedTuple):
    unique_leaves: list[OrigKeyLeaf]
    out_leaf_refs: list[tuple[str, str, Any]]


def build_orig_key_mapping(
    chain: DataChain, on_cols: Sequence[str], key_names: Sequence[str], prefix: str
) -> OrigKeyMapping:
    schema = chain.signals_schema
    unique_leaves: list[OrigKeyLeaf] = []
    db_map: dict[str, tuple[str, Any]] = {}
    out_refs: list[tuple[str, str, Any]] = []
    for ci, (col, kname) in enumerate(zip(on_cols, key_names, strict=True)):
        lay = resolve_col_layout(schema, col)
        for li, (lf, o_lf) in enumerate(
            zip(lay.leaves, lay.out_leaves(kname), strict=True)
        ):
            if lf.db_col not in db_map:
                alias = f"{prefix}_{ci}_{li}"
                db_map[lf.db_col] = (alias, lf.py_type)
                unique_leaves.append(OrigKeyLeaf(lf.db_col, alias, lf.py_type))
            out_refs.append((o_lf, *db_map[lf.db_col]))
    return OrigKeyMapping(unique_leaves, out_refs)


def col_disagrees_agg_cond(
    cols_and_types: Sequence[tuple[ColumnElement[Any], Any]],
) -> ColumnElement[Any]:
    if not cols_and_types:
        return _SQL_FALSE
    cnt_all, dis = sa.func.count(), []
    for mc, pt in cols_and_types:
        c = mc if unwrap_optional(pt)[0] in _SCALAR_PRIMS else _ToStringNullable(mc)
        nn = sa.func.count(c)
        dis.append(
            sa.and_(nn > 0, sa.or_(nn < cnt_all, sa.func.min(c) != sa.func.max(c)))
        )
    return sa.and_(cnt_all > 1, sa.or_(*dis))


def meta_disagrees_agg_expr(
    cols_and_types: Sequence[tuple[ColumnElement[Any], Any]],
) -> ColumnElement[Any]:
    if not cols_and_types:
        return sa.literal(0)
    return sa.case((col_disagrees_agg_cond(cols_and_types), 1), else_=0)


def _metric_win_tie_order(s1s: SignalSchema, p: str) -> list[ColumnElement[Any]]:
    st, val, ei, pas = (typed_col(s1s, f"{p}{k}") for k in ("st", "val", "ei", "pas"))
    max_i64, min_f, up_f = (1 << 63) - 1, float(-(1 << 63)), float(1 << 63)
    f_i64 = sa.case(
        (
            sa.and_(
                val.is_not(None), _IsFiniteBool(val) == 1, val >= min_f, val < up_f
            ),
            sa.cast(val, Int64()),
        ),
        else_=0,
    )
    int_tie = sa.case(
        (ei.is_(None), 0), (val >= up_f, (ei - max_i64) - 1), else_=ei - f_i64
    )
    return [
        sa.case((st == 1, 3), (st == 3, 2), else_=1).desc(),
        sa.case((sa.or_(ei.is_not(None), val.is_not(None)), 1), else_=0).desc(),
        sa.func.coalesce(val, 0.0).desc(),
        int_tie.desc(),
        sa.case((pas.is_(None), -1), (is_true(pas), 1), else_=0).desc(),
    ]


def dedup_arm_sql(
    arm_chain: DataChain,
    *,
    jk_cols: list[tuple[str, ColumnElement[Any], Any]],
    orig_leaves: Sequence[OrigKeyLeaf],
    meta_flat: list[MetaLeafSpec],
    ep_expr: ColumnElement[Any],
    rcols: RetryCols,
    metric: str | None = None,
    errors: ErrorPolicy = "exclude",
    threshold: float | None = None,
    attempts: Literal["latest", "all"],
    side_prefix: str,
    arm_prefix_cols: list[tuple[str, ColumnElement[Any], Any]] | None = None,
    extra_cols: list[tuple[str, ColumnElement[Any], Any]] | None = None,
    binarize_threshold: bool = False,
) -> tuple[DataChain, list[str]]:
    """Deduplicate valid-key rows of an arm chain in SQL."""
    p, schema = side_prefix, arm_chain.signals_schema
    pref = arm_prefix_cols or []
    jkeys = [n for n, _, _ in [*pref, *jk_cols]] + (
        ["_p_ep"] if attempts == "latest" else []
    )
    metric_spec = (
        metric_sql_spec(arm_chain, metric, errors=errors, threshold=threshold)
        if metric is not None
        else None
    )

    uid_l = (
        [
            (f"{p}uid_{i}", lf.expr, lf.py_type)
            for i, lf in enumerate(resolve_col_layout(schema, rcols.uid).leaves)
        ]
        if rcols.uid is not None
        else []
    )
    base: list[tuple[str, ColumnElement[Any], Any]] = [
        *pref,
        *jk_cols,
        ("_p_ep", ep_expr, int),
        *[
            (f"{p}{lf.alias}", typed_col(schema, lf.source_db), lf.py_type)
            for lf in orig_leaves
        ],
        *[(f"{p}{m.alias}", m.expr, m.py_type) for m in meta_flat],
        *uid_l,
        *[(f"{p}{xn}", xe, xt) for xn, xe, xt in (extra_cols or [])],
    ]
    if metric_spec is not None:
        val_expr = (
            metric_val_expr(metric_spec, threshold)
            if binarize_threshold
            else metric_spec.value
        )
        base.extend(
            [
                (f"{p}st", metric_spec.status, int),
                (f"{p}val", val_expr, float | None),
                (f"{p}pas", metric_spec.passed, bool | None),
                (f"{p}ei", metric_spec.exact_int, int | None),
                (f"{p}mst", metric_spec.m_status, str | None),
                (f"{p}mcs", metric_spec.m_cause, str | None),
            ]
        )
    if attempts == "all":
        return sql_project(
            arm_chain,
            [*base, (f"{p}in", sa.literal(1), int), (f"{p}amb", sa.literal(0), int)],
        ), jkeys

    s1 = sql_project(arm_chain, [*base, *retry_tie_specs(arm_chain, rcols, "_p_")])
    s1s = s1.signals_schema
    part = [typed_col(s1s, k) for k in jkeys]
    top_ord = retry_order_cols(s1s, "_p_", include_uid=False)
    win_ord = [
        *retry_order_cols(s1s, "_p_"),
        *(_metric_win_tie_order(s1s, p) if metric_spec is not None else ()),
    ]
    base_t = {n: t for n, _, t in base}
    non_keys = [n for n in base_t if n not in jkeys]
    # Distinct subquery column names prevent legacy ClickHouse analyzer
    # alias-shadowing (ILLEGAL_AGGREGATION) inside aggregates below.
    src_name = {n: f"_src_{i}" for i, n in enumerate(non_keys)}
    top = sql_project(
        s1,
        [
            *tcol_specs(s1s, jkeys),
            *[(src_name[n], typed_col(s1s, n), base_t[n]) for n in non_keys],
            (
                "_p_trk",
                sa.func.dense_rank().over(partition_by=part, order_by=top_ord),
                int,
            ),
            (
                "_p_rn",
                sa.func.row_number().over(partition_by=part, order_by=win_ord),
                int,
            ),
        ],
    ).filter(sa.column("_p_trk") == 1)

    ts, win = top.signals_schema, sa.column("_p_rn") == 1
    amb = meta_disagrees_agg_expr(
        [(typed_col(ts, src_name[f"{p}{m.alias}"]), m.py_type) for m in meta_flat]
    )
    deduped = sql_project(
        top,
        [
            *tcol_specs(ts, jkeys),
            (f"{p}in", sa.literal(1), int),
            *[
                (n, _PairPick(typed_col(ts, src_name[n]), win), base_t[n])
                for n in non_keys
            ],
            (f"{p}amb", amb, int),
        ],
        group_by=[typed_col(ts, k) for k in jkeys],
    )
    return deduped, jkeys
