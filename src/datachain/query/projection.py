"""L3 query projection compiler and unified subquery column binding.

Owns:
- Subquery column rebinding (``bind_subquery_cols``, ``bind_shared_names``)
  including long-identifier binding for ClickHouse alias preservation.
- Multi-stage SQL projection compilation (``compile_stage_projections``) with
  automatic backwards column liveness pruning and output-alias shadowing
  isolation.
"""

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql.elements import ColumnClause, Label
from sqlalchemy.sql.selectable import Exists, Select, SelectBase

from datachain.lib.schema.graph import ascii_lower
from datachain.lib.utils import unique_name
from datachain.query.schema import C, iter_expr_nodes, map_sa_expr
from datachain.query.schema_sql import coerce_type

_LONG_IDENT_THRESHOLD = 60


def referenced_columns(expr: Any) -> set[str]:
    """Return non-literal column names referenced by ``expr`` outside subqueries."""
    return {
        el.name
        for el in iter_expr_nodes(
            expr, stop_at=lambda n: isinstance(n, (SelectBase, Exists))
        )
        if isinstance(el, ColumnClause) and not el.is_literal and el.name
    }


def bind_subquery_cols(expr: Any, subquery: sa.Subquery) -> Any:
    """Bind unbound non-literal column references in ``expr`` to ``subquery.c``."""

    def bind(element: Any) -> Any:
        if (
            isinstance(element, ColumnClause)
            and not element.is_literal
            and element.table is None
            and getattr(element.name, "quote", None) is not False
            and (col := subquery.c.get(element.name)) is not None
        ):
            if (
                not isinstance(element.type, sa.types.NullType)
                and element.type is not col.type
            ):
                return coerce_type(col, element.type)
            return col
        return None

    return map_sa_expr(expr, bind)


def bind_shared_names(cols: Iterable[Any], query: Select) -> tuple[Any, ...]:
    """Bind bare column names shared across sources (or long names) to ``query``."""
    seen: set[str] = set()
    shared: set[str] = set()
    for source in query.columns_clause_froms:
        shared |= seen & set(source.c.keys())
        seen |= set(source.c.keys())
    names = {
        name: c.element if isinstance(c, Label) else c
        for name, c in query.selected_columns.items()
        if name in shared
        or (isinstance(c, ColumnClause) and len(name) > _LONG_IDENT_THRESHOLD)
    }
    if not names:
        return tuple(cols)

    def bind(element: Any) -> Any:
        if isinstance(element, C) and element.table is None:
            return names.get(element.name)
        return None

    return tuple(
        names.get(C(c).name, c) if isinstance(c, str) else map_sa_expr(c, bind)
        for c in cols
    )


def _labeled(name: str, expr: Any) -> Any:
    if isinstance(expr, Label) and expr.name == name:
        return expr
    return expr.label(name)


def compile_stage_projections(
    stages: Sequence[Mapping[str, Any]],
    output_cols: Sequence[str],
    *,
    stage0_outputs: Mapping[str, Any] | None = None,
    reserved_names: AbstractSet[str] = frozenset(),
) -> tuple[list[list[Any]], bool]:
    """Compile ordered projection stages into per-stage ``SELECT`` column lists.

    Performs:
    - Output-alias isolation for ``stage0_outputs`` when multiple stages exist
      or an output alias shadows a column in ``reserved_names`` or referenced
      by stage 0 (preventing ClickHouse output-alias self-shadowing).
    - Backwards column liveness pruning so intermediate stages carry only
      columns needed by downstream stages or ``output_cols``.

    Returns ``(stage_select_lists, needs_barrier)``.
    """
    work: list[dict[str, Any]] = [dict(s) for s in stages]
    if stage0_outputs:
        if not work:
            work.append({})
        stage0_refs = {
            ascii_lower(ref)
            for expr in work[0].values()
            for ref in referenced_columns(expr)
        }
        reserved_ci = {ascii_lower(n) for n in reserved_names} | stage0_refs
        used_names = set(reserved_names) | set(output_cols) | set(stage0_outputs)
        for s in work:
            used_names.update(s)

        needs_isolate = len(work) > 1 or any(
            ascii_lower(name) in reserved_ci for name in stage0_outputs
        )
        if needs_isolate:
            if len(work) == 1:
                work.append({})
            for name, expr in stage0_outputs.items():
                tmp = unique_name(f"__dc_proj_{name}", used_names)
                used_names.add(tmp)
                work[0][tmp] = _labeled(tmp, expr)
                inner_type = getattr(expr, "type", None)
                ref_col: Any = (
                    coerce_type(C(tmp), inner_type)
                    if inner_type is not None
                    and not isinstance(inner_type, sa.types.NullType)
                    else C(tmp)
                )
                work[-1][name] = ref_col.label(name)
        else:
            for name, expr in stage0_outputs.items():
                work[0][name] = _labeled(name, expr)

    if not work or all(not s for s in work):
        return [list(output_cols)], False

    # Backwards liveness: live[i] = columns stage i must output.
    live: list[set[str]] = [set() for _ in work]
    live[-1] = set(output_cols)
    for i in range(len(work) - 1, 0, -1):
        stage = work[i]
        needed = set(live[i]) - stage.keys()
        for name, expr in stage.items():
            if name in live[i]:
                needed.update(referenced_columns(expr))
        live[i - 1] = needed

    output_order = list(output_cols)
    output_set = set(output_order)
    compiled: list[list[Any]] = []
    for i, stage in enumerate(work):
        if i < len(work) - 1:
            cols = [c for c in output_order if c in live[i]]
            cols.extend(sorted(live[i] - output_set))
        else:
            cols = output_order
        compiled.append([_labeled(c, stage[c]) if c in stage else c for c in cols])
    return compiled, True
