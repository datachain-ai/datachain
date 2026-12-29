from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import sqlalchemy as sa
from attrs import frozen
from sqlalchemy.sql.elements import ColumnClause, ColumnElement
from sqlalchemy.sql.selectable import TableClause

from datachain.func.conditional import _NanToNull
from datachain.sql.types import Float as DCFloat
from datachain.utils import safe_closing

if TYPE_CHECKING:
    from datachain.query.dataset import DatasetQuery, SQLJoin


def flatten_keys(keys: Sequence[ColumnElement]) -> list[ColumnElement]:
    scalar_keys: list[ColumnElement] = []
    for k in keys:
        if isinstance(k, (sa.sql.elements.Label, sa.sql.elements.Grouping)):
            elem = k.element
            if isinstance(elem, ColumnElement):
                scalar_keys.extend(flatten_keys([elem]))
            else:
                scalar_keys.append(k)
        elif isinstance(k, sa.sql.elements.Tuple):
            scalar_keys.extend(flatten_keys(list(k.clauses)))
        else:
            scalar_keys.append(k)
    return scalar_keys


@frozen
class MergeValidation:
    mode: str
    left_keys: tuple[ColumnElement, ...]
    right_keys: tuple[ColumnElement, ...]
    on: Any
    right_on: Any

    def _validate_key_sides(self, left_name: str, right_name: str) -> None:
        for keys, expected, side in (
            (self.left_keys, left_name, "left"),
            (self.right_keys, right_name, "right"),
        ):
            for key in keys:
                for el in sa.sql.visitors.iterate(key):
                    if (
                        isinstance(el, ColumnClause)
                        and isinstance(el.table, TableClause)
                        and el.table.name != expected
                    ):
                        from datachain.lib.dc.merge import DatasetMergeError

                        raise DatasetMergeError(
                            self.on,
                            self.right_on,
                            f"Validated merge {side} key cannot reference the "
                            "opposite dataset",
                        )

    def _check_unique(
        self,
        join: "SQLJoin",
        source: sa.Subquery,
        side: Literal["left", "right"],
    ) -> None:
        keys = self.left_keys if side == "left" else self.right_keys
        q1, q2 = (source, None) if side == "left" else (None, source)
        bound_keys = [join.bind_and_validate_expression(k, q1, q2) for k in keys]
        scalar_keys = flatten_keys(bound_keys)
        if not scalar_keys:
            from datachain.lib.dc.merge import DatasetMergeError

            raise DatasetMergeError(
                self.on, self.right_on, "Merge keys must not be empty"
            )
        key_subq = (
            sa.select(*(k.label(f"_k{i}") for i, k in enumerate(scalar_keys)))
            .select_from(source)
            .subquery()
        )
        key_cols = list(key_subq.c)
        not_null_preds = [
            _NanToNull(c).is_not(None)
            if isinstance(c.type, (DCFloat, sa.Float))
            else c.is_not(None)
            for c in key_cols
        ]
        dup_query = (
            sa.select(*key_cols)
            .select_from(key_subq)
            .where(sa.and_(*not_null_preds))
            .group_by(*key_cols)
            .having(sa.func.count() > 1)
            .limit(1)
        )
        with safe_closing(join.catalog.warehouse.execute(dup_query)) as rows:
            if (dup_row := next(iter(rows), None)) is not None:
                from datachain.lib.dc.merge import DatasetMergeError

                dup_key = dup_row[0] if len(dup_row) == 1 else tuple(dup_row)
                raise DatasetMergeError(
                    self.on,
                    self.right_on,
                    f"Merge keys are not unique in {side} dataset "
                    f"(duplicate key: {dup_key!r}); "
                    f"not a {self.mode} merge",
                )

    def prepare_sides(
        self, join: "SQLJoin", temp_tables: list[str]
    ) -> tuple[sa.Subquery, sa.Subquery]:
        self._validate_key_sides(join.query1.table.name, join.query2.table.name)
        check_l = self.mode in ("one_to_one", "one_to_many")
        check_r = self.mode in ("one_to_one", "many_to_one")
        sides: list[tuple[Literal["left", "right"], DatasetQuery, tuple, bool]] = [
            ("left", join.query1, join.left_tags, check_l),
            ("right", join.query2, join.right_tags, check_r),
        ]
        # Fail fast: when only right is validated (m:1), check it before running left.
        if check_r and not check_l:
            sides.reverse()
        prepared: dict[str, sa.Subquery] = {}
        for side, dq, tags, check in sides:
            # Snapshot validated non-static sides once so uniqueness check and
            # join read identical rows even when steps are non-deterministic.
            q = join.get_query(dq, temp_tables, tags, materialize=check)
            if check:
                self._check_unique(join, q, side)
            prepared[side] = q
        return prepared["left"], prepared["right"]
