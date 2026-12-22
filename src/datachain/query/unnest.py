import hashlib
from typing import TYPE_CHECKING, Any

from attrs import frozen

from datachain.data_storage.warehouse import UnnestColumnSpec
from datachain.sql.types import SQLType

from .dataset import Step, step_result

if TYPE_CHECKING:
    from .dataset import QueryGenerator, QueryState, StepResult


def _sql_type_hash_key(sql_type: Any) -> str:
    if isinstance(sql_type, SQLType):
        return repr(sql_type.to_dict())
    return repr(sql_type)


@frozen
class SQLUnnest(Step):
    source_col: str
    output_columns: tuple[UnnestColumnSpec, ...]
    drop_source: bool = True
    index_col: tuple[str, Any] | None = None
    keep_empty: bool = False

    def hash_inputs(self) -> str:
        parts = [
            self.source_col,
            repr(
                [
                    (c.name, _sql_type_hash_key(c.sql_type), c.field_path, c.type_tag)
                    for c in self.output_columns
                ]
            ),
            str(self.drop_source),
            repr(
                (self.index_col[0], _sql_type_hash_key(self.index_col[1]))
                if self.index_col is not None
                else None
            ),
            str(self.keep_empty),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def used_columns(self) -> set[str]:
        return {self.source_col}

    def apply(
        self,
        query_generator: "QueryGenerator",
        temp_tables: list[str],
        state: "QueryState",
        **kwargs,
    ) -> "StepResult":
        if state.has_finalizing_clause:
            query_generator = state.emit_boundary(query_generator)

        query = query_generator.select()
        new_query = state.warehouse.unnest_query(
            query,
            self.source_col,
            self.output_columns,
            drop_source=self.drop_source,
            index_col=self.index_col,
            keep_empty=self.keep_empty,
        )
        state.reset()

        def q(*columns):
            return new_query.with_only_columns(*columns)

        return step_result(q, new_query.selected_columns)
