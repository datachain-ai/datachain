from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sqlalchemy import TableClause

    from datachain import DataType
    from datachain.lib.signal_schema import SignalSchema
    from datachain.query.schema import Column


class Function:
    __metaclass__ = ABCMeta

    name: str
    cols: Sequence[Any]
    args: Sequence[Any]
    kwargs: dict[str, Any]
    col_label: str | None = None
    result_type: "DataType | None" = None
    is_agg: bool = False
    is_window: bool = False
    window: Any = None
    _nullable: bool | None = None

    @abstractmethod
    def get_column(
        self,
        signals_schema: "SignalSchema | None" = None,
        label: str | None = None,
        table: "TableClause | None" = None,
    ) -> "Column":
        pass

    def _infer_result_type(self, binder: Any) -> "DataType":
        raise NotImplementedError

    def _can_be_null(self, binder: Any) -> bool:
        raise NotImplementedError

    def _validate_nullable(self, binder: Any, col_type: "DataType") -> None:
        pass

    def _build_column(self, binder: Any, label: str | None = None) -> "Column":
        raise NotImplementedError
