from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, TypeVar, Union, get_args, get_origin

from datachain.data_storage.warehouse import UnnestColumnSpec
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    arm_selector,
    is_sequence_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import TYPE_TAG_FIELD, SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.sql.types import Int64, SQLType, String

if TYPE_CHECKING:
    from datachain.lib.data_model import DataType

    from .datachain import DataChain

    _ChainT = TypeVar("_ChainT", bound=DataChain)


def _normalize_literal_union(elem_inner: Any) -> Any:
    if get_origin(elem_inner) not in (Union, UnionType):
        return elem_inner
    arms = get_args(elem_inner)
    if not all(a is str or get_origin(a) is Literal for a in arms):
        return elem_inner
    if any(a is str for a in arms):
        return str
    vals = tuple(v for a in arms for v in get_args(a))
    return Literal[vals]


def _unnest_leaf_sql_type(
    elem_schema: SignalSchema, path: list[str], field_type: Any
) -> Any:
    inner_type, is_optional = unwrap_optional(field_type)
    sql_type = python_to_sql(inner_type)
    if sql_type is str:
        sql_type = String()
    elif isinstance(sql_type, type):
        sql_type = sql_type()
    db_col = DEFAULT_DELIMITER.join(path)
    py_type = getattr(sql_type, "python_type", None)
    if elem_schema.is_nullable_column(db_col, field_type) or (
        py_type in NULLABLE_SCALARS
        and (is_optional or elem_schema.enclosing_type_tag(db_col) is not None)
    ):
        sql_type = SQLType.as_nullable(sql_type)
    return sql_type


def _validate_unnest_element_type(
    col: str,
    elem_type: Any,
    seen: set[type] | None = None,
) -> None:
    """Recursively reject tagged multi-arm Union elements or model fields."""
    if (layout := union_layout(elem_type)) is not None and layout.use_slots:
        raise DataChainColumnError(
            col,
            f"unnest() does not support multi-arm Union elements: {elem_type}",
        )
    inner, _ = unwrap_optional(elem_type)
    if not ModelStore.is_pydantic(inner):
        return
    visited = set() if seen is None else seen
    if inner in visited:
        return
    visited.add(inner)
    for field_name, field_info in inner.model_fields.items():
        anno = field_info.annotation
        if anno is None:
            continue
        if (f_layout := union_layout(anno)) is not None and f_layout.use_slots:
            raise DataChainColumnError(
                col,
                f"unnest() does not support multi-arm Union field "
                f"'{field_name}' in {inner.__name__}: {anno}",
            )
        field_inner, _ = unwrap_optional(anno)
        if ModelStore.is_pydantic(field_inner):
            _validate_unnest_element_type(col, field_inner, visited)


def _build_unnest_output_specs(
    output_name: str,
    elem_inner: Any,
    out_elem_type: "DataType",
) -> list[UnnestColumnSpec]:
    elem_schema = SignalSchema({output_name: out_elem_type})
    if not ModelStore.is_pydantic(elem_inner):
        sql_type = _unnest_leaf_sql_type(elem_schema, [output_name], out_elem_type)
        return [UnnestColumnSpec(name=output_name, sql_type=sql_type)]

    output_specs: list[UnnestColumnSpec] = []
    for path, field_type, has_subtree, _ in elem_schema.get_flat_tree():
        if has_subtree:
            continue
        db_name = DEFAULT_DELIMITER.join(path)
        sql_type = _unnest_leaf_sql_type(elem_schema, path, field_type)
        if path[-1] == TYPE_TAG_FIELD:
            parent_path = DEFAULT_DELIMITER.join(path[:-1])
            parent_type = elem_schema.get_column_type(parent_path, with_subtree=True)
            parent_inner, _ = unwrap_optional(parent_type)
            tag_value = arm_selector(parent_inner)
            output_specs.append(
                UnnestColumnSpec(
                    name=db_name,
                    sql_type=sql_type,
                    field_path=tuple(path[1:-1]),
                    type_tag=tag_value,
                )
            )
        else:
            output_specs.append(
                UnnestColumnSpec(
                    name=db_name,
                    sql_type=sql_type,
                    field_path=tuple(path[1:]),
                )
            )
    return output_specs


def _validate_unnest_target_name(name: str, kind: str) -> None:
    """Validate that an unnest output or index column name is well-formed."""
    if isinstance(name, str) and (name == "sys" or name.startswith("sys__")):
        raise DataChainColumnError(
            name,
            f"{kind.capitalize()} column name '{name}' is reserved for system columns",
        )
    if (
        not isinstance(name, str)
        or not name.strip()
        or "." in name
        or DEFAULT_DELIMITER in name
    ):
        raise DataChainParamsError(f"Invalid {kind} column name for unnest(): {name!r}")


def _extract_unnest_element_type(col: str, col_type: "DataType") -> Any:
    """Validate a typed homogeneous sequence column and return its element type."""
    inner_type, _ = unwrap_optional(col_type)
    if not is_sequence_annotation(inner_type):
        raise DataChainColumnError(
            col, f"unnest() requires a list/sequence column, got {col_type}"
        )

    seq_args = get_args(inner_type)
    if get_origin(inner_type) is tuple:
        if not seq_args or len(seq_args) != 2 or seq_args[1] is not Ellipsis:
            raise DataChainColumnError(
                col,
                f"unnest() requires a homogeneous sequence column "
                f"(e.g. list[T] or tuple[T, ...]), got {col_type}",
            )
    elif not seq_args:
        raise DataChainColumnError(
            col,
            f"unnest() requires a typed list column (e.g. list[str]), got {col_type}",
        )

    elem_type = seq_args[0]
    _validate_unnest_element_type(col, elem_type)
    return elem_type


def _validate_unnest_name_conflicts(
    col: str,
    output_name: str,
    index: str | None,
    base_values: "dict[str, DataType]",
    drop_source: bool,
) -> None:
    """Reject logical schema collisions for unnest output and index columns."""
    if output_name in base_values and (not drop_source or output_name != col):
        raise DataChainColumnError(
            output_name, f"Output column '{output_name}' already exists"
        )

    if index is not None:
        if index == output_name:
            raise DataChainColumnError(
                index,
                f"Index column '{index}' conflicts with output column",
            )
        if index in base_values and (not drop_source or index != col):
            raise DataChainColumnError(index, f"Index column '{index}' already exists")


def _validate_unnest_physical_conflicts(
    signals_schema: SignalSchema,
    db_col: str,
    output_name: str,
    index: str | None,
    drop_source: bool,
    output_specs: list[UnnestColumnSpec],
) -> None:
    """Reject physical DB column collisions for unnest output and index columns."""
    dropped_phys = {db_col.casefold()} if drop_source else set()
    existing_phys = {
        str(c).casefold(): str(c)
        for c in signals_schema.db_signals()
        if str(c).casefold() not in dropped_phys
    }
    for spec in output_specs:
        if spec.name.casefold() in existing_phys:
            raise DataChainColumnError(
                output_name,
                f"Output column '{spec.name}' conflicts with existing column "
                f"'{existing_phys[spec.name.casefold()]}'",
            )
    if index is not None and index.casefold() in existing_phys:
        raise DataChainColumnError(
            index,
            f"Index column '{index}' conflicts with existing column "
            f"'{existing_phys[index.casefold()]}'",
        )


def unnest_chain(
    chain: "_ChainT",
    col: str,
    *,
    output: str | None = None,
    index: str | None = None,
    keep_empty: bool = False,
) -> "_ChainT":
    """Validate inputs and build the unnest step for ``DataChain.unnest``."""
    if not isinstance(col, str) or not col:
        raise DataChainParamsError("unnest() requires a non-empty column name")

    col_type = chain.signals_schema.get_column_type(col)
    db_col = chain.signals_schema.to_db_col(col)
    base_values = chain.signals_schema.clone_without_sys_signals().values
    is_nested = col not in base_values

    if is_nested and not output:
        raise DataChainParamsError(
            "output must be specified when unnesting a nested column"
        )

    output_name = output if output is not None else col
    _validate_unnest_target_name(output_name, "output")
    if index is not None:
        _validate_unnest_target_name(index, "index")

    elem_type = _extract_unnest_element_type(col, col_type)
    elem_inner, elem_is_optional = unwrap_optional(elem_type)
    elem_inner = _normalize_literal_union(elem_inner)
    drop_source = not is_nested

    _validate_unnest_name_conflicts(col, output_name, index, base_values, drop_source)

    out_elem_type: DataType = (
        SignalSchema._optionalize(elem_inner, True)
        if (keep_empty or elem_is_optional)
        else elem_inner
    )
    output_specs = _build_unnest_output_specs(output_name, elem_inner, out_elem_type)
    _validate_unnest_physical_conflicts(
        chain.signals_schema,
        db_col,
        output_name,
        index,
        drop_source,
        output_specs,
    )

    if drop_source:
        new_values: dict[str, DataType] = {
            (output_name if k == col else k): (out_elem_type if k == col else v)
            for k, v in base_values.items()
        }
    else:
        new_values = dict(base_values)
        new_values[output_name] = out_elem_type

    index_col_spec: tuple[str, Any] | None = None
    if index is not None:
        if keep_empty:
            index_py_type: DataType = SignalSchema._optionalize(int, True)
            index_sql_type: Any = SQLType.as_nullable(Int64())
        else:
            index_py_type = int
            index_sql_type = Int64()
        index_col_spec = (index, index_sql_type)
        new_values[index] = index_py_type

    return chain._evolve(
        query=chain._query.unnest(
            source_col=db_col,
            output_columns=output_specs,
            drop_source=drop_source,
            index_col=index_col_spec,
            keep_empty=keep_empty,
        ),
        signal_schema=SignalSchema(new_values),
        _sys=False,
    )
