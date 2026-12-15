from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, TypeVar, Union, get_args, get_origin

from datachain.data_storage.warehouse import UnnestColumnSpec
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    as_optional,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.schema.graph import SchemaNode
from datachain.lib.schema.resolver import resolve_node
from datachain.lib.signal_schema import SignalSchema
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


def _unnest_node_sql_type(node: SchemaNode) -> Any:
    inner_type, _ = unwrap_optional(node.typ)
    sql_type = python_to_sql(inner_type)
    if sql_type is str:
        sql_type = String()
    elif isinstance(sql_type, type):
        sql_type = sql_type()
    py_type = getattr(sql_type, "python_type", None)
    if node.is_nullable() or (py_type in NULLABLE_SCALARS and node.can_be_null()):
        sql_type = SQLType.as_nullable(sql_type)
    return sql_type


def _validate_unnest_element_schema(
    col: str,
    elem_type: Any,
    elem_schema: SignalSchema,
) -> None:
    """Reject tagged multi-arm Union elements or model fields via the compiled graph."""
    for node in elem_schema.graph.tagged_roots:
        if not node.is_multiarm_union:
            continue
        if node.depth == 0:
            raise DataChainColumnError(
                col,
                f"unnest() does not support multi-arm Union elements: {elem_type}",
            )
        parent = elem_schema.graph.by_dotted[".".join(node.path[:-1])]
        parent_name = (
            parent.model_cls.__name__ if parent.model_cls is not None else parent.dotted
        )
        raise DataChainColumnError(
            col,
            f"unnest() does not support multi-arm Union field "
            f"'{node.raw_name}' in {parent_name}: {node.typ}",
        )


def _build_unnest_output_specs(
    output_name: str,
    elem_schema: SignalSchema,
) -> list[UnnestColumnSpec]:
    root = elem_schema.graph.roots[output_name]
    if root.is_leaf:
        return [
            UnnestColumnSpec(name=output_name, sql_type=_unnest_node_sql_type(root))
        ]

    return [
        UnnestColumnSpec(
            name=node.db_name,
            sql_type=_unnest_node_sql_type(node),
            field_path=node.logical_path[1:],
            type_tag=elem_schema.graph.optional_tag_arm(node),
        )
        for node in elem_schema.graph.all_leaves
    ]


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

    return seq_args[0]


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
        c.casefold(): c
        for c in signals_schema.db_signals()
        if c.casefold() not in dropped_phys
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

    node = resolve_node(
        chain.signals_schema.graph, col, allow_dunder=True, allow_subtree=False
    )
    col_type, db_col = node.typ, node.db_name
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

    out_elem_type: DataType = as_optional(elem_inner, keep_empty or elem_is_optional)
    elem_schema = SignalSchema({output_name: out_elem_type})
    _validate_unnest_element_schema(col, elem_type, elem_schema)

    _validate_unnest_name_conflicts(col, output_name, index, base_values, drop_source)

    output_specs = _build_unnest_output_specs(output_name, elem_schema)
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
            index_py_type: DataType = as_optional(int, True)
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
