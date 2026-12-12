from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from datachain.lib.data_model import (
    is_mapping_annotation,
    is_sequence_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import BoundSpec, Generator, UDFBase
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER

from .utils import OutputType, Sys

if TYPE_CHECKING:
    from .datachain import DataChain

ChainT = TypeVar("ChainT", bound="DataChain")


def _validate_flat_map_columns(
    existing_schema: SignalSchema, output_schema: SignalSchema, index: str | None
) -> None:
    def _root(name: str) -> str:
        return name.split(".", 1)[0].split(DEFAULT_DELIMITER, 1)[0]

    def _is_sys(name: str) -> bool:
        cf = name.casefold()
        return cf == "sys" or cf.startswith(("sys.", f"sys{DEFAULT_DELIMITER}"))

    existing_roots = {
        r.casefold(): r for r in ("sys", *(_root(k) for k in existing_schema.values))
    }
    existing_phys = {str(c).casefold(): str(c) for c in existing_schema.db_signals()}

    def _check_names(
        names: Sequence[str], existing: dict[str, str], *, by_root: bool = False
    ) -> set[str]:
        seen: dict[str, str] = {}
        for name in names:
            if not name.strip() or name != name.strip():
                raise DataChainColumnError(name, f"Invalid output column name '{name}'")
            if _is_sys(name):
                raise DataChainColumnError(
                    name,
                    f"Output column name '{name}' is reserved for system columns",
                )
            key = _root(name) if by_root else name
            cf = key.casefold()
            if cf in existing:
                raise DataChainColumnError(
                    name,
                    f"Output column '{name}' conflicts with existing column "
                    f"'{existing[cf]}'",
                )
            if cf in seen and (not by_root or seen[cf] != key):
                raise DataChainColumnError(
                    name, f"Output column '{name}' conflicts with '{seen[cf]}'"
                )
            seen[cf] = key
        return set(seen)

    new_roots = _check_names(list(output_schema.values), existing_roots, by_root=True)
    new_phys = _check_names([str(c) for c in output_schema.db_signals()], existing_phys)

    if index is None:
        return
    if isinstance(index, str) and _is_sys(index):
        raise DataChainColumnError(
            index, f"Index column name '{index}' is reserved for system columns"
        )
    if (
        not isinstance(index, str)
        or not index.strip()
        or index != index.strip()
        or "." in index
        or DEFAULT_DELIMITER in index
    ):
        raise DataChainParamsError(
            f"Invalid index column name for flat_map(): {index!r}"
        )
    idx_cf = index.casefold()
    if idx_cf in existing_roots or idx_cf in existing_phys:
        raise DataChainColumnError(index, f"Index column '{index}' already exists")
    if idx_cf in new_roots or idx_cf in new_phys:
        raise DataChainColumnError(
            index, f"Index column '{index}' conflicts with output column"
        )


def _promote_keep_empty_schema(
    output_schema: SignalSchema,
) -> tuple[SignalSchema, bool]:
    promoted: dict[str, Any] = {}
    promoted_models = False
    for k, v in output_schema.values.items():
        inner, _ = unwrap_optional(v)
        if (
            inner in (list, dict)
            or is_sequence_annotation(inner)
            or is_mapping_annotation(inner)
        ):
            promoted[k] = v
        else:
            promoted_type = SignalSchema._optionalize(v, True)
            if union_layout(v) is None and union_layout(promoted_type) is not None:
                promoted_models = True
            promoted[k] = promoted_type
    return SignalSchema(promoted), promoted_models


def apply_flat_map(
    chain: ChainT,
    func: Callable | Generator | BoundSpec | None = None,
    params: str | Sequence[str] | None = None,
    output: OutputType = None,
    *,
    keep_empty: bool = False,
    index: str | None = None,
    signal_map: dict[str, Any],
) -> ChainT:
    """Validate and attach a `FlatMapStep` to `chain`."""
    if not isinstance(keep_empty, bool):
        raise DataChainParamsError(
            f"flat_map() keep_empty must be a bool, got {type(keep_empty).__name__}"
        )
    chain._validate_signal_map_entries("flat_map", signal_map, allow_batch=False)
    if len(signal_map) > 1:
        keys = ", ".join(signal_map)
        raise DataChainParamsError(
            f"flat_map() does not support multiple generators in a single call "
            f"({keys}); chain .flat_map(...) calls instead, e.g. "
            ".flat_map(a=f1).flat_map(b=f2)"
        )
    if func is not None and signal_map:
        raise DataChainParamsError(
            "flat_map() can't combine 'func' with named signal kwargs"
        )
    for fn in (func, *signal_map.values()):
        if isinstance(fn, UDFBase) and not isinstance(fn, Generator):
            raise DataChainParamsError(
                f"flat_map() requires a Generator instance; got {type(fn).__name__}"
            )

    udf_obj = chain._udf_to_obj(Generator, func, params, output, signal_map)
    udf_obj.udf_kind = "flat_map"
    if keep_empty:
        udf_obj.output, udf_obj._reject_record_batch = _promote_keep_empty_schema(
            udf_obj.output
        )

    _validate_flat_map_columns(chain.signals_schema, udf_obj.output, index)
    if index is not None:
        chain._check_delta_key_mutation("flat_map()", {index: None})
    if keep_empty:
        chain._check_delta_key_mutation(
            "flat_map()", dict.fromkeys(udf_obj.output.values, None)
        )
    else:
        udf_obj.delta_key, udf_obj.delta_key_presence = chain._delta_key_columns(
            udf_obj.output, keep_parent=True
        )

    udf_adapter = udf_obj.to_udf_wrapper(
        chain._settings.batch_size,
        settings=chain._settings,
        flat_map=True,
        index_col=index,
        keep_empty=keep_empty,
    )
    extra = (
        SignalSchema({index: SignalSchema._optionalize(int, keep_empty)})
        if index is not None
        else SignalSchema({})
    )
    return chain._evolve(
        query=chain._query.flat_map(
            udf_adapter,
            input_schema=chain.signals_schema,
            **chain._settings.to_dict(),
        ),
        signal_schema=(
            SignalSchema({"sys": Sys}) | chain.signals_schema | udf_obj.output | extra
        ),
    )
