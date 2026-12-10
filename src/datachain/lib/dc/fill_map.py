import inspect
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, TypeVar, Union, get_args, get_origin

from datachain.func.conditional import _coalesce_literal, ifelse
from datachain.func.func import Func
from datachain.lib.data_model import unwrap_optional
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.udf import (
    BatchMapper,
    BoundSpec,
    Mapper,
    UDFBase,
    _FillMapper,
)
from datachain.lib.udf_signature import (
    UdfSignature,
    _param_column_types,
    _resolve_annotation,
)
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, Column, ColumnExpr

if TYPE_CHECKING:
    from .datachain import DataChain

T = TypeVar("T", bound="DataChain")

_FILLNA_ALLOWED: dict[type, tuple[type, ...]] = {
    bool: (bool,),
    int: (int,),
    float: (int, float),
    str: (str,),
}


def _normalize_type(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin is None:
        return tp
    if origin is Annotated:
        return _normalize_type(get_args(tp)[0])
    if origin in (Union, UnionType):
        arms = frozenset(_normalize_type(a) for a in get_args(tp))
        return (Union, arms) if len(arms) > 1 else next(iter(arms))
    return (origin, tuple(_normalize_type(a) for a in get_args(tp)))


def _fresh_names(
    chain: "DataChain", prefix: str, reserved: Iterable[str] = ()
) -> Iterator[str]:
    used = {
        s.lower()
        for s in (
            *chain.signals_schema.values,
            *chain.signals_schema.db_signals(),
            *reserved,
            *chain._setup,
        )
    }
    return (n for i in itertools.count() if (n := f"{prefix}_{i}").lower() not in used)


def _project(chain: "T", names: Sequence[str]) -> "T":
    vals: dict[str, Any] = {}
    if "sys" in chain.signals_schema.values:
        vals["sys"] = chain.signals_schema.values["sys"]
    for name in names:
        if name != "sys":
            vals[name] = chain.signals_schema.values[name]
    schema = SignalSchema(vals)
    return chain._evolve(
        query=chain._query.select(*schema.db_signals()),
        signal_schema=schema,
    )


def _fill_output_type(
    chain: "DataChain", name: str, anno: Any, *, has_where: bool
) -> Any:
    existing = chain.signals_schema.values
    if name not in existing:
        base = (
            anno
            if anno is not inspect.Signature.empty
            else UdfSignature.DEFAULT_RETURN_TYPE
        )
        return base | None if has_where and not unwrap_optional(base)[1] else base

    existing_type = existing[name]
    existing_inner, existing_opt = unwrap_optional(existing_type)
    if anno is inspect.Signature.empty or anno is Any:
        return existing_type
    udf_inner, udf_opt = unwrap_optional(anno)
    if _normalize_type(existing_inner) != _normalize_type(udf_inner):
        raise DataChainParamsError(
            f"fill_map() target {name!r} has type {existing_type}, "
            f"incompatible with callable return type {anno}"
        )
    return SignalSchema._optionalize(existing_inner, existing_opt or udf_opt)


def _validate_single_output_entries(
    method: str,
    signal_map: dict[str, Any],
    batch: int | None = None,
) -> None:
    target_class = BatchMapper if batch is not None else Mapper
    use_hint = (
        "Use .map(..., output={...}) to name all columns"
        if method == "fill_map"
        else f"Use a single .{method}(...) with output={{...}} to name all columns"
    )
    for k, v in signal_map.items():
        if not (callable(v) or isinstance(v, (UDFBase, BoundSpec))):
            raise DataChainParamsError(
                f"{method}() entry {k!r} is not callable. "
                "Named outputs must be functions, Mapper, or BoundSpec instances."
            )
        if isinstance(v, UDFBase) and (
            not isinstance(v, target_class)
            or (isinstance(v, Mapper) and v.is_input_batched != (batch is not None))
        ):
            raise DataChainParamsError(
                f"{method}() entry {k!r} is a {type(v).__name__}; "
                f"only {target_class.__name__} subclasses (or plain callables / "
                f"BoundSpec) are supported in {method}() - "
                "use .gen() / .agg() for other UDF types"
            )
        if isinstance(v, BoundSpec) and v.output_count != 1:
            raise DataChainParamsError(
                f"{method}() entry {k!r} produces {v.output_count} outputs; "
                f"{method}() only supports one output per entry. "
                f"{use_hint}"
            )
        if not isinstance(v, BoundSpec):
            sig_target = v.process if isinstance(v, UDFBase) else v
            anno = _resolve_annotation(
                inspect.signature(sig_target).return_annotation, sig_target
            )
            if anno is not inspect.Signature.empty and get_origin(anno) is tuple:
                raise DataChainParamsError(
                    f"{method}() entry {k!r} returns a tuple of "
                    f"{len(get_args(anno))} values; {method}() only supports "
                    "one output per entry"
                )


def _prepare_entries(
    chain: "DataChain",
    method: str,
    signal_map: dict[str, Any],
    batch: int | None = None,
) -> tuple[
    dict[str, Callable | UDFBase],
    dict[str, list[str]],
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    target_class = BatchMapper if batch is not None else Mapper
    _validate_single_output_entries(method, signal_map, batch=batch)

    bound_columns = {
        k: v.input_columns() for k, v in signal_map.items() if isinstance(v, BoundSpec)
    }
    bound_signal_map: dict[str, Callable | UDFBase] = {
        k: chain._bind_udf_settings(v, target_class) for k, v in signal_map.items()
    }
    annos: dict[str, Any] = {}
    entry_params: dict[str, dict[str, Any]] = {}
    for name, fn in bound_signal_map.items():
        sig_target = fn.process if isinstance(fn, UDFBase) else fn
        if batch is not None:
            input_types, types, _, annotated = UdfSignature._func_signature(
                chain.name or "", fn, is_batch_map=True
            )
            entry_params[name] = (
                _param_column_types(bound_columns[name], input_types, True)
                if name in bound_columns
                else input_types
            )
            if isinstance(types, tuple):
                raise DataChainParamsError(
                    f"{method}() entry {name!r} must produce one output per row"
                )
            annos[name] = types[0] if annotated else inspect.Signature.empty
        else:
            annos[name] = _resolve_annotation(
                inspect.signature(sig_target).return_annotation, sig_target
            )
            if name in bound_columns:
                entry_params[name] = dict.fromkeys(bound_columns[name], Any)
            else:
                entry_params[name] = {
                    p.name: (
                        Any
                        if p.annotation is inspect.Parameter.empty
                        else _resolve_annotation(p.annotation, sig_target)
                    )
                    for p in inspect.signature(sig_target).parameters.values()
                }
    return bound_signal_map, bound_columns, annos, entry_params


def _validate_entry_params(
    chain: "DataChain",
    output: dict[str, Any],
    params: dict[str, dict[str, Any]],
    *,
    is_batch: bool = False,
) -> None:
    sibling_new = {
        k: v for k, v in output.items() if k not in chain.signals_schema.values
    }
    input_schema = (
        chain.signals_schema | SignalSchema(sibling_new)
        if sibling_new
        else chain.signals_schema
    )
    for input_types in params.values():
        input_schema.slice(
            {
                param: Any if anno is inspect.Parameter.empty else anno
                for param, anno in input_types.items()
            },
            chain._setup,
            is_batch=is_batch,
        )


def fill_map_chain(
    chain: "T",
    /,
    *,
    where: ColumnExpr | Func | None = None,
    **signal_map: Any,
) -> "T":
    """Compute or backfill signals on ``chain`` in a single pass."""
    if not signal_map:
        raise DataChainParamsError("fill_map() requires at least one named signal")
    if where is not None and not isinstance(where, (ColumnExpr, Func)):
        raise DataChainParamsError("fill_map() 'where' must be a ColumnExpr or Func")
    for name in signal_map:
        if name == "sys" or name.startswith(("sys.", "sys__")):
            raise DataChainParamsError(
                f"fill_map() cannot overwrite system signal {name!r}"
            )
        if (
            not name.strip()
            or name != name.strip()
            or "." in name
            or DEFAULT_DELIMITER in name
        ):
            raise DataChainParamsError(
                f"Invalid target signal name for fill_map(): {name!r}"
            )
    chain._check_delta_key_mutation("fill_map()", dict.fromkeys(signal_map, None))

    existing = chain.signals_schema.values
    if where is None and all(name not in existing for name in signal_map):
        _validate_single_output_entries("fill_map", signal_map)
        return chain._map(None, None, None, signal_map)

    bound, bound_cols, annos, entry_params = _prepare_entries(
        chain, "fill_map", signal_map
    )
    output_dict = {
        name: _fill_output_type(chain, name, annos[name], has_where=where is not None)
        for name in signal_map
    }
    _validate_entry_params(chain, output_dict, entry_params)

    names = _fresh_names(chain, "_dc_fill", reserved=signal_map)
    prev = {name: next(names) for name in signal_map if name in existing}
    mask = next(names) if where is not None else None
    mutations: dict[str, Any] = {col: Column(name) for name, col in prev.items()}
    if mask is not None:
        assert where is not None
        mutations[mask] = ifelse(where, True, False)

    fill_mapper = _FillMapper(bound, prev=prev, mask=mask, bound_columns=bound_cols)
    updated = chain._mutate("fill_map()", **mutations) if mutations else chain
    udf_obj = updated._udf_to_obj(
        Mapper,
        fill_mapper,
        params=fill_mapper.combined_params,
        output=output_dict,
        signal_map={},
    )
    updated = updated._add_udf(udf_obj)
    final_order = [
        *(k for k in existing if k != "sys"),
        *(k for k in signal_map if k not in existing),
    ]
    return _project(updated, final_order)


def fillna_chain(chain: "T", value: Any = None, /, **col_defaults: Any) -> "T":
    """Replace ``None`` values in scalar columns of ``chain`` with constant defaults."""
    if value is None and not col_defaults:
        raise DataChainParamsError(
            "fillna() requires a default value or at least one column=default pair"
        )
    if value is not None:
        if not isinstance(value, tuple(_FILLNA_ALLOWED)):
            raise DataChainParamsError(
                "fillna() default value must be one of bool, int, float, str; "
                f"got {type(value).__name__}"
            )
        if isinstance(value, float) and math.isnan(value):
            raise ValueError("fillna() default value cannot be NaN")

    schema = chain.signals_schema.values
    targets = (
        {
            c: value
            for c, t in schema.items()
            if c != "sys" and unwrap_optional(t) == (type(value), True)
        }
        if value is not None
        else {}
    ) | col_defaults

    mutations: dict[str, Func] = {}
    for col, default in targets.items():
        if "." in col:
            root = col.split(".", 1)[0]
            raise DataChainColumnError(
                col,
                "fillna() does not support nested columns; "
                f"fill the parent signal with fill_map({root}=...) "
                "or use mutate() for an existing nested field",
            )
        if col not in schema:
            raise SignalResolvingError([col], "is not found")
        inner, is_opt = unwrap_optional(schema[col])
        allowed = _FILLNA_ALLOWED.get(inner)
        if allowed is None:
            raise DataChainColumnError(
                col,
                "fillna() only supports scalar columns (bool, int, float, str), "
                f"got {schema[col]}; use fill_map() for complex columns",
            )
        if (
            default is None
            or (isinstance(default, bool) and inner is not bool)
            or not isinstance(default, allowed)
        ):
            expected = " or ".join(t.__name__ for t in reversed(allowed))
            raise DataChainParamsError(
                f"fillna() default for {inner.__name__} column {col!r} "
                f"must be {expected}, got {type(default).__name__}"
            )
        coerced = inner(default)
        if isinstance(coerced, float) and math.isnan(coerced):
            raise ValueError(f"fillna() default for column {col!r} cannot be NaN")
        if is_opt:
            mutations[col] = _coalesce_literal(col, coerced, inner)

    return chain._mutate("fillna()", **mutations) if mutations else chain
