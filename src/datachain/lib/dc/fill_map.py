import inspect
import itertools
import math
from collections.abc import Callable, Mapping
from types import UnionType
from typing import TYPE_CHECKING, Any, TypeVar, Union, cast, get_args, get_origin

from sqlalchemy.sql.elements import BindParameter, ColumnElement, Over
from sqlalchemy.sql.visitors import iterate

from datachain.func.conditional import (
    _coalesce_literal,
    _is_missing_float,
    ifelse,
    isnone,
)
from datachain.func.func import Func
from datachain.lib.data_model import (
    is_mapping_annotation,
    is_sequence_annotation,
    unwrap_optional,
)
from datachain.lib.schema.graph import validate_signal_names
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.udf import (
    BindContext,
    BoundSpec,
    Mapper,
    UDFBase,
    _MultiSignalMapper,
)
from datachain.lib.udf_signature import UdfSignature, _resolve_annotation
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.query.schema import DEFAULT_DELIMITER, ColumnExpr

if TYPE_CHECKING:
    from .datachain import DataChain

T = TypeVar("T", bound="DataChain")

_FILLNA_ALLOWED: dict[type, tuple[type, ...]] = {
    bool: (bool,),
    int: (int,),
    float: (int, float),
    str: (str,),
}


def _is_collection_type(tp: Any) -> bool:
    return tp in (list, dict) or is_sequence_annotation(tp) or is_mapping_annotation(tp)


def _normalize_type(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin is None:
        return tp
    if origin in (Union, UnionType):
        arms = frozenset(_normalize_type(a) for a in get_args(tp))
        return (Union, arms) if len(arms) > 1 else next(iter(arms))
    return (origin, tuple(_normalize_type(a) for a in get_args(tp)))


def _fresh_mask_name(chain: "DataChain", reserved: set[str]) -> str:
    used = {
        s.lower()
        for s in (
            *chain.signals_schema.values,
            *chain.signals_schema.db_signals(),
            *reserved,
            *chain._setup,
        )
    }
    return next(
        n for i in itertools.count() if (n := f"_dc_fill_{i}").lower() not in used
    )


def _fn_return_annotation(fn: Any) -> Any:
    sig_target = fn.process if isinstance(fn, UDFBase) else fn
    return _resolve_annotation(
        inspect.signature(sig_target).return_annotation, sig_target
    )


def _validate_entries(signal_map: dict[str, Any]) -> None:
    for k, v in signal_map.items():
        if not (callable(v) or isinstance(v, (UDFBase, BoundSpec))):
            raise DataChainParamsError(
                f"fill_map() entry {k!r} is not callable. "
                "Named outputs must be functions, Mapper, or BoundSpec instances."
            )
        if isinstance(v, UDFBase) and (not isinstance(v, Mapper) or v.is_input_batched):
            raise DataChainParamsError(
                f"fill_map() entry {k!r} is a {type(v).__name__}; "
                "only Mapper subclasses (or plain callables / BoundSpec) "
                "are supported in fill_map() - use .gen() / .agg() for other UDF types"
            )
        if isinstance(v, BoundSpec) and v.output_count != 1:
            raise DataChainParamsError(
                f"fill_map() entry {k!r} produces {v.output_count} outputs; "
                "fill_map() only supports one output per entry. "
                "Use .map(..., output={...}) to name all columns"
            )
        if not isinstance(v, BoundSpec):
            sig_target = v.process if isinstance(v, UDFBase) else v
            anno = _resolve_annotation(
                inspect.signature(sig_target).return_annotation, sig_target
            )
            if anno is not inspect.Signature.empty and get_origin(anno) is tuple:
                raise DataChainParamsError(
                    f"fill_map() entry {k!r} returns a tuple of "
                    f"{len(get_args(anno))} values; fill_map() only supports "
                    "one output per entry"
                )


def _widened_base_schema(
    schema: SignalSchema, output: Mapping[str, Any]
) -> SignalSchema:
    return SignalSchema(
        {
            k: (
                out
                if (out := output.get(k)) is not None
                and unwrap_optional(out) == (v, True)
                else v
            )
            for k, v in schema.values.items()
        }
    )


def _fill_output_type(chain: "DataChain", name: str, anno: Any) -> Any:
    existing = chain.signals_schema.values
    if name not in existing:
        base = (
            anno
            if anno is not inspect.Signature.empty
            else UdfSignature.DEFAULT_RETURN_TYPE
        )
        base_inner, base_opt = unwrap_optional(base)
        if _is_collection_type(base_inner):
            return base_inner
        return base if base_opt else (base | None)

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
    if udf_opt and not existing_opt:
        if _is_collection_type(existing_inner):
            return existing_type
        return existing_type | None
    return existing_type


def _bind_context(
    settings: Any,
    target: Any,
    *,
    output_name: str | None = None,
    siblings: Mapping[str, Any] | None = None,
    shared: dict[str, Any] | None = None,
) -> BindContext:
    supported = inspect.signature(BindContext).parameters
    extra: dict[str, Any] = {
        k: v
        for k, v in (
            ("output_name", output_name),
            ("siblings", siblings),
            ("shared", shared),
        )
        if k in supported
    }
    return BindContext(settings=settings, target=target, **extra)


def _contains_window(node: Any) -> bool:
    if isinstance(node, Func):
        return (
            node.is_window
            or node.window is not None
            or any(
                _contains_window(child)
                for child in (*node.cols, *node.args, *node.kwargs.values())
            )
        )
    if isinstance(node, ColumnElement):
        return any(
            isinstance(el, Over)
            or (isinstance(el, BindParameter) and _contains_window(el.value))
            for el in iterate(node)
        )
    if isinstance(node, (tuple, list)):
        return any(_contains_window(item) for item in node)
    return False


def _is_companion_spec(
    name: str,
    spec: Any,
    bound_cols: list[str],
    all_targets: set[str],
) -> bool:
    if not isinstance(spec, BoundSpec):
        return False
    if getattr(spec, "consumes_usage", False):
        return True
    return (
        bool(bound_cols)
        and set(bound_cols).issubset(all_targets - {name})
        and not spec.input_columns()
    )


def _bind_signal_map(
    chain: "DataChain", signal_map: dict[str, Any]
) -> tuple[dict[str, Callable[..., Any] | UDFBase], dict[str, list[str]]]:
    is_multi = len(signal_map) > 1
    shared: dict[str, Any] | None = {} if is_multi else None
    siblings = signal_map if is_multi else None
    bound: dict[str, Callable[..., Any] | UDFBase] = {}
    bound_cols: dict[str, list[str]] = {}
    for k, v in signal_map.items():
        if isinstance(v, BoundSpec):
            ctx = _bind_context(
                chain._settings,
                Mapper,
                output_name=k if is_multi else None,
                siblings=siblings,
                shared=shared,
            )
            bound[k] = v.bind(ctx)
            bind_cols_fn = getattr(v, "bind_columns", None)
            bound_cols[k] = (
                bind_cols_fn(ctx) if callable(bind_cols_fn) else v.input_columns()
            )
        else:
            bound[k] = chain._bind_udf_settings(v, Mapper)
    return bound, bound_cols


def _infer_fill_mask(
    signal_map: dict[str, Any],
    bound_cols: dict[str, list[str]],
    existing: Mapping[str, Any],
) -> Func:
    all_targets = set(signal_map)
    companions = (
        {
            k
            for k, v in signal_map.items()
            if _is_companion_spec(k, v, bound_cols.get(k, []), all_targets)
        }
        if len(signal_map) > 1
        else set()
    )
    primary = [n for n in signal_map if n not in companions]
    primary_existing = [n for n in primary if n in existing]
    primary_new = [n for n in primary if n not in existing]
    if not primary_existing or primary_new:
        raise DataChainParamsError(
            "fill_map() without 'where' cannot mix existing and new signals; "
            "pass where=... or split into separate calls"
        )
    if len(primary_existing) > 1:
        raise DataChainParamsError(
            "fill_map() without 'where' only supports one existing signal at a "
            "time; chain .fill_map(a=...).fill_map(b=...) or pass where=..."
        )
    target = primary_existing[0]
    inner, is_opt = unwrap_optional(existing[target])
    if _is_collection_type(inner):
        raise DataChainParamsError(
            f"fill_map() without 'where' is not supported for collection column "
            f"{target!r}; pass where=..."
        )
    if not is_opt and inner is not float:
        raise DataChainParamsError(
            f"fill_map() without 'where' requires an optional (or float) column, "
            f"got {existing[target]} for {target!r}; pass where=..."
        )
    return _is_missing_float(target) if inner is float else isnone(target)


def fill_map_chain(
    chain: "T",
    /,
    *,
    where: ColumnExpr | Func | None = None,
    **signal_map: Any,
) -> "T":
    """Compute or backfill signals on `chain` in a single pass."""
    if not signal_map:
        raise DataChainParamsError("fill_map() requires at least one named signal")
    if where is not None and not isinstance(where, (ColumnExpr, Func)):
        raise DataChainParamsError("fill_map() 'where' must be a ColumnExpr or Func")
    if (
        where is not None
        and chain.delta
        and not chain.delta_unsafe
        and _contains_window(where)
    ):
        raise NotImplementedError(
            "Cannot use window expressions in fill_map(where=...) with delta"
            " datasets - may cause inconsistency. Set delta_unsafe=True on"
            " every participating delta source to allow this operation."
        )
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
    validate_signal_names(signal_map, allow_sys=False)
    chain._check_delta_key_mutation("fill_map()", dict.fromkeys(signal_map, None))
    _validate_entries(signal_map)

    existing = chain.signals_schema.values
    if where is None and not any(n in existing for n in signal_map):
        return chain._map(None, None, None, signal_map)

    bound, bound_cols = _bind_signal_map(chain, signal_map)
    mask_expr: Func = (
        _infer_fill_mask(signal_map, bound_cols, existing)
        if where is None
        else ifelse(where, True, False)
    )
    output_dict = {
        name: _fill_output_type(chain, name, _fn_return_annotation(fn))
        for name, fn in bound.items()
    }

    mask_col = _fresh_mask_name(chain, set(signal_map))
    masked = chain._mutate("fill_map()", **{mask_col: mask_expr})

    if len(bound) == 1:
        name, fn = next(iter(bound.items()))
        udf_obj = masked._udf_to_obj(
            Mapper,
            cast("Callable[..., Any] | Mapper", fn),
            params=bound_cols.get(name),
            output=output_dict,
            signal_map={},
        )
    else:
        multi = _MultiSignalMapper(
            bound, bound_columns=bound_cols, method_name="fill_map"
        )
        udf_obj = masked._udf_to_obj(
            Mapper,
            multi,
            params=multi.combined_params,
            output=output_dict,
            signal_map={},
        )

    base_schema = _widened_base_schema(chain.signals_schema, output_dict)
    return masked._add_udf(udf_obj, mask_col=mask_col, base_schema=base_schema)


def fillna_chain(chain: "T", value: Any = None, /, **col_defaults: Any) -> "T":
    """Replace missing values in scalar columns of `chain` with constant defaults."""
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
            if c != "sys"
            and (
                unwrap_optional(t) == (type(value), True)
                or (type(value) is float and unwrap_optional(t)[0] is float)
            )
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
        if is_opt or inner is float:
            mutations[col] = _coalesce_literal(col, coerced, inner)

    return chain._mutate("fillna()", **mutations) if mutations else chain
