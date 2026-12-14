import copy
import inspect
import math
import numbers
import operator
import secrets
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeVar,
    cast,
    get_args,
    get_origin,
)

from datachain.lib.data_model import unwrap_optional
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import DEFAULT_DELIMITER

if TYPE_CHECKING:
    from .datachain import DataChain

D = TypeVar("D", bound="DataChain")

_MAX_INT64 = (1 << 63) - 1
_SampleTarget = float | tuple[tuple[tuple[Any, ...], float], ...]

_STRATUM_SCALAR_TYPES: dict[type, tuple[type | tuple[type, ...], str]] = {
    bool: (bool, "a bool"),
    int: (numbers.Integral, "an int"),
    float: (numbers.Real, "numeric"),
    str: (str, "a str"),
    bytes: (bytes, "bytes"),
    datetime: (datetime, "a datetime"),
}


def _resolve_sample_cols(
    signals_schema: SignalSchema, arg: Any, param_name: str
) -> tuple[tuple[str, ...], list[tuple[str, tuple[str, ...]]]]:
    if arg is None:
        return (), []
    if isinstance(arg, (bytes, bytearray)) or not isinstance(arg, (str, Sequence)):
        raise TypeError(
            f"{param_name} must be a column name or sequence of column names, "
            f"got {type(arg).__name__}"
        )
    cols: list[Any] = [arg] if isinstance(arg, str) else list(arg)
    if not cols:
        raise ValueError(f"{param_name} cannot be empty")
    specs: list[tuple[str, tuple[str, ...]]] = []
    flat: list[str] = []
    for col in cols:
        if not isinstance(col, str):
            raise TypeError(
                f"{param_name} elements must be str, got {type(col).__name__}"
            )
        if not col.strip():
            raise ValueError(f"{param_name} elements cannot be empty")
        signals_schema.resolve(col)
        db_cols = tuple(cast("list[str]", signals_schema.db_signals(name=col)))
        if not db_cols:
            raise SignalResolvingError([col], "is not found")
        specs.append((col, db_cols))
        flat.extend(c for c in db_cols if c not in flat)
    return tuple(flat), specs


def _parse_nonneg_int(
    val: Any, *, err_msg: str, type_err: type[Exception], label: str
) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise type_err(err_msg)
    ival = operator.index(val)
    if ival < 0:
        raise ValueError(f"{label} must be >= 0, got {ival}")
    return min(ival, _MAX_INT64)


def _validate_sample_val(
    val: Any, is_frac: bool, *, label: str, type_err: type[Exception]
) -> int | float:
    if is_frac:
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            raise type_err(f"{label} must be a float in [0.0, 1.0], got {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
            raise ValueError(f"{label} must be in [0.0, 1.0], got {val!r}")
        return fval
    return _parse_nonneg_int(
        val,
        err_msg=f"{label} must be a non-negative int, got {val!r}",
        type_err=type_err,
        label=label,
    )


def _matches_literal_type(k_val: Any, allowed_type: type) -> bool:
    if allowed_type is bool:
        return type(k_val) is bool
    if allowed_type is int and isinstance(k_val, bool):
        return False
    return isinstance(k_val, allowed_type)


def _normalize_scalar_stratum_val(k_val: Any, col_name: str, inner: Any) -> Any:
    expected_types, desc = _STRATUM_SCALAR_TYPES[inner]
    is_bad_bool = inner in (int, float) and isinstance(k_val, bool)
    if is_bad_bool or not isinstance(k_val, expected_types):
        raise ValueError(
            f"Stratum key {k_val!r} for {inner.__name__} column "
            f"{col_name!r} must be {desc}"
        )
    if inner is int and isinstance(k_val, numbers.Integral):
        return operator.index(k_val)
    if inner is float and isinstance(k_val, numbers.Real):
        fval = float(k_val)
        if math.isnan(fval):
            raise ValueError(f"Stratum key for float column {col_name!r} cannot be NaN")
        return fval
    if (
        inner is datetime
        and isinstance(k_val, datetime)
        and type(k_val) is not datetime
    ):
        base = k_val.astimezone(UTC) if k_val.tzinfo is not None else k_val
        return datetime.combine(base.date(), base.timetz())
    return k_val


def _normalize_stratum_val(k_val: Any, col_name: str, inner: Any) -> Any:
    if k_val is None:
        return None
    if inner in _STRATUM_SCALAR_TYPES:
        return _normalize_scalar_stratum_val(k_val, col_name, inner)
    if get_origin(inner) is Literal:
        allowed_types = tuple({type(a) for a in get_args(inner)})
        if not any(_matches_literal_type(k_val, a_t) for a_t in allowed_types):
            raise ValueError(
                f"Stratum key {k_val!r} is incompatible with {inner!r} column "
                f"{col_name!r}"
            )
        if (
            not isinstance(k_val, bool)
            and isinstance(k_val, numbers.Real)
            and math.isnan(float(k_val))
        ):
            raise ValueError(f"Stratum key for {col_name!r} cannot be NaN")
        return (
            operator.index(k_val)
            if not isinstance(k_val, bool) and isinstance(k_val, numbers.Integral)
            else k_val
        )
    if inspect.isclass(inner) and issubclass(inner, Enum):
        if isinstance(k_val, inner):
            return k_val.value
        val_types = tuple({type(m.value) for m in inner})
        if not any(_matches_literal_type(k_val, vt) for vt in val_types):
            raise ValueError(
                f"Stratum key {k_val!r} for {inner.__name__} column {col_name!r} "
                "is invalid"
            )
        return (
            operator.index(k_val)
            if not isinstance(k_val, bool) and isinstance(k_val, numbers.Integral)
            else k_val
        )
    raise ValueError(
        f"Stratum column {col_name!r} of type {inner!r} is not supported "
        "with dict targets"
    )


def _parse_strata_dict(
    signals_schema: SignalSchema,
    mapping: dict[Any, Any],
    is_frac: bool,
    strata: Any,
    strata_db_cols: tuple[str, ...],
    strata_specs: list[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[tuple[Any, ...], float], ...]:
    if strata is None:
        raise ValueError(
            f"'strata' must be provided when '{'frac' if is_frac else 'n'}' is a dict"
        )
    if any(len(db) != 1 for _, db in strata_specs):
        raise ValueError(
            "Strata must resolve to a single scalar column when using dict values"
        )
    if len(strata_db_cols) != len(strata_specs):
        raise ValueError(
            "Duplicate columns in 'strata' are not allowed when using a dict"
        )

    arity = len(strata_specs)
    single_str_strata = isinstance(strata, str)
    col_info = [
        (col_name, unwrap_optional(signals_schema.get_column_type(db[0]))[0])
        for col_name, db in strata_specs
    ]
    val_kind = "Fraction" if is_frac else "Quota"
    items: list[tuple[tuple[Any, ...], float]] = []
    seen_keys: dict[tuple[Any, ...], Any] = {}
    for raw_key, val in mapping.items():
        if single_str_strata and isinstance(raw_key, tuple):
            raise ValueError(
                f"Dict key {raw_key!r} cannot be a tuple when strata is {strata!r}"
            )
        raw_tuple: tuple[Any, ...] = (
            raw_key if isinstance(raw_key, tuple) else (raw_key,)
        )
        if len(raw_tuple) != arity:
            raise ValueError(
                f"Dict key {raw_key!r} must be a tuple of length {arity} "
                "matching strata"
            )
        norm_key = tuple(
            _normalize_stratum_val(k_val, col_name, inner)
            for k_val, (col_name, inner) in zip(raw_tuple, col_info, strict=True)
        )
        dedup_key = tuple((0, None) if v is None else (1, type(v), v) for v in norm_key)
        if dedup_key in seen_keys:
            raise ValueError(
                f"Duplicate normalized stratum key {norm_key!r}: "
                f"{raw_key!r} conflicts with {seen_keys[dedup_key]!r}"
            )
        seen_keys[dedup_key] = raw_key
        parsed_val = float(
            _validate_sample_val(
                val,
                is_frac,
                label=f"{val_kind} value for stratum {raw_key!r}",
                type_err=ValueError,
            )
        )
        items.append((norm_key, parsed_val))
    return tuple(items)


def _parse_sample_args(
    signals_schema: SignalSchema,
    n: Any,
    frac: Any,
    by: Any,
    strata: Any,
    seed: Any,
    prob_col: Any,
) -> tuple[bool, _SampleTarget, int, tuple[str, ...], tuple[str, ...]]:
    if seed is None:
        effective_seed = secrets.randbits(63)
    else:
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
        effective_seed = operator.index(seed)
    if prob_col is not None:
        if not isinstance(prob_col, str):
            raise TypeError(
                f"prob_col must be a str or None, got {type(prob_col).__name__}"
            )
        if (
            not prob_col.strip()
            or "." in prob_col
            or DEFAULT_DELIMITER in prob_col
            or prob_col.startswith(("sys.", "sys__"))
        ):
            raise ValueError(f"Invalid prob_col: {prob_col!r}")
        if prob_col.casefold() == "sys":
            raise DataChainColumnError(
                prob_col,
                "prob_col 'sys' is reserved for system columns",
            )
        existing_cols = {name.casefold(): name for name in signals_schema.values}
        existing_db = {str(c).casefold(): str(c) for c in signals_schema.db_signals()}
        conflict = existing_cols.get(prob_col.casefold()) or existing_db.get(
            prob_col.casefold()
        )
        if conflict is not None:
            raise DataChainColumnError(
                prob_col,
                f"prob_col '{prob_col}' conflicts with existing column '{conflict}'",
            )

    by_db_cols, _ = _resolve_sample_cols(signals_schema, by, "by")
    strata_db_cols, strata_specs = _resolve_sample_cols(
        signals_schema, strata, "strata"
    )
    is_frac = frac is not None
    raw = frac if is_frac else n
    target: _SampleTarget = (
        _parse_strata_dict(
            signals_schema, raw, is_frac, strata, strata_db_cols, strata_specs
        )
        if isinstance(raw, dict)
        else _validate_sample_val(
            raw, is_frac, label="frac" if is_frac else "n", type_err=TypeError
        )
    )
    return is_frac, target, effective_seed, by_db_cols, strata_db_cols


def sample_chain(
    chain: D,
    n: int | dict[Any, int] | None = None,
    *,
    frac: float | dict[Any, float] | None = None,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    seed: int | None = None,
    prob_col: str | None = None,
) -> D:
    """Sample rows or groups from a chain randomly or deterministically.

    Args:
        chain: Source chain to sample from.
        n: Row or group quota, or per-stratum quota mapping.
        frac: Sampling probability, or per-stratum probability mapping.
        by: Column(s) defining groups sampled whole with a shared hash.
        strata: Column(s) defining strata.
        seed: Optional integer hash seed for deterministic sampling; ``None``
            draws a fresh random sample on each call.
        prob_col: Optional top-level output column for inclusion probability.

    Returns:
        A new chain with the sampling step applied.
    """
    if (n is None) == (frac is None):
        raise ValueError("Specify exactly one of 'n' or 'frac'.")
    if (
        n is not None
        and not isinstance(n, dict)
        and by is None
        and strata is None
        and seed is None
        and prob_col is None
    ):
        n_int = _parse_nonneg_int(
            n,
            err_msg=f"n must be an int or dict, got {type(n).__name__}",
            type_err=TypeError,
            label="n",
        )
        return chain._evolve(query=chain._query.sample(n_int))

    is_frac, target, effective_seed, by_db_cols, strata_db_cols = _parse_sample_args(
        chain.signals_schema, n, frac, by, strata, seed, prob_col
    )
    if prob_col is not None:
        new_schema = SignalSchema(chain.signals_schema.values | {prob_col: float})
        keep_db_cols: tuple[str, ...] | None = tuple(
            cast("list[str]", new_schema.db_signals())
        )
    else:
        new_schema = copy.deepcopy(chain.signals_schema)
        keep_db_cols = None

    return chain._evolve(
        query=chain._query.deterministic_sample(
            seed=effective_seed,
            is_frac=is_frac,
            target=target,
            by_cols=by_db_cols,
            strata_cols=strata_db_cols,
            prob_col=prob_col,
            keep_db_cols=keep_db_cols,
        ),
        signal_schema=new_schema,
    )
