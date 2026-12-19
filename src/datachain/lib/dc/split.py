import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import TYPE_CHECKING, Any, TypeVar, cast, overload

from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.utils import DataChainParamsError
from datachain.query.sample import _is_orderable_leaf
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.query.schema_sql import schema_columns

from .sample import _parse_seed, _resolve_sample_cols, _validate_output_col

if TYPE_CHECKING:
    from sqlalchemy import Column

    from .datachain import DataChain

D = TypeVar("D", bound="DataChain")


def _parse_weights(
    weights: Any,
) -> tuple[tuple[float, ...], tuple[str, ...] | None]:
    if isinstance(weights, Mapping):
        names_list: list[str] = []
        raw_weights: list[Any] = []
        for key, val in weights.items():
            if not isinstance(key, str):
                raise TypeError(f"Weight keys must be str, got {type(key).__name__}")
            names_list.append(key)
            raw_weights.append(val)
        names: tuple[str, ...] | None = tuple(names_list)
    elif isinstance(weights, (str, bytes, bytearray)) or not isinstance(
        weights, Iterable
    ):
        raise TypeError(
            f"weights must be a sequence or mapping of numbers, "
            f"got {type(weights).__name__}"
        )
    else:
        names = None
        raw_weights = list(weights)

    if len(raw_weights) < 2:
        raise ValueError("Weights should have at least two elements")

    floats: list[float] = []
    for w in raw_weights:
        if isinstance(w, bool) or not isinstance(w, (numbers.Real, Decimal)):
            raise TypeError(f"Weights must be real numbers, got {type(w).__name__}")
        fw = float(w)
        if not math.isfinite(fw):
            raise ValueError(f"Weights must be finite, got {w!r}")
        if fw < 0.0:
            raise ValueError("Weights should be non-negative")
        floats.append(fw)

    max_w = max(floats)
    if max_w <= 0.0:
        raise ValueError("Sum of weights must be positive")

    scaled = [w / max_w for w in floats]
    total = math.fsum(scaled)
    last_pos = max(i for i, w in enumerate(floats) if w > 0.0)
    cum: list[float] = []
    for i, w in enumerate(floats):
        if i >= last_pos:
            cum.append(1.0)
        elif w == 0.0:
            cum.append(cum[-1] if cum else 0.0)
        else:
            cum.append(min(math.fsum(scaled[: i + 1]) / total, 1.0))

    return tuple(cum), names


def _validate_orderable_cols(
    signals_schema: SignalSchema,
    specs: list[tuple[str, tuple[str, ...]]],
    param_name: str,
) -> None:
    for col_name, _ in specs:
        resolved = signals_schema.resolve(col_name)
        leaf_cols = cast("list[Column]", schema_columns(resolved))
        bad_leaves = [
            c.name.replace(DEFAULT_DELIMITER, ".")
            for c in leaf_cols
            if not _is_orderable_leaf(c)
        ]
        if bad_leaves:
            hint = (
                f" Select a scalar leaf column instead (e.g. '{col_name}.path')."
                if len(leaf_cols) > 1
                else ""
            )
            raise DataChainParamsError(
                f"{param_name} column '{col_name}' contains unsupported non-scalar "
                f"field(s): {', '.join(bad_leaves)}.{hint}"
            )


def _delta_by_cols(chain: "DataChain") -> tuple[str, ...]:
    flat: list[str] = []
    for on, result_on in chain._delta_key_specs():
        for keys in (result_on, on):
            try:
                db_cols, specs = _resolve_sample_cols(chain.signals_schema, keys, "by")
            except SignalResolvingError:
                continue
            _validate_orderable_cols(chain.signals_schema, specs, "by")
            flat.extend(c for c in db_cols if c not in flat)
            break
        else:
            raise DataChainParamsError(
                f"Cannot infer split key for delta dataset: delta key column(s) "
                f"{result_on!r} (source: {on!r}) were dropped or renamed. Retain "
                f"the delta key column(s), pass an explicit by=... column, or set "
                f"delta_unsafe=True on the delta source."
            )
    if not flat:
        raise DataChainParamsError(
            "Cannot infer split key for delta dataset. Retain the delta key "
            "column(s), pass an explicit by=... column, or set delta_unsafe=True "
            "on the delta source."
        )
    return tuple(flat)


@overload
def split_chain(
    chain: D,
    weights: Sequence[float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: None = None,
) -> list[D]: ...


@overload
def split_chain(
    chain: D,
    weights: Mapping[str, float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: None = None,
) -> dict[str, D]: ...


@overload
def split_chain(
    chain: D,
    weights: Sequence[float | Decimal] | Mapping[str, float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: str,
) -> D: ...


def split_chain(
    chain: D,
    weights: Sequence[float | Decimal] | Mapping[str, float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: str | None = None,
) -> list[D] | dict[str, D] | D:
    """Split a chain deterministically into disjoint subsets or label rows."""
    cum_weights, names = _parse_weights(weights)
    effective_seed = _parse_seed(seed)

    if exact is not None and not isinstance(exact, bool):
        raise TypeError(f"exact must be a bool or None, got {type(exact).__name__}")
    if exact is False and strata is not None:
        raise ValueError("exact=False is not supported with strata")
    effective_exact = (strata is not None) if exact is None else exact

    if split_col is not None:
        _validate_output_col(chain.signals_schema, split_col, "split_col")

    by_db_cols, by_specs = _resolve_sample_cols(chain.signals_schema, by, "by")
    _validate_orderable_cols(chain.signals_schema, by_specs, "by")
    strata_db_cols, strata_specs = _resolve_sample_cols(
        chain.signals_schema, strata, "strata"
    )
    _validate_orderable_cols(chain.signals_schema, strata_specs, "strata")

    if chain.delta and not chain.delta_unsafe:
        if effective_exact:
            raise NotImplementedError(
                "Cannot use train_test_split with delta datasets - may cause"
                " inconsistency. Set delta_unsafe=True on every participating"
                " delta source to allow this operation."
            )
        if by is None:
            by_db_cols = _delta_by_cols(chain)

    if split_col is not None:
        labels: tuple[int, ...] | tuple[str, ...] = (
            names if names is not None else tuple(range(len(cum_weights)))
        )
        col_type: type[str | int] = str if names is not None else int
        new_schema = SignalSchema(chain.signals_schema.values | {split_col: col_type})
        return chain._evolve(
            query=chain._query.split(
                seed=effective_seed,
                cum_weights=cum_weights,
                by_cols=by_db_cols,
                strata_cols=strata_db_cols,
                exact=effective_exact,
                split_col=split_col,
                labels=labels,
            ),
            signal_schema=new_schema,
        )

    splits = [
        chain._evolve(
            query=chain._query.split(
                seed=effective_seed,
                cum_weights=cum_weights,
                by_cols=by_db_cols,
                strata_cols=strata_db_cols,
                exact=effective_exact,
                split_index=idx,
            )
        )
        for idx in range(len(cum_weights))
    ]
    if names is not None:
        return dict(zip(names, splits, strict=True))
    return splits
