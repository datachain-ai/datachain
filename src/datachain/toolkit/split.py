from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import overload

from datachain import DataChain
from datachain.lib.dc.split import split_chain


@overload
def train_test_split(
    dc: DataChain,
    weights: Sequence[float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: None = None,
) -> list[DataChain]: ...


@overload
def train_test_split(
    dc: DataChain,
    weights: Mapping[str, float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: None = None,
) -> dict[str, DataChain]: ...


@overload
def train_test_split(
    dc: DataChain,
    weights: Sequence[float | Decimal] | Mapping[str, float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: str,
) -> DataChain: ...


def train_test_split(
    dc: DataChain,
    weights: Sequence[float | Decimal] | Mapping[str, float | Decimal],
    seed: int | None = None,
    *,
    by: str | Sequence[str] | None = None,
    strata: str | Sequence[str] | None = None,
    exact: bool | None = None,
    split_col: str | None = None,
) -> list[DataChain] | dict[str, DataChain] | DataChain:
    """Split a DataChain into disjoint subsets or tag each row with a split label.

    Partitions rows (or whole groups when ``by`` is set) according to the relative
    ``weights``. Execution stays lazy and preserves Parquet/Lance column projection
    pushdown without eagerly calling ``persist()``.

    Args:
        dc: The DataChain instance to split.
        weights: A sequence of at least two non-negative weights (e.g. ``[0.7, 0.3]``
            or ``[2, 1, 1]``) or a mapping of split names to weights (e.g.
            ``{"train": 0.7, "val": 0.2, "test": 0.1}``). Weights are normalized
            internally and must sum to a positive value.
        seed: Optional integer seed for deterministic splitting. ``None`` draws one
            fresh random seed shared across all splits of this call.
        by: Optional column name or sequence of column names defining groups that
            must remain whole in a single split (prevents group leakage).
        strata: Optional column name or sequence of column names defining strata
            for stratified splitting. Implies ``exact=True``.
        exact: When ``False`` (default when ``strata`` is ``None``), uses an O(N)
            single-pass hash-bucket split. When ``True`` (default when ``strata``
            is set), uses deterministic ranking for exact split counts (with
            unbiased per-stratum systematic rounding when ``strata`` is set).
        split_col: Optional top-level output column name. When provided, returns a
            single DataChain with ``split_col`` appended (``int`` index for
            sequence ``weights``, ``str`` name for mapping ``weights``).

    Returns:
        `list[DataChain]` when `weights` is a sequence and `split_col` is
        `None`; `dict[str, DataChain]` when `weights` is a mapping and
        `split_col` is `None`; or a single `DataChain` with `split_col`
        added when `split_col` is provided.

    Examples:
        Train-test split:
        ```python
        import datachain as dc
        from datachain.toolkit import train_test_split

        chain = dc.read_storage("s3://bucket/dir/")
        train, test = train_test_split(chain, [0.7, 0.3], seed=42)
        ```

        Named, grouped, stratified split:
        ```python
        splits = train_test_split(
            chain,
            {"train": 0.7, "val": 0.15, "test": 0.15},
            seed=42,
            by="patient_id",
            strata="label",
        )
        splits["train"].save("dataset_train")
        ```

        Single-chain split label column:
        ```python
        labeled = train_test_split(
            chain,
            {"train": 0.8, "test": 0.2},
            seed=42,
            split_col="split",
        )
        ```
    """
    if split_col is not None:
        return split_chain(
            dc,
            weights,
            seed=seed,
            by=by,
            strata=strata,
            exact=exact,
            split_col=split_col,
        )
    if isinstance(weights, Mapping):
        return split_chain(
            dc,
            weights,
            seed=seed,
            by=by,
            strata=strata,
            exact=exact,
        )
    return split_chain(
        dc,
        weights,
        seed=seed,
        by=by,
        strata=strata,
        exact=exact,
    )
