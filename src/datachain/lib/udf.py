import hashlib
import inspect
import json
import logging
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from datetime import time as dt_time
from enum import Enum
from functools import partial
from graphlib import CycleError, TopologicalSorter
from itertools import islice
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, get_origin
from uuid import UUID

import attrs
from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from pydantic import BaseModel

from datachain.asyn import AsyncMapper
from datachain.cache import temporary_cache
from datachain.error import RowEncodeError
from datachain.hash_utils import hash_callable
from datachain.lib.convert.flatten import iter_field_columns
from datachain.lib.data_model import arm_selector, union_arms, union_layout
from datachain.lib.file import File, FileError
from datachain.lib.settings import AUTO_PREFETCH, AUTO_PREFETCH_BYTES, DEFAULT_PREFETCH
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import AbstractUDF, DataChainParamsError, type_to_str
from datachain.query.batch import (
    Batch,
    BatchingStrategy,
    NoBatching,
    Partition,
    RowsOutputBatch,
)
from datachain.query.schema import DEFAULT_DELIMITER
from datachain.sql.types import Int64, SQLType, UInt64
from datachain.utils import TIME_ZERO, internal, safe_closing

logger = logging.getLogger("datachain")

if TYPE_CHECKING:
    from collections import abc
    from contextlib import AbstractContextManager
    from typing import Self

    import pyarrow as pa

    from datachain.cache import Cache
    from datachain.catalog import Catalog
    from datachain.data_storage import AbstractWarehouse
    from datachain.data_storage.codec import RowCodec
    from datachain.lib.settings import Settings
    from datachain.lib.signal_schema import KeyPresence
    from datachain.lib.udf_signature import UdfSignature
    from datachain.query.batch import RowsOutput

T = TypeVar("T", bound=Sequence[Any])


@dataclass
class BindContext:
    """Context handed to a ``BoundSpec`` when it is attached to a verb. Carries the
    chain settings, target UDF class, and optional schema; new fields (catalog,
    session, ...) can be added here without changing the ``bind`` signature."""

    settings: "Settings"
    target: Any = None  # the verb's UDF class (Mapper/Generator/Aggregator)
    schema: SignalSchema | None = None


class BoundSpec(ABC):
    """A UDF spec that resolves itself against the chain when attached to a verb.
    ``DataChain._udf_to_obj`` calls ``bind`` with a ``BindContext`` to get the
    concrete per-row callable, so a spec can read ``.settings(...)`` and choose its
    shape from the target verb at build time."""

    @abstractmethod
    def bind(self, ctx: BindContext) -> Callable: ...

    @abstractmethod
    def input_columns(self) -> list[str]:
        """Return the chain columns this spec reads, in the order the bound
        callable expects them. Must be stable across ``bind()``."""

    def resolve_input_columns(self, ctx: BindContext) -> list[str]:
        """Return the chain columns this spec reads for ``ctx``. Defaults to
        ``self.input_columns()``; specs whose inputs depend on ``ctx.schema``
        may override this."""
        return self.input_columns()

    def _wrap_bound(
        self,
        fn: Callable,
        cache_id: Any,
        spec_name: str,
        return_type: Any = inspect.Signature.empty,
        ctx: BindContext | None = None,
        input_columns: Sequence[str] | None = None,
    ) -> Callable:
        cols = list(
            input_columns
            if input_columns is not None
            else self.resolve_input_columns(ctx)
            if ctx is not None
            else self.input_columns()
        )

        def run(*vals, _id=cache_id):
            return fn(*vals)

        if return_type is not inspect.Signature.empty:
            run.__annotations__["return"] = return_type
        run.__name__ = run.__qualname__ = spec_name.replace(".", "_")
        run._dc_wrapped_fn = fn  # type: ignore[attr-defined]
        run._dc_input_columns = cols  # type: ignore[attr-defined]
        return run

    @property
    @abstractmethod
    def output_count(self) -> int:
        """How many chain columns the bound callable produces per row."""


class _UnhashableError(Exception):
    pass


def _canonical_container(
    val: Any,
    include_body: bool,
    seen: set[int],
    *,
    allow_unhashable: bool,
) -> Any:
    cls = type(val)
    tag = f"{cls.__module__}.{cls.__qualname__}"
    if isinstance(val, (list, tuple, set, frozenset)):
        items = [
            _canonical_arg(v, include_body, seen, allow_unhashable=allow_unhashable)
            for v in val
        ]
        if isinstance(val, (set, frozenset)):
            items.sort(key=json.dumps)
        return [cls.__name__, items]
    if isinstance(val, dict):
        pairs = [
            (
                _canonical_arg(
                    k, include_body, seen, allow_unhashable=allow_unhashable
                ),
                _canonical_arg(
                    v, include_body, seen, allow_unhashable=allow_unhashable
                ),
            )
            for k, v in val.items()
        ]
        return ["dict", sorted(pairs, key=lambda kv: json.dumps(kv[0]))]
    if isinstance(val, BaseModel) or (is_dataclass(val) and not isinstance(val, type)):
        names = (
            cls.model_fields
            if isinstance(val, BaseModel)
            else (f.name for f in fields(val))
        )
        return [
            tag,
            _canonical_arg(
                {k: getattr(val, k) for k in names},
                include_body,
                seen,
                allow_unhashable=allow_unhashable,
            ),
        ]
    if allow_unhashable:
        # Avoid object repr()/str() which may embed 0x... memory addresses.
        return ["unhashable", tag]
    raise _UnhashableError


def _canonical_callable(
    val: Any, include_body: bool, seen: set[int], *, allow_unhashable: bool
) -> Any:
    if (hashed := _hash_callable_chain(val, include_body)) is not None:
        return ["callable", hashed]
    if not allow_unhashable:
        raise _UnhashableError
    return ["callable", _fallback_callable_repr(val, include_body, seen)]


def _canonical_arg(
    val: Any,
    include_body: bool,
    seen: set[int],
    *,
    allow_unhashable: bool = False,
) -> Any:
    cls = type(val)
    tag = f"{cls.__module__}.{cls.__qualname__}"
    if val is None or isinstance(val, (bool, int, str)):
        return [cls.__name__, val]
    if isinstance(val, (float, bytes, bytearray, Path, UUID, date, dt_time)):
        raw = (
            bytes(val).hex()
            if isinstance(val, (bytes, bytearray))
            else val.isoformat()
            if isinstance(val, (date, dt_time))
            else repr(val)
            if isinstance(val, float)
            else str(val)
        )
        return [tag, raw]
    if isinstance(val, Enum):
        return [
            tag,
            _canonical_arg(
                val.value, include_body, seen, allow_unhashable=allow_unhashable
            ),
        ]
    if callable(val):
        return _canonical_callable(
            val, include_body, seen, allow_unhashable=allow_unhashable
        )
    if (obj_id := id(val)) in seen:
        if not allow_unhashable:
            raise _UnhashableError
        return ["cycle", tag]
    seen.add(obj_id)
    try:
        return _canonical_container(
            val, include_body, seen, allow_unhashable=allow_unhashable
        )
    finally:
        seen.remove(obj_id)


def _fallback_callable_repr(
    val: Any, include_body: bool, seen: set[int] | None = None
) -> Any:
    """Deterministic representation for unhashable callables inside wrappers."""
    seen = set() if seen is None else seen
    if isinstance(val, partial):
        func_hash = _hash_callable_chain(val.func, include_body, _wrapped=True)
        func_repr = (
            ["hash", func_hash]
            if func_hash is not None
            else _fallback_callable_repr(val.func, include_body, seen)
        )
        return [
            "partial",
            func_repr,
            _canonical_arg(val.args, include_body, seen, allow_unhashable=True),
            _canonical_arg(val.keywords, include_body, seen, allow_unhashable=True),
        ]
    mod = getattr(val, "__module__", "") or ""
    qual = getattr(val, "__qualname__", getattr(val, "__name__", "")) or ""
    if mod or qual:
        return ["builtin", mod, qual]
    cls = type(val)
    return ["callable_obj", f"{cls.__module__}.{cls.__qualname__}"]


def _hash_callable_chain(
    fn: Any,
    include_body: bool,
    seen: set[int] | None = None,
    *,
    _wrapped: bool = False,
) -> str | None:
    seen = set() if seen is None else seen
    if id(fn) in seen:
        return None
    seen.add(id(fn))
    if isinstance(fn, partial):
        if (
            target_hash := _hash_callable_chain(
                fn.func, include_body, seen, _wrapped=_wrapped
            )
        ) is None:
            return None
        try:
            payload = json.dumps(
                [
                    target_hash,
                    _canonical_arg(fn.args, include_body, set()),
                    _canonical_arg(fn.keywords, include_body, set()),
                ],
                separators=(",", ":"),
            )
        except _UnhashableError:
            return None
        return hashlib.sha256(payload.encode()).hexdigest()

    target = fn if inspect.isfunction(fn) or inspect.ismethod(fn) else fn.__call__
    if not hasattr(target, "__code__"):
        try:
            inspect.getsourcelines(target)
        except (OSError, TypeError):
            return None

    parts = [hash_callable(fn, include_body=include_body)]
    inner = getattr(fn, "_dc_wrapped_fn", None)
    if (inner is not None or _wrapped) and (
        kwdefaults := getattr(target, "__kwdefaults__", None)
    ):
        # Plain user functions never included __kwdefaults__ in hash_callable();
        # hash kwonly defaults only on BoundSpec wrappers (_id=cache_id) and
        # callables wrapped inside them, with deterministic unhashable fallback.
        kw_raw = json.dumps(
            _canonical_arg(kwdefaults, include_body, set(), allow_unhashable=True),
            separators=(",", ":"),
        )
        parts.append(hashlib.sha256(kw_raw.encode()).hexdigest())
    if inner is not None:
        inner_hash = _hash_callable_chain(inner, include_body, seen, _wrapped=True)
        if inner_hash is None:
            inner_raw = json.dumps(
                _fallback_callable_repr(inner, include_body), separators=(",", ":")
            )
            inner_hash = hashlib.sha256(inner_raw.encode()).hexdigest()
        parts.append(inner_hash)
    return (
        parts[0]
        if len(parts) == 1
        else hashlib.sha256(b"".join(bytes.fromhex(p) for p in parts)).hexdigest()
    )


def _hash_udf_callable(func: Callable, include_body: bool = True) -> str:
    """Hash ``func`` and any wrapped callable captured by ``BoundSpec._wrap_bound``."""
    return _hash_callable_chain(func, include_body) or hash_callable(
        func, include_body=include_body
    )


class GeneratorSpec(BoundSpec):
    """Base for 1:N per-row specs usable in ``.flat_map()`` / ``.gen()``.

    ``return_type`` specifies the per-emitted-item type (or an explicit
    ``Iterator[T]`` annotation) and is attached as the generator return type
    annotation when binding.
    """

    spec_name: str = "spec"
    return_type: Any = Any

    def _validate_target(self, target: Any) -> None:
        if target is not None and (
            not getattr(target, "is_output_batched", False)
            or getattr(target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                f"{self.spec_name}() yields multiple rows per input; "
                "use .flat_map() or .gen()"
            )

    def _bind_generator(
        self,
        fn: Callable,
        cache_id: Any,
        ctx: BindContext | None = None,
        *,
        input_columns: Sequence[str] | None = None,
    ) -> Callable:
        ret = self.return_type
        if ret is Any:
            ret = inspect.Signature.empty
        elif ret is not inspect.Signature.empty:
            iter_cls = get_origin(ret) or ret
            if not (inspect.isclass(iter_cls) and issubclass(iter_cls, Iterator)):
                ret = Iterator[ret]  # type: ignore[valid-type]
        return self._wrap_bound(fn, cache_id, self.spec_name, ret, ctx, input_columns)

    @property
    def output_count(self) -> int:
        return 1


def reject_var_params(
    udf_func: "Callable | UDFBase", label: str, *, columns_explicit: bool = False
) -> None:
    """Reject user callables the single-signal ``.map()`` call site can't invoke.

    Values are passed positionally, so a signature that can't accept positional
    args (only ``**kwargs``, or only keyword-only params) is rejected in both
    modes. Without ``columns_explicit`` (no ``params=``), ``*args`` / ``**kwargs``
    are also rejected because we can't infer column routing from them.
    For UDFBase subclasses, the check runs against ``.process``."""
    target = udf_func.process if isinstance(udf_func, AbstractUDF) else udf_func
    params = list(inspect.signature(target).parameters.values())
    if not columns_explicit:
        var_params = [
            f"*{p.name}"
            if p.kind is inspect.Parameter.VAR_POSITIONAL
            else f"**{p.name}"
            for p in params
            if p.kind
            in {inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL}
        ]
        if var_params:
            raise DataChainParamsError(
                f"{label} uses {var_params}; list the input column names "
                "as regular params"
            )
    positional_kinds = {
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.VAR_POSITIONAL,
    }
    if params and not any(p.kind in positional_kinds for p in params):
        raise DataChainParamsError(
            f"{label} has no positional parameters; list the input column "
            "names as regular params"
        )


class UdfError(DataChainParamsError):
    """Exception raised for UDF-related errors."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)

    def __str__(self) -> str:
        return f"{self.__class__.__name__!s}: {self.message!s}"

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self.message,)


class JsonSerializationError(UdfError):
    def __init__(self, message: str, column_name: str, value_repr: str) -> None:
        self.column_name = column_name
        self.value_repr = value_repr
        super().__init__(message)

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self.message, self.column_name, self.value_repr)


class UdfRunError(Exception):
    """Exception raised when UDF execution fails."""

    def __init__(
        self,
        error: Exception | str,
        stacktrace: str | None = None,
        udf_name: str | None = None,
    ) -> None:
        self.error = error
        self.stacktrace = stacktrace
        self.udf_name = udf_name
        super().__init__(str(error))

    def __str__(self) -> str:
        if isinstance(self.error, UdfRunError):
            return str(self.error)
        if isinstance(self.error, Exception):
            return f"{self.error.__class__.__name__!s}: {self.error!s}"
        return f"{self.__class__.__name__!s}: {self.error!s}"

    def __reduce__(self) -> tuple[type, tuple]:
        """Custom reduce method for pickling."""
        return self.__class__, (self.error, self.stacktrace, self.udf_name)


ColumnType = Any

# Specification for the output of a UDF
UDFOutputSpec = Mapping[str, ColumnType]

# Result type when calling the UDF wrapper around the actual Python function / class
# implementing it: the output values in their stored form, then the sys values.
UDFResult = tuple[Any, ...]
# A gen or agg result: the rows of one part (an input row, a partition) and its key
UDFPart = tuple[Any, "Iterable[UDFResult | pa.RecordBatch]"]

PROGRESS_INTERVAL = 0.1  # seconds


class _Progress:
    """Adds counts to a callback every ``PROGRESS_INTERVAL`` rather than per row:
    a callback call costs about as much as a plain row's own work."""

    __slots__ = ("callback", "pending", "report_at")

    def __init__(self, callback: Callback) -> None:
        self.callback = callback
        self.pending = 0
        self.report_at = 0.0

    def add(self, count: int) -> None:
        self.pending += count
        if (now := time.monotonic()) >= self.report_at:
            self.callback.relative_update(self.pending)
            self.pending, self.report_at = 0, now + PROGRESS_INTERVAL

    def __enter__(self) -> "Self":
        return self

    def __exit__(self, *exc) -> None:
        if self.pending:
            self.callback.relative_update(self.pending)


def output_value_error(
    error: RowEncodeError,
    names: Sequence[str],
    schema: SignalSchema,
    udf_kind: str | None = None,
    num_values: int | None = None,
) -> UdfError:
    """The error for a value an output column cannot take."""
    name = names[error.column]
    expected = type_to_str(schema.get_column_type(name))
    cause = error.__cause__
    if isinstance(cause, JsonSerializationError):
        msg = (
            f"UDF returned an invalid value for output column {name!r}. "
            f"Expected JSON-serializable {expected}. {cause.message}"
        )
    else:
        msg = (
            f"UDF returned an invalid value for output column {name!r}. "
            f"Expected {expected}, got {error.value!r} "
            f"(type: {type(error.value).__name__})."
        )
    width = len(names)
    if udf_kind is not None and num_values is not None and num_values != width:
        value_word = "value" if num_values == 1 else "values"
        are_word = "is" if width == 1 else "are"
        msg += (
            f" Note: UDF call returned {num_values} {value_word} "
            f"while {width} {are_word} expected per output definition"
        )
        if udf_kind in ("agg", "gen"):
            msg += (
                f", {udf_kind}() UDFs usually use yield and have return type Iterator."
            )
        else:
            msg += "."
    return UdfError(msg)


class OutputRows:
    """A UDF's results as stored rows, compiled once per run: a result is
    flattened into leaf values by the output schema, then encoded by the
    warehouse's row codec. This is the only place UDF output values convert."""

    def __init__(self, udf: "UDFBase", warehouse: "AbstractWarehouse") -> None:
        spec = udf.output.to_udf_spec()
        self.names = list(spec)
        self.width = len(self.names)
        self.schema = udf.output
        self.udf_kind = udf.udf_kind
        self.flatten = udf.output.row_flattener()
        self.codec: RowCodec = warehouse.row_codec(spec.values())
        self._batch_plan = self._build_batch_plan(
            getattr(udf, "declared_output", None), udf.output
        )

    @staticmethod
    def _build_batch_plan(
        declared: SignalSchema | None, storage: SignalSchema
    ) -> list[tuple[str | None, int]] | None:
        """Per-signal ``(promoted_tag, n_declared_cols)`` when ``keep_empty``
        promoted one or more ``DataModel`` signals to ``Optional``."""
        if declared is None:
            return None
        plan: list[tuple[str | None, int]] = []
        for name, storage_type in storage.values.items():
            if (declared_type := declared.values.get(name)) is None:
                return None
            n_fields = sum(
                1 for _ in iter_field_columns(declared_type, tuple(name.split(".")))
            )
            tag = (
                arm_selector(layout.arms[0])
                if union_layout(declared_type) is None
                and (layout := union_layout(storage_type)) is not None
                else None
            )
            plan.append((tag, n_fields))
        return plan if any(tag is not None for tag, _ in plan) else None

    def promote_batch(self, batch: "pa.RecordBatch") -> "pa.RecordBatch":
        """Insert ``_type_tag`` columns for ``keep_empty``-promoted models without
        shifting existing Arrow fields positionally."""
        if self._batch_plan is None:
            return batch
        pa = sys.modules["pyarrow"]
        n, num_cols = batch.num_rows, batch.num_columns
        cols: list[Any] = []
        idx = 0
        for tag, n_fields in self._batch_plan:
            if tag is not None:
                present = idx < num_cols if n_fields > 0 else idx <= num_cols
                cols.append(
                    pa.repeat(pa.scalar(tag, type=pa.string()), n)
                    if present
                    else pa.nulls(n, type=pa.string())
                )
            cols.extend(
                batch.column(i) if i < num_cols else pa.nulls(n)
                for i in range(idx, idx + n_fields)
            )
            idx += n_fields
        return pa.RecordBatch.from_arrays(
            cols, names=[str(i) for i in range(len(cols))]
        )

    def __call__(self, result: Any) -> tuple:
        """One UDF result as a stored row."""
        return self.encode(self.flatten(result))

    def encode(self, values: Sequence[Any]) -> tuple:
        """Leaf values as a stored row: missing trailing values are filled in,
        extra ones dropped."""
        num_values = len(values)
        if num_values != self.width:
            values = (*values[: self.width], *(None,) * (self.width - num_values))
        try:
            return self.codec.encode(values)
        except RowEncodeError as e:
            raise output_value_error(
                e, self.names, self.schema, self.udf_kind, num_values
            ) from e.__cause__

    def encode_batch(self, batch: "pa.RecordBatch") -> "pa.RecordBatch | list[tuple]":
        """An Arrow batch of leaf columns as stored columns or tuples."""
        try:
            return self.codec.encode_arrow(batch)
        except RowEncodeError as e:
            raise output_value_error(e, self.names, self.schema) from e.__cause__


@attrs.define(slots=False)
class UDFAdapter:
    inner: "UDFBase"
    output: UDFOutputSpec
    batch_size: int | None = None
    batch: int | None = None
    parent_id_col: str | None = None
    index_col: str | None = None
    keep_empty: bool = False

    def hash(self, include_body: bool = True) -> str:
        inner_hash = self.inner.hash(include_body=include_body)
        parts = [inner_hash]
        if self.batch is not None:
            parts.append("batched")
        if self.parent_id_col is not None:
            parts.append(
                f"flat_map:{self.parent_id_col}:{self.keep_empty}:{self.index_col!r}"
            )
        if len(parts) == 1:
            return inner_hash
        return hashlib.sha256(":".join(parts).encode()).hexdigest()

    def get_batching(self, use_partitioning: bool = False) -> BatchingStrategy:
        if use_partitioning:
            return Partition()

        if self.batch is None:
            return NoBatching()
        if self.batch >= 1:
            return Batch(self.batch)
        raise ValueError(f"invalid batch size {self.batch}")

    def _flat_map_rows(
        self,
        row_id: Any,
        part_rows: "Iterable[UDFResult | pa.RecordBatch]",
        empty_row: tuple | None,
    ) -> "Iterator[UDFResult | pa.RecordBatch]":
        idx = 0
        has_index = self.index_col is not None
        with safe_closing(part_rows):
            for item in part_rows:
                if isinstance(item, tuple):
                    yield (*item, row_id, idx) if has_index else (*item, row_id)
                    idx += 1
                elif n := item.num_rows:
                    pa = sys.modules["pyarrow"]
                    cols = [
                        *item.columns,
                        pa.repeat(pa.scalar(row_id, type=pa.int64()), n),
                    ]
                    if has_index:
                        cols.append(pa.array(range(idx, idx + n), type=pa.int64()))
                    idx += n
                    yield pa.RecordBatch.from_arrays(
                        cols, names=[str(i) for i in range(len(cols))]
                    )
        if idx == 0 and empty_row is not None:
            yield (*empty_row, row_id, None) if has_index else (*empty_row, row_id)

    def run(
        self,
        udf_fields: "Sequence[str]",
        udf_inputs: "Iterable[RowsOutput]",
        catalog: "Catalog",
        cache: bool,
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
    ) -> Iterator[Iterable[UDFResult] | UDFPart]:
        inner_results = self.inner.run(
            udf_fields,
            udf_inputs,
            catalog,
            cache,
            download_cb,
            processed_cb,
        )
        if self.parent_id_col is None:
            yield from inner_results
            return

        empty_row = (
            OutputRows(self.inner, catalog.warehouse).encode(())
            if self.keep_empty
            else None
        )

        with safe_closing(inner_results):
            for part_key, part_rows in inner_results:  # type: ignore[misc]
                yield part_key, self._flat_map_rows(part_key, part_rows, empty_row)

    @property
    def prefetch(self) -> int:
        return self.inner._prefetch


class UDFBase(AbstractUDF):
    """Base class for stateful user-defined functions.

    Any class that inherits from it must have a `process()` method that takes input
    params from one or more rows in the chain and produces the expected output.

    Optionally, the class may include these methods:
    - `setup()` to run code on each  worker before `process()` is called.
    - `teardown()` to run code on each  worker after `process()` completes.

    Example:
        ```py
        import datachain as dc
        import open_clip

        class ImageEncoder(dc.Mapper):
            def __init__(self, model_name: str, pretrained: str):
                self.model_name = model_name
                self.pretrained = pretrained

            def setup(self):
                self.model, _, self.preprocess = (
                    open_clip.create_model_and_transforms(
                        self.model_name, self.pretrained
                    )
                )

            def process(self, file) -> list[float]:
                img = file.get_value()
                img = self.preprocess(img).unsqueeze(0)
                emb = self.model.encode_image(img)
                return emb[0].tolist()

        (
            dc.read_storage(
                "gs://datachain-demo/fashion-product-images/images", type="image"
            )
            .limit(5)
            .map(
                ImageEncoder("ViT-B-32", "laion2b_s34b_b79k"),
                params=["file"],
                output={"emb": list[float]},
            )
            .show()
        )
        ```
    """

    is_input_batched = False
    is_output_batched = False
    udf_kind = "map"  # named in output errors: map, gen or agg
    _prefetch: int = 0
    _prefetch_bytes: int | None = None
    _prefetch_min_rows: int = 1
    projectable = False  # whether the planner may narrow it with project()
    # Class-level default so subclasses that skip super().__init__() still
    # have this attribute; _MultiSignalMapper sets params/output per entry
    # but doesn't call _init(), so _func would otherwise be missing.
    _func: Callable | None = None
    declared_output: SignalSchema | None = None

    def __init__(self):
        self.params: SignalSchema | None = None
        self.output = None
        self._func = None

    def project(
        self, names: set[str] | None, filters: Sequence[Any] = ()
    ) -> "Self | None":
        """Return a copy reading only the top-level signals used by ``names`` (all
        if None) and the rows ``filters`` may keep, or None if it reads the same."""
        return None

    def hash(self, include_body: bool = True) -> str:
        """The hash that checkpoints compare to reuse an earlier result: of the
        function (or the `process` method), its parameters and its output.

        Attributes set in `__init__` aren't part of it, so a class whose
        constructor options change the output should add them, as a hex digest:

        ```py
        import hashlib

        import datachain as dc

        class Scale(dc.Mapper):
            def __init__(self, factor: int):
                super().__init__()
                self.factor = factor

            def process(self, x: int) -> int:
                return x * self.factor

            def hash(self, include_body: bool = True) -> str:
                key = f"{super().hash(include_body)}:{self.factor}"
                return hashlib.sha256(key.encode()).hexdigest()
        ```

        With `include_body=False`, the function body is left out: only its
        module, name and defaults count. Lambdas always include their bytecode,
        since they all share the name `<lambda>`.
        """
        # Hash user code: either _func (function-based) or process method (class-based)
        func_to_hash = self._func or self.process

        parts = [
            _hash_udf_callable(func_to_hash, include_body=include_body),
            self.params.hash() if self.params else "",
            self.output.hash(),
        ]

        return hashlib.sha256(
            b"".join([bytes.fromhex(part) for part in parts])
        ).hexdigest()

    def process(self, *args, **kwargs):
        """Processing function that needs to be defined by user"""
        if not self._func:
            raise NotImplementedError("UDF processing is not implemented")
        return self._func(*args, **kwargs)

    def setup(self):
        """Initialization process executed on each worker before processing begins.
        This is needed for tasks like pre-loading ML models prior to scoring.
        """

    def teardown(self):
        """Teardown process executed on each process/worker after processing ends.
        This is needed for tasks like closing connections to end-points.
        """

    @contextmanager
    def _teardown_on_exit(self) -> Iterator[None]:
        """Run teardown() after processing, also when it fails or stops early.
        A teardown error after a processing error is logged, so the processing
        error is the one raised."""
        try:
            yield
        except BaseException:
            try:
                self.teardown()
            except Exception:
                logger.exception(
                    "Failed to tear down UDF %r after an error", self.verbose_name
                )
            raise
        self.teardown()

    def _init(
        self,
        sign: "UdfSignature",
        params: "SignalSchema",
        func: Callable | None,
    ):
        self.params = params
        self.output = sign.output_schema
        self.declared_output = None
        self._func = func

    @classmethod
    def _create(
        cls,
        sign: "UdfSignature",
        params: "SignalSchema",
    ) -> "Self":
        if isinstance(sign.func, AbstractUDF):
            if not isinstance(sign.func, cls):  # type: ignore[unreachable]
                raise UdfError(
                    f"cannot create UDF: provided UDF '{type(sign.func).__name__}'"
                    f" must be a child of target class '{cls.__name__}'",
                )
            result = sign.func
            func = None
        else:
            result = cls()
            func = sign.func

        result._init(sign, params, func)
        return result

    @property
    def name(self):
        return self.__class__.__name__

    @property
    @internal
    def verbose_name(self):
        """Returns the name of the function or class that implements the UDF."""
        if self._func and callable(self._func):
            if hasattr(self._func, "__name__"):
                return self._func.__name__
            if hasattr(self._func, "__class__") and hasattr(
                self._func.__class__, "__name__"
            ):
                return self._func.__class__.__name__
        return "<unknown>"

    @property
    def signal_names(self) -> Iterable[str]:
        return self.output.to_udf_spec().keys()

    def to_udf_wrapper(
        self,
        batch_size: int | None = None,
        batch: int | None = None,
        settings: "Settings | None" = None,
        *,
        parent_id_col: str | None = None,
        index_col: str | None = None,
        keep_empty: bool = False,
    ) -> UDFAdapter:
        if settings is not None:
            self._configure_prefetch(settings)
        spec = dict(self.output.to_udf_spec())
        if parent_id_col is not None:
            spec[parent_id_col] = UInt64
        if index_col is not None:
            spec[index_col] = SQLType.as_nullable(Int64()) if keep_empty else Int64()
        return UDFAdapter(
            self,
            spec,
            batch_size,
            batch,
            parent_id_col=parent_id_col,
            index_col=index_col,
            keep_empty=keep_empty,
        )

    def run(
        self,
        udf_fields: "Sequence[str]",
        udf_inputs: "Iterable[Any]",
        catalog: "Catalog",
        cache: bool,
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
    ) -> Iterator[Iterable[UDFResult] | UDFPart]:
        raise NotImplementedError

    @property
    def _has_file_inputs(self) -> bool:
        return bool(
            self.params
            and any(
                inspect.isclass(arm) and issubclass(arm, File)
                for name, param_type in self.params.values.items()
                if name not in self.params.setup_func
                for arm in union_arms(param_type)[0]
            )
        )

    @property
    def _effective_prefetch(self) -> int:
        """Prefetch only when an input can carry a file."""
        assert self.params is not None
        # a setup value's type is known only at run time
        setup = any(name in self.params.setup_func for name in self.params.values)
        return self._prefetch if setup or self._has_file_inputs else 0

    def _configure_prefetch(self, settings: "Settings") -> None:
        """Set the prefetch count and byte budget from the chain settings."""
        self._prefetch = settings.prefetch or 0
        self._prefetch_bytes = None
        self._prefetch_min_rows = 1
        # Batches keep the plain count; rows without files have nothing to fetch.
        if self.is_input_batched or not self._has_file_inputs:
            return
        self._prefetch_bytes = settings.prefetch_bytes
        if settings.prefetch_auto:
            self._prefetch = AUTO_PREFETCH
            if settings.prefetch_bytes is None:
                self._prefetch_bytes = AUTO_PREFETCH_BYTES
                self._prefetch_min_rows = 2 * DEFAULT_PREFETCH + 1

    @internal
    def read_columns(self) -> list[str]:
        """The db columns `run()` reads, besides sys__id and the partition id."""
        assert self.params is not None
        return self.params.read_columns()

    def _input_reader(
        self,
        udf_fields: "Sequence[str]",
        catalog: "Catalog",
        cache: bool,
        download_cb: Callback,
        include_id: bool = True,
    ) -> Callable[[Sequence[Any]], Sequence[Any]]:
        """A function reading the UDF's arguments (after ``sys__id`` when
        `include_id`) from an input row of `udf_fields`, compiled once per run."""
        assert self.params is not None
        id_names = ["sys__id"] if include_id else []
        columns = self.params.plain_columns()
        if columns is not None:
            positions = {name: i for i, name in enumerate(udf_fields)}
            names = [*id_names, *columns]
            if not names:
                return lambda row: ()
            getter = itemgetter(*(positions[c] for c in names))
            return getter if len(names) > 1 else lambda row: (getter(row),)
        read = self.params.row_reader(udf_fields)
        set_streams = self.params.set_file_streams
        id_pos = udf_fields.index("sys__id") if include_id else None

        def prepare(row: Sequence[Any]) -> Sequence[Any]:
            objs = read(row)
            set_streams(objs, catalog, cache, download_cb)
            return (row[id_pos], *objs) if id_pos is not None else objs

        return prepare


def noop(*args, **kwargs):
    pass


def _row_files(row: Iterable, batch_columns: set[int] | None) -> Iterator[File]:
    """Files in scalar arguments and batched data columns."""
    for i, obj in enumerate(row):
        if isinstance(obj, File):
            yield obj
        elif batch_columns is not None and i in batch_columns and isinstance(obj, list):
            yield from (item for item in obj if isinstance(item, File))


def _row_prefetch_targets(
    row: Iterable,
    batch_columns: set[int] | None,
    max_size: int | None = None,
    custom_prefetch: bool = False,
) -> tuple[list[File], list[tuple[File, bool]]]:
    """Files to fetch for ``row``, and the cache targets to budget, each with
    whether to evict it after the row. A parent file stays: a later row may read
    another of its virtual files, and evicting it would download it again."""
    to_fetch: list[File] = []
    targets: list[tuple[File, bool]] = []
    for obj in _row_files(row, batch_columns):
        if not obj.path:
            continue
        target = obj._prefetch_target()
        if not target.path:
            continue
        member = target is not obj
        if not member:  # a snapshot to evict, as the UDF may change its file
            target = obj.model_copy()
        if max_size is None or 0 < target.size <= max_size:
            targets.append((target, not member))
            # the row's own file, so the UDF reads it as cached
            to_fetch.append(target if member and not custom_prefetch else obj)
        elif custom_prefetch:
            to_fetch.append(obj)
    return to_fetch, targets


def _remove_target(target: File) -> None:
    catalog = target._catalog
    assert catalog is not None
    try:
        catalog.cache.remove(target)
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to remove prefetched item %r: %s", target.name, e)


# a cache target, its budgeted bytes, and whether to evict it after its rows
_Target = tuple[File, int, bool]


class _PrefetchBudget:
    """Listed-byte read-ahead target, allowing the legacy minimum row count."""

    def __init__(self, max_rows: int, max_bytes: int | None, min_rows: int = 1) -> None:
        self.max_rows, self.max_bytes = max_rows, max_bytes
        self.min_rows = min(max(1, min_rows), max_rows)
        self.rows = self.bytes = 0
        self.targets: Counter[str] = Counter()
        self.target_sizes: dict[str, int] = {}
        self.stopped = False
        self.changed = threading.Condition()

    def _target_size(self, target: File) -> int:
        if target.size > 0:
            return target.size
        if target.size == 0 and target.last_modified != TIME_ZERO:  # listed empty
            return 0
        return self.max_bytes or 0

    def targets_for(self, targets: Iterable[tuple[File, bool]]) -> dict[str, _Target]:
        by_oid: dict[str, _Target] = {}
        for target, evict in targets:
            oid = target.get_hash()
            size = self._target_size(target)
            prev = by_oid.get(oid)
            if prev is None or size > prev[1]:
                by_oid[oid] = (target, size, evict)
        return by_oid

    def _added_bytes(self, item: Mapping[str, _Target]) -> int:
        return sum(size for oid, (_, size, _) in item.items() if not self.targets[oid])

    def stop(self) -> None:
        with self.changed:
            self.stopped = True
            self.changed.notify_all()

    def take(self, item: Mapping[str, _Target]) -> None:
        with self.changed:
            while not self.stopped and (
                self.rows >= self.max_rows
                or (
                    self.rows >= self.min_rows
                    and self.max_bytes is not None
                    and (added := self._added_bytes(item)) > 0
                    and self.bytes + added > self.max_bytes
                )
            ):
                self.changed.wait()
            self.rows += 1
            for oid, (_, size, _) in item.items():
                if not self.targets[oid]:
                    self.bytes += size
                    self.target_sizes[oid] = size
                self.targets[oid] += 1

    def give_back(self, item: Mapping[str, _Target], remove: bool = False) -> None:
        with self.changed:
            self.rows -= 1
            for oid, (target, _, evict) in item.items():
                self.targets[oid] -= 1
                if not self.targets[oid]:
                    del self.targets[oid]
                    self.bytes -= self.target_sizes.pop(oid)
                    if remove and evict:
                        _remove_target(target)
            self.changed.notify_all()


async def _prefetch_input(
    files: Iterable[File],
    download_cb: Callback | None = None,
    after_prefetch: "Callable[[], None]" = noop,
    prefetch_file: "Callable[[File, Callback | None], abc.Awaitable[bool]] | None" = (
        None
    ),
) -> None:
    for obj in files:
        try:
            prefetched = (
                await prefetch_file(obj, download_cb)
                if prefetch_file is not None
                else await obj._prefetch(download_cb)
            )
            if prefetched:
                after_prefetch()
        except FileError as e:
            logger.warning("Skipping prefetch for '%s/%s': %s", obj.source, obj.path, e)


def _prefetch_inputs(
    prepared_inputs: "Iterable[T]",
    prefetch: int = 0,
    download_cb: Callback | None = None,
    after_prefetch: Callable[[], None] | None = None,
    remove_prefetched: bool = False,
    batch_columns: set[int] | None = None,
    max_size: int | None = None,
    max_bytes: int | None = None,
    min_rows: int = 2 * DEFAULT_PREFETCH + 1,
    prefetch_file: "Callable[[File, Callback | None], abc.Awaitable[bool]] | None" = (
        None
    ),
) -> "abc.Generator[T, None, None]":
    if not prefetch:
        yield from prepared_inputs
        return

    if after_prefetch is None:
        after_prefetch = noop
        if download_cb and hasattr(download_cb, "increment_file_count"):
            increment_file_count: Callable[[], None] = download_cb.increment_file_count
            after_prefetch = increment_file_count

    f = partial(
        _prefetch_input,
        download_cb=download_cb,
        after_prefetch=after_prefetch,
        prefetch_file=prefetch_file,
    )
    # prefetch=N holds N rows downloading, N downloaded and one in the UDF.
    budget = _PrefetchBudget(2 * prefetch + 1, max_bytes, min_rows)
    custom_prefetch = prefetch_file is not None

    async def fetch(
        item: tuple[T, list[File], dict[str, _Target]],
    ) -> tuple[T, dict[str, _Target]]:
        row, files, targets = item
        await f(files)
        return row, targets

    def admitted() -> Iterator[tuple[T, list[File], dict[str, _Target]]]:
        # Waiting here, before the read-ahead takes a row, leaves the rest of
        # the input to `parallel` peers.
        with safe_closing(prepared_inputs):
            for row in prepared_inputs:
                files, raw_targets = _row_prefetch_targets(
                    row, batch_columns, max_size, custom_prefetch
                )
                targets = budget.targets_for(raw_targets)
                budget.take(targets)
                yield row, files, targets

    mapper = AsyncMapper(fetch, admitted(), workers=prefetch, on_shutdown=budget.stop)
    with closing(mapper.iterate()) as row_iter:
        for row, targets in row_iter:
            try:
                yield row  # type: ignore[misc]
            finally:
                budget.give_back(targets, remove=remove_prefetched)


def _get_cache(
    cache: "Cache", prefetch: int = 0, use_cache: bool = False
) -> "AbstractContextManager[Cache]":
    tmp_dir = cache.tmp_dir
    assert tmp_dir
    if not use_cache:
        # cache=False = "don't write to persistent"; reads still hit it.
        if prefetch:
            # Temp cache for new writes (evicted at end), persistent as
            # read-only fallback for reads.
            return temporary_cache(
                tmp_dir, prefix="prefetch-", fallback=cache.as_readonly()
            )
        return nullcontext(cache.as_readonly())
    return nullcontext(cache)


def _batch_results(result: Any, expected: int, label: str) -> list[Any]:
    """Read one result per input row, consuming at most one extra result."""
    if isinstance(
        result, (str, bytes, bytearray, Mapping, AbstractSet)
    ) or not isinstance(result, Iterable):
        raise UdfError(
            f"{label} must return a list or iterator of row results, "
            f"got {type(result).__name__}. output= describes one row"
        )
    with safe_closing(result):
        results = list(islice(result, expected + 1))
    if len(results) != expected:
        got = f"more than {expected}" if len(results) > expected else len(results)
        raise UdfError(
            f"{label} must return one output per input row: "
            f"got {got} outputs for {expected} inputs"
        )
    return results


class Mapper(UDFBase):
    """Inherit from this class to pass to `DataChain.map()`.

    `process()` gets one row's values and returns one result, or a tuple for
    several output columns.

    For lists of rows per call, use `BatchMapper` with `DataChain.batch_map()`.
    """

    def run(
        self,
        udf_fields: "Sequence[str]",
        udf_inputs: "Iterable[Sequence[Any]]",
        catalog: "Catalog",
        cache: bool,
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
    ) -> Iterator[Iterable[UDFResult]]:
        self.setup()
        # Prepared columns holding one value per row: sys__id and data columns.
        batch_columns: set[int] | None = None
        if self.is_input_batched:
            assert self.params is not None
            batch_columns = {0} | {
                i
                for i, name in enumerate(self.params.values, 1)
                if name not in self.params.setup_func
            }
        label = (
            f"batch_map() function {(self.verbose_name if self._func else self.name)!r}"
        )
        prefetch = self._effective_prefetch
        output_row = OutputRows(self, catalog.warehouse)

        def _prepare_rows(udf_inputs) -> "abc.Generator[Sequence[Any], None, None]":
            prepare = self._input_reader(udf_fields, catalog, cache, download_cb)
            with safe_closing(udf_inputs):
                for row in udf_inputs:
                    if batch_columns is None:
                        yield prepare(row)
                        continue
                    yield [
                        list(col) if i in batch_columns else col[0]
                        for i, col in enumerate(zip(*map(prepare, row), strict=True))
                    ]

        prepared_inputs = _prepare_rows(udf_inputs)
        prepared_inputs = _prefetch_inputs(
            prepared_inputs,
            prefetch,
            download_cb=download_cb,
            remove_prefetched=bool(prefetch) and not cache,
            batch_columns=batch_columns,
            max_bytes=self._prefetch_bytes,
            min_rows=self._prefetch_min_rows,
        )

        def _results(progress) -> Iterator[tuple]:
            for id_, *udf_args in prepared_inputs:
                if batch_columns is None:
                    row = (*output_row(self.process(*udf_args)), id_)
                    progress.add(1)
                    yield row
                    continue
                self._batch_length = len(id_)
                results = _batch_results(self.process(*udf_args), len(id_), label)
                progress.add(len(results))
                # lazy: rows encoded before an invalid one are still written
                for row_id, result in zip(id_, results, strict=True):
                    yield (*output_row(result), row_id)

        with (
            self._teardown_on_exit(),
            closing(prepared_inputs),
            _Progress(processed_cb) as progress,
        ):
            # one lazy result for all rows: no per-row hand-off to the writer
            yield _results(progress)


class BatchMapper(Mapper):
    """Inherit from this class to pass to `DataChain.batch_map()`.

    `process()` receives a list of up to `batch` values for each column
    parameter, even with `batch=1`; resources from `chain.setup()` are passed
    unchanged. It returns `list[T]` or `Iterator[T]` with one result per input
    row, in input order, and the output column has type `T`. Any other number
    of results raises `UdfError`. `setup()` and `teardown()` run once per worker
    process.
    """

    is_input_batched = True


def _make_bound_adapter(fn: Callable, cols: list[str]) -> Callable:
    """Wrap a positional bound-spec callable so it can be invoked with
    column-name kwargs, uniformly with the other multi-signal entries."""

    def adapter(**kw: Any) -> Any:
        return fn(*(kw[c] for c in cols))

    return adapter


class _MultiSignalMapper(Mapper):
    """Mapper that runs N user functions per row, yielding N output signals.

    Implements `.map(a=f1, b=f2, ...)` as a single UDF stage: each row is
    iterated once, all functions run, and no intermediate column is
    materialized between them.

    If a function's parameter name matches another function's output name
    in the same call, the dependent function receives the producer's
    result instead of a row column. Execution order is a topological sort
    of that dependency graph; the order the user wrote the kwargs is
    irrelevant. Cycles raise ``ValueError`` at construction time.
    """

    def __init__(
        self,
        signal_map: "dict[str, Callable | UDFBase]",
        *,
        bound_columns: dict[str, list[str]] | None = None,
        batched: bool = False,
    ):
        super().__init__()
        self.is_input_batched = batched
        self._method_name = "batch_map" if batched else "map"
        self._signal_map = signal_map
        self._bound_columns = bound_columns or {}
        output_names = set(signal_map)
        self._per_func_params: dict[str, list[str]] = {}
        # For each function: which of its params come from another
        # function's output (dependencies) vs from an input row column.
        deps: dict[str, set[str]] = {}
        for name, fn in signal_map.items():
            if name in self._bound_columns:
                params = list(self._bound_columns[name])
            else:
                params = self._resolve_sig_params(name, fn)
            if name in params:
                raise DataChainParamsError(
                    f"{self._method_name}() entry {name!r} declares a parameter "
                    f"named {name!r} "
                    "- an entry can't read a column with the same name as its "
                    "own output. Rename the output or the parameter."
                )
            self._per_func_params[name] = params
            deps[name] = {p for p in params if p in output_names}

        try:
            self._exec_order = list(TopologicalSorter(deps).static_order())
        except CycleError as e:
            raise ValueError(
                f"Cyclic dependency between {self._method_name} functions: {e.args[1]}"
            ) from e

        # combined_params = union of params NOT resolved from other outputs,
        # in first-seen order. Consumed positionally by the UDF layer.
        seen: set[str] = set()
        self.combined_params: list[str] = []
        for name in signal_map:
            for p in self._per_func_params[name]:
                if p in output_names:
                    continue
                if p not in seen:
                    seen.add(p)
                    self.combined_params.append(p)

        # Pre-build one uniform kwargs-callable per entry so process() has a
        # single call path regardless of entry kind.
        self._callers: dict[str, Callable[..., Any]] = {}
        for name, fn in signal_map.items():
            if isinstance(fn, UDFBase):
                self._callers[name] = fn.process
            elif name in self._bound_columns:
                self._callers[name] = _make_bound_adapter(
                    fn, self._per_func_params[name]
                )
            else:
                self._callers[name] = fn

    def _resolve_sig_params(self, name: str, fn: "Callable | UDFBase") -> list[str]:
        """Derive parameter names from an entry's signature, rejecting shapes we
        can't call by kwarg."""
        if isinstance(fn, UDFBase):
            if not isinstance(fn, Mapper):
                raise DataChainParamsError(
                    f"{self._method_name}() entry {name!r} is a "
                    f"{type(fn).__name__}; only "
                    "Mapper subclasses (or plain callables) are supported "
                    "in multi-signal .map() - use .gen() / .agg() for "
                    "other UDF types"
                )
            sig_target = fn.process
        else:
            sig_target = fn
        sig_params = list(inspect.signature(sig_target).parameters.values())
        bad = [
            p.name
            for p in sig_params
            if p.kind
            not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        if bad:
            raise DataChainParamsError(
                f"{self._method_name}() function {name!r} has parameters that can't "
                f"be passed by name ({bad}); multi-signal .{self._method_name}() calls "
                "each function with keyword arguments"
            )
        return [p.name for p in sig_params]

    def _init(self, sign, params, func):
        super()._init(sign, params, func)
        # Give each inner UDFBase entry its own params/output so framework
        # attrs like self.signal_names, self.output, self.params work.
        # Params can be outer-input columns or sibling-entry outputs; both
        # flow into process() so both must show up in fn.params.
        output_values = sign.output_schema.values
        for name, fn in self._signal_map.items():
            if isinstance(fn, UDFBase):
                fn_param_types = {}
                for p in self._per_func_params[name]:
                    if p in params.values:
                        fn_param_types[p] = params.values[p]
                    elif p in output_values:
                        fn_param_types[p] = output_values[p]
                fn.params = SignalSchema(fn_param_types)
                fn.output = SignalSchema({name: output_values[name]})

    def process(self, *args):
        row_by_name = dict(zip(self.combined_params, args, strict=True))
        results: dict[str, Any] = {}
        for name in self._exec_order:
            params = self._per_func_params[name]
            kw = {p: (results[p] if p in results else row_by_name[p]) for p in params}
            if self.is_input_batched:
                assert self.params is not None
                kw = {
                    p: list(value)
                    if p in results or p not in self.params.setup_func
                    else value
                    for p, value in kw.items()
                }
            result = self._callers[name](**kw)
            if self.is_input_batched:
                result = _batch_results(
                    result, self._batch_length, f"batch_map() entry {name!r}"
                )
            results[name] = result
        if self.is_input_batched:
            return list(zip(*(results[name] for name in self._signal_map), strict=True))
        # Output order follows the user's declared kwarg order, not exec order.
        return tuple(results[name] for name in self._signal_map)

    def setup(self) -> None:
        for name in self._signal_map:
            fn = self._signal_map[name]
            if isinstance(fn, UDFBase):
                fn.setup()

    def teardown(self) -> None:
        for name in self._signal_map:
            fn = self._signal_map[name]
            if isinstance(fn, UDFBase):
                fn.teardown()

    @property
    def verbose_name(self) -> str:
        # The base property reads self._func, which is unset here.
        return ", ".join(self._signal_map)

    def hash(self, include_body: bool = True) -> str:
        # cache key must vary with the wrapped functions; the base
        # implementation would hash this class's process method, which is
        # identical across instances.
        parts = [
            fn.hash(include_body=include_body)
            if isinstance(fn, UDFBase)
            else _hash_udf_callable(fn, include_body=include_body)
            for fn in self._signal_map.values()
        ]
        # _bound_columns carries the chain-column routing for BoundSpec entries;
        # the bound closures don't encode it in their bytecode, so we mix it in
        # here to keep different routings distinct.
        routing = repr(sorted((k, tuple(v)) for k, v in self._bound_columns.items()))
        parts.append(hashlib.sha256(routing.encode()).hexdigest())
        parts.append(self.params.hash() if self.params else "")
        parts.append(self.output.hash())
        return hashlib.sha256(b"".join([bytes.fromhex(p) for p in parts])).hexdigest()


def _key_presence_values(
    row: Sequence[Any], specs: Sequence[tuple[int, str | None] | None]
) -> tuple[bool, ...]:
    return tuple(
        spec is None
        or (row[spec[0]] is not None and (spec[1] is None or row[spec[0]] == spec[1]))
        for spec in specs
    )


class Generator(UDFBase):
    """Inherit from this class to pass to `DataChain.gen()`.

    `process()` gets one row's values and yields any number of results. Each
    becomes a new row.
    """

    is_output_batched = True
    udf_kind = "gen"
    prefetch_max_size: int | None = None
    # (input, output) columns of a delta key each output row must keep
    delta_key: "Sequence[tuple[str, str]]" = ()
    delta_key_presence: "Sequence[tuple[KeyPresence, KeyPresence]]" = ()

    def read_columns(self) -> list[str]:
        keys = [spec[0] for spec, _ in self.delta_key_presence if spec is not None]
        return [*super().read_columns(), *(c for c, _ in self.delta_key), *keys]

    async def _prefetch_file(
        self, file: File, download_cb: Callback | None = None
    ) -> bool:
        target = file._prefetch_target()
        if not target.path or (
            self.prefetch_max_size is not None
            and not 0 < target.size <= self.prefetch_max_size
        ):
            return False
        return await target._prefetch(download_cb)

    def run(  # noqa: C901
        self,
        udf_fields: "Sequence[str]",
        udf_inputs: "Iterable[Sequence[Any]]",
        catalog: "Catalog",
        cache: bool,
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
    ) -> Iterator[UDFPart]:
        self.setup()
        signal_names = list(self.signal_names)
        key_inputs = [udf_fields.index(column) for column, _ in self.delta_key]
        key_outputs = [signal_names.index(column) for _, column in self.delta_key]
        presence_inputs = [
            (udf_fields.index(spec[0]), spec[1]) if spec is not None else None
            for spec, _ in self.delta_key_presence
        ]
        presence_outputs = [
            (signal_names.index(spec[0]), spec[1]) if spec is not None else None
            for _, spec in self.delta_key_presence
        ]
        key_columns = [column for _, column in self.delta_key]
        key_columns += [
            spec[0]
            for left, right in self.delta_key_presence
            if (spec := right or left) is not None
        ]
        input_keys: dict[Any, tuple] = {}
        prefetch = self._effective_prefetch
        output_rows = OutputRows(self, catalog.warehouse)

        def _prepare_rows(udf_inputs) -> "abc.Generator[Sequence[Any], None, None]":
            prepare = self._input_reader(udf_fields, catalog, cache, download_cb)
            with safe_closing(udf_inputs):
                for row in udf_inputs:
                    prepared = prepare(row)
                    if key_columns:
                        input_keys[prepared[0]] = tuple(
                            row[i] for i in key_inputs
                        ) + _key_presence_values(row, presence_inputs)
                    yield prepared

        def _check_delta_key(key, output):
            values = tuple(output[i] for i in key_outputs) + _key_presence_values(
                output, presence_outputs
            )
            for expected, value, column in zip(key, values, key_columns, strict=True):
                if value != expected:
                    from datachain.delta import delta_key_changed_error

                    raise delta_key_changed_error(
                        column.split(DEFAULT_DELIMITER)[0], "gen()"
                    )

        def _stored_rows(result_objs, key) -> "Iterator[UDFResult | pa.RecordBatch]":
            for result_obj in result_objs:
                pa = sys.modules.get("pyarrow")  # a batch implies pyarrow is loaded
                if pa is not None and isinstance(result_obj, pa.RecordBatch):
                    promoted = output_rows.promote_batch(result_obj)
                    if key is not None:
                        columns = (c.to_pylist() for c in promoted.columns)
                        for values in zip(*columns, strict=True):
                            _check_delta_key(key, values)
                    encoded = output_rows.encode_batch(promoted)
                    if isinstance(encoded, pa.RecordBatch):
                        yield encoded
                    else:
                        yield from encoded
                    continue
                values = output_rows.flatten(result_obj)
                if key is not None:
                    _check_delta_key(key, values)
                yield output_rows.encode(values)

        def _process_row(row_id, row):
            key = input_keys.pop(row_id) if key_columns else None
            result = self.process(*row)
            if result is None:
                result = iter(())
            with safe_closing(result) as result_objs:
                yield from _stored_rows(result_objs, key)

        prepared_inputs = _prepare_rows(udf_inputs)
        prepared_inputs = _prefetch_inputs(
            prepared_inputs,
            prefetch,
            download_cb=download_cb,
            remove_prefetched=bool(prefetch) and not cache,
            max_size=self.prefetch_max_size,
            max_bytes=self._prefetch_bytes,
            min_rows=self._prefetch_min_rows,
            prefetch_file=self._prefetch_file,
        )

        with (
            self._teardown_on_exit(),
            closing(prepared_inputs),
            _Progress(processed_cb) as progress,
        ):
            for row_id, *row in prepared_inputs:
                yield row_id, _process_row(row_id, row)
                progress.add(1)


class Aggregator(UDFBase):
    """Inherit from this class to pass to `DataChain.agg()`.

    `process()` gets, for each parameter, the list of values from all rows in
    a `partition_by` group, and yields any number of results.
    """

    is_input_batched = True
    is_output_batched = True
    udf_kind = "agg"

    def run(
        self,
        udf_fields: Sequence[str],
        udf_inputs: Iterable[RowsOutputBatch],
        catalog: "Catalog",
        cache: bool,
        download_cb: Callback = DEFAULT_CALLBACK,
        processed_cb: Callback = DEFAULT_CALLBACK,
    ) -> Iterator[UDFPart]:
        from datachain.data_storage.schema import PARTITION_COLUMN_ID

        self.setup()
        output_row = OutputRows(self, catalog.warehouse)
        prepare = self._input_reader(
            udf_fields, catalog, cache, download_cb, include_id=False
        )

        def _output(result_objs: Any) -> Iterator[tuple]:
            if result_objs is None:
                return
            with safe_closing(result_objs):
                yield from map(output_row, result_objs)

        # Check if partition_id is available (when partition_by is used)
        partition_id_idx = None
        if PARTITION_COLUMN_ID in udf_fields:
            partition_id_idx = list(udf_fields).index(PARTITION_COLUMN_ID)

        with self._teardown_on_exit():
            for batch in udf_inputs:
                # Get partition_id from first row if available (all rows in batch
                # share it). This is used to track which partition produced each
                # output for checkpoints
                input_id = None
                if partition_id_idx is not None:
                    input_id = batch[0][partition_id_idx]

                prepared_rows = [prepare(row) for row in batch]
                batched_args = zip(*prepared_rows, strict=False)
                # Convert aggregated column values to lists. This keeps behavior
                # consistent with the type hints promoted in the public API.
                udf_args = [
                    list(arg) if isinstance(arg, tuple) else arg for arg in batched_args
                ]
                output = _output(self.process(*udf_args))
                processed_cb.relative_update(len(batch))
                yield input_id, output
