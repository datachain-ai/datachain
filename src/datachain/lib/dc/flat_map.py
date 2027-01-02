import copy
import hashlib
import inspect
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, get_args, get_origin

import attrs
import sqlalchemy
from attrs import frozen
from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from pydantic import BaseModel
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import Select

from datachain.data_storage.schema import partition_col_names
from datachain.delta import delta_key_changed_error
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    arm_selector,
    is_mapping_annotation,
    is_sequence_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.signal_schema import SignalResolvingError, SignalSchema
from datachain.lib.udf import (
    BoundSpec,
    Generator,
    UDFAdapter,
    UDFBase,
    UdfError,
    UDFPart,
    UDFResult,
)
from datachain.lib.udf_signature import UdfSignatureError, _resolve_annotation
from datachain.lib.utils import (
    AbstractUDF,
    DataChainColumnError,
    DataChainParamsError,
    callable_name,
)
from datachain.query.dataset import QueryGeneratorFunc, RowGenerator
from datachain.query.schema import DEFAULT_DELIMITER, ColumnMeta
from datachain.sql.types import Int64, SQLType, UInt64
from datachain.utils import safe_closing

from .utils import OutputType, Sys

if TYPE_CHECKING:
    import pyarrow as pa

    from datachain.catalog import Catalog
    from datachain.lib.udf import KeyPresence
    from datachain.query.batch import RowsOutput

    from .datachain import DataChain

ChainT = TypeVar("ChainT", bound="DataChain")

FLAT_MAP_PARENT_ID = "sys__parent_id"


def _empty_signal_value(tp: Any) -> Any:
    inner, _ = unwrap_optional(tp)
    if inner is list or is_sequence_annotation(inner):
        return []
    if inner is dict or is_mapping_annotation(inner):
        return {}
    return None


def _guard_items(result: Iterable[Any], *, multi_out: bool) -> Iterator[Any]:
    with safe_closing(result):
        for item in result:
            if multi_out and isinstance(item, (str, bytes, bytearray, dict)):
                raise UdfError(
                    f"flat_map() yielded {type(item).__name__!r} for "
                    "multi-column output; yield a tuple or DataModel instead"
                )
            if not multi_out and isinstance(item, tuple):
                if len(item) != 1:
                    raise UdfError(
                        f"flat_map() yielded a {len(item)}-tuple for single-column "
                        "output; specify all output columns via output="
                    )
                yield item[0]
            else:
                yield item


@attrs.define(slots=False)
class FlatMapAdapter(UDFAdapter):
    """Wrap a Generator UDF with parent ID, optional index, tags, and empty rows."""

    index_col: str | None = None
    keep_empty: bool = False
    promoted_output: SignalSchema | None = None
    tag_insertions: tuple[tuple[int, str], ...] = ()

    def hash(self, include_body: bool = True) -> str:
        """Compute checkpoint hash including flat_map options and tag insertions."""
        base_hash = super().hash(include_body=include_body)
        param_order = tuple(self.inner.params.values) if self.inner.params else ()
        output_order = tuple(self.output)
        parts = [
            base_hash,
            f"flat_map:{self.keep_empty}:{self.index_col!r}:{self.tag_insertions!r}",
            f"{param_order!r}:{output_order!r}",
        ]
        return hashlib.sha256(":".join(parts).encode()).hexdigest()

    def _flat_map_rows(
        self,
        row_id: Any,
        part_rows: "Iterable[UDFResult | pa.RecordBatch]",
        empty_row: tuple | None,
    ) -> "Iterator[UDFResult | pa.RecordBatch]":
        idx = 0
        has_index = self.index_col is not None
        tags = self.tag_insertions
        with safe_closing(part_rows):
            for item in part_rows:
                if isinstance(item, tuple):
                    if tags:
                        vals = list(item)
                        for pos, tag in tags:
                            vals.insert(pos, tag)
                        row = tuple(vals)
                    else:
                        row = item
                    yield (*row, row_id, idx) if has_index else (*row, row_id)
                    idx += 1
                elif n := item.num_rows:
                    pa = sys.modules["pyarrow"]
                    cols = list(item.columns)
                    for pos, tag in tags:
                        cols.insert(pos, pa.repeat(pa.scalar(tag, type=pa.string()), n))
                    cols.append(pa.repeat(pa.scalar(row_id, type=pa.uint64()), n))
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
        """Run the inner Generator and decorate rows with parent ID, tags, and index."""
        empty_row: tuple | None = None
        if self.keep_empty:
            schema = self.promoted_output or self.inner.output
            empty_vals = [_empty_signal_value(tp) for tp in schema.values.values()]
            flat_empty = schema.row_flattener()(
                empty_vals[0] if len(empty_vals) == 1 else tuple(empty_vals)
            )
            spec = schema.to_udf_spec()
            empty_row = catalog.warehouse.row_codec(spec.values()).encode(flat_empty)

        inner = copy.copy(self.inner)
        orig_process = inner.process
        multi_out = len(inner.output.values) > 1

        def _guarded_process(*args: Any, **kwargs: Any) -> Any:
            result = orig_process(*args, **kwargs)
            if result is None:
                return None
            if isinstance(
                result, (str, bytes, bytearray, dict, BaseModel)
            ) or not isinstance(result, Iterable):
                raise UdfError(
                    f"flat_map() expects an iterable, got {type(result).__name__!r}"
                )
            return _guard_items(result, multi_out=multi_out)

        inner.process = _guarded_process  # type: ignore[method-assign]
        inner_results = inner.run(
            udf_fields,
            udf_inputs,
            catalog,
            cache,
            download_cb,
            processed_cb,
        )
        with safe_closing(inner_results):
            for part_key, part_rows in inner_results:  # type: ignore[misc]
                yield part_key, self._flat_map_rows(part_key, part_rows, empty_row)


@frozen
class FlatMapStep(RowGenerator):
    """Expand parent rows 1:N via a generator UDF and SQL-join parent columns."""

    bounds_columns: ClassVar[bool] = False

    def create_result_query(  # type: ignore[override]
        self, udf_table, query: Select
    ) -> tuple[QueryGeneratorFunc, list[ColumnElement]]:
        """Join generated child rows back to their parent rows on sys__parent_id."""
        subq = query.subquery()
        sys_names = ("sys__id", "sys__rand")
        parent_cols = [
            c.label(c.name)
            for c in subq.c
            if c.name not in partition_col_names and c.name not in sys_names
        ]
        sys_cols = [c.label(c.name) for c in udf_table.c if c.name in sys_names]
        new_cols = [
            c.label(c.name)
            for c in udf_table.c
            if c.name not in sys_names and c.name != FLAT_MAP_PARENT_ID
        ]
        all_cols: list[ColumnElement] = [*sys_cols, *parent_cols, *new_cols]

        def q(*columns):
            joined = udf_table.join(
                subq, subq.c.sys__id == udf_table.c[FLAT_MAP_PARENT_ID]
            )
            return sqlalchemy.select(*columns).select_from(joined)

        return q, all_cols


def _validate_flat_map_entries(signal_map: dict[str, Any]) -> None:
    settings_names = {"parallel", "workers", "cache", "min_task_size", "batch_size"}
    for name, fn in signal_map.items():
        if callable(fn) or isinstance(fn, (UDFBase, BoundSpec)):
            continue
        if name in settings_names:
            hint = f"Set {name} via .settings({name}=...), not in flat_map()."
        else:
            hint = "Named outputs must be functions or Generator instances."
        raise DataChainParamsError(f"flat_map() entry {name!r} is not callable. {hint}")


def _validate_flat_map_target(
    chain_name: str,
    func: Callable | UDFBase | BoundSpec | None,
    signal_map: dict[str, Any],
    output: OutputType,
) -> None:
    if (
        isinstance(output, Sequence)
        and not isinstance(output, (str, bytes))
        and len(set(output)) != len(output)
    ):
        raise DataChainParamsError("flat_map() output contains duplicate signal names")
    if (
        not signal_map
        and output is not None
        and not isinstance(output, (str, Sequence, dict))
    ):
        raise DataChainParamsError(
            "signal name is not specified; pass signal_name=func or output={name: type}"
        )
    target = func if func is not None else next(iter(signal_map.values()), None)
    if target is None or isinstance(target, BoundSpec):
        return
    fn = target.process if isinstance(target, AbstractUDF) else target
    if not callable(fn):
        return
    if inspect.isasyncgenfunction(fn):
        raise DataChainParamsError(
            f"flat_map() does not support async generator function "
            f"{callable_name(target)!r}"
        )
    if output and not isinstance(output, (str, Sequence)):
        return
    try:
        anno = _resolve_annotation(inspect.signature(fn).return_annotation, fn)
    except (TypeError, ValueError):
        return
    anno, _ = unwrap_optional(anno)
    if anno is list or (get_origin(anno) is list and not get_args(anno)):
        raise UdfSignatureError(
            chain_name,
            f"flat_map() function {callable_name(target)!r} returns "
            "unparameterized 'list'; annotate the element type as "
            "list[T] (or Iterator[T]) or pass a type via output=",
        )


def _validate_flat_map_columns(
    existing_schema: SignalSchema, output_schema: SignalSchema, index: str | None
) -> None:
    def _root(name: str) -> str:
        return name.split(".", 1)[0].split(DEFAULT_DELIMITER, 1)[0]

    def _is_sys(name: str) -> bool:
        cf = name.casefold()
        return cf in ("sys", "_custom_types") or cf.startswith(
            ("sys.", f"sys{DEFAULT_DELIMITER}")
        )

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
) -> tuple[SignalSchema, tuple[tuple[int, str], ...]]:
    promoted: dict[str, Any] = {}
    new_tags: dict[str, str] = {}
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
            if (
                union_layout(v) is None
                and (layout := union_layout(promoted_type)) is not None
            ):
                col_prefix = k.replace(".", DEFAULT_DELIMITER)
                new_tags[f"{col_prefix}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"] = (
                    arm_selector(layout.arms[0])
                )
            promoted[k] = promoted_type
    promoted_schema = SignalSchema(promoted)
    if not new_tags:
        return promoted_schema, ()
    prom_cols = list(promoted_schema.to_udf_spec())
    insertions = tuple(
        (idx, new_tags[col]) for idx, col in enumerate(prom_cols) if col in new_tags
    )
    return promoted_schema, insertions


def _output_touches_key(output: SignalSchema, key: str) -> bool:
    """Whether `output` creates `key` or overlaps with it at any nesting depth."""
    targets = {ColumnMeta.to_db_name(key)}
    try:
        targets.add(output.to_db_col(key))
    except SignalResolvingError:
        pass
    candidates = {ColumnMeta.to_db_name(name) for name in output.values} | {
        str(col) for col in output.db_signals()
    }
    return any(
        col == target
        or col.startswith(target + DEFAULT_DELIMITER)
        or target.startswith(col + DEFAULT_DELIMITER)
        for target in targets
        for col in candidates
    )


def _flat_map_delta_keys(
    chain: "DataChain", output: SignalSchema
) -> tuple[list[tuple[str, str]], list[tuple["KeyPresence", "KeyPresence"]]]:
    """Pair each composite delta key component individually (parent keys remain)."""
    from .datachain import _paired_key_columns

    pairs: list[tuple[str, str]] = []
    presence: list[tuple[KeyPresence, KeyPresence]] = []
    for on, result_on in chain._delta_key_specs():
        for on_i, res_i in zip(on, result_on, strict=True):
            matched = False
            for key in ([on_i], [res_i]):
                try:
                    columns, present = _paired_key_columns(
                        chain.signals_schema, key, output, [res_i]
                    )
                    pairs.extend(columns)
                    presence.extend(present)
                    matched = True
                    break
                except (SignalResolvingError, DataChainParamsError):
                    continue
            if not matched:
                if _output_touches_key(output, res_i):
                    chain._check_delta_key_mutation("flat_map()", {res_i: None})
                if _output_touches_key(output, on_i):
                    raise delta_key_changed_error(on_i, "flat_map()")
    return list(dict.fromkeys(pairs)), list(dict.fromkeys(presence))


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
    _validate_flat_map_entries(signal_map)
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
    _validate_flat_map_target(chain.name or "", func, signal_map, output)

    udf_obj = chain._udf_to_obj(
        Generator,
        func,  # type: ignore[arg-type]
        params,
        output,
        signal_map,
        allow_list_return=True,
    )
    udf_obj.udf_kind = "flat_map"
    if keep_empty:
        promoted_output, tag_insertions = _promote_keep_empty_schema(udf_obj.output)
    else:
        promoted_output, tag_insertions = udf_obj.output, ()

    _validate_flat_map_columns(chain.signals_schema, promoted_output, index)
    if index is not None:
        chain._check_delta_key_mutation("flat_map()", {index: None})
    for on, _result_on in chain._delta_key_specs():
        for on_i in on:
            if _output_touches_key(promoted_output, on_i) or (
                index is not None
                and _output_touches_key(SignalSchema({index: int}), on_i)
            ):
                raise delta_key_changed_error(on_i, "flat_map()")
    if keep_empty:
        chain._check_delta_key_mutation(
            "flat_map()", dict.fromkeys(promoted_output.values, None)
        )
    else:
        udf_obj.delta_key, udf_obj.delta_key_presence = _flat_map_delta_keys(
            chain, udf_obj.output
        )

    adapter_output = dict(promoted_output.to_udf_spec())
    adapter_output[FLAT_MAP_PARENT_ID] = UInt64()
    if index is not None:
        adapter_output[index] = SQLType.as_nullable(Int64()) if keep_empty else Int64()
    udf_obj._configure_prefetch(chain._settings)
    udf_adapter = FlatMapAdapter(
        inner=udf_obj,
        output=adapter_output,
        batch_size=chain._settings.batch_size,
        index_col=index,
        keep_empty=keep_empty,
        promoted_output=promoted_output if keep_empty else None,
        tag_insertions=tag_insertions,
    )
    extra = (
        SignalSchema({index: SignalSchema._optionalize(int, keep_empty)})
        if index is not None
        else SignalSchema({})
    )
    return chain._evolve(
        query=chain._query.generate(
            udf_adapter,
            input_schema=chain.signals_schema,
            step_cls=FlatMapStep,
            **chain._settings.to_dict(),
        ),
        signal_schema=(
            SignalSchema({"sys": Sys}) | chain.signals_schema | promoted_output | extra
        ),
    )
