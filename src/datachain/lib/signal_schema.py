r"""Public ``SignalSchema`` facade over the compiled ``datachain.lib.schema`` engine.

Overview
--------
Every :class:`~datachain.lib.dc.DataChain` carries a ``SignalSchema`` describing
its logical signals (``values: dict[str, DataType]``) and optional UDF setup
callbacks (``setup_func`` / ``setup_values``).

This module is a thin public facade for schema algebra (``resolve``, ``mutate``,
``plan_merge``, ``plan_group_by``, ``select_except_signals``, ``|``);
all low-level machinery lives in focused submodules under
:mod:`datachain.lib.schema`.

Invariants to Preserve
----------------------
1. **Reading previously persisted datasets**: Stored DB column names, the JSON
   wire format handled by ``serde.py``, and defaults for newly added ``File``
   columns must remain backward-compatible so older saved datasets stay readable.
2. **Treat ``values`` as immutable after construction**: ``graph``,
   ``_signal_plan``, and ``_file_stream_params`` are ``@cached_property``
   derived from ``values``. Always construct a new ``SignalSchema`` rather than
   mutating ``values`` in place.
3. **Keep low-level logic under ``datachain.lib.schema``**: Internal callers
   should use ``schema.graph`` and pure functions in ``lib/schema/`` instead of
   adding pass-through shims here.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import cached_property
from inspect import isclass
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Literal,
    get_args,
    get_origin,
    overload,
)

from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK

from datachain.func import literal
from datachain.func.binder import ExprBinder
from datachain.func.func import Func
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.data_model import (
    DataModel,
    DataType,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.codec import (
    SignalReader,
    build_signal_plan,
    file_stream_params,
    make_row_reader,
    set_file_streams,
    slice_schema_values,
)
from datachain.lib.schema.errors import (
    AmbiguousSignalError,
    SetupError,
    SignalRemoveError,
    SignalResolvingError,
    SignalResolvingTypeError,
    SignalSchemaError,
    SignalSchemaWarning,
)
from datachain.lib.schema.expr import BoundExpr
from datachain.lib.schema.graph import (
    ReadGuard,
    SchemaGraph,
    SchemaNode,
    validate_signal_names,
)
from datachain.lib.schema.plan import plan_group_by as _plan_group_by
from datachain.lib.schema.plan import plan_merge as _plan_merge
from datachain.lib.schema.resolver import extract_col_ref, lookup_node, resolve_node
from datachain.lib.schema.serde import (
    build_partial_values,
    create_feature_model,
    deserialize_schema,
    format_type_str,
    schema_hash,
    serialize_schema,
)
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import C, Column, ColumnExpr
from datachain.sql.types import SQLType

if TYPE_CHECKING:
    from datachain.catalog import Catalog
    from datachain.lib.schema.graph import ArmGuard

__all__ = [
    "AmbiguousSignalError",
    "SetupError",
    "SignalRemoveError",
    "SignalResolvingError",
    "SignalResolvingTypeError",
    "SignalSchema",
    "SignalSchemaError",
    "SignalSchemaWarning",
    "create_feature_model",
]


@dataclass
class SignalSchema:
    values: dict[str, DataType]
    setup_func: dict[str, Callable]
    setup_values: dict[str, Any] | None = dc_field(compare=False)
    _read_guards: dict[str, tuple[ReadGuard, ...]] = dc_field(
        default_factory=dict, repr=False
    )

    def __init__(
        self,
        values: dict[str, DataType],
        setup: dict[str, Callable] | None = None,
        *,
        _read_guards: dict[str, tuple[ReadGuard, ...]] | None = None,
    ):
        self.values = dict(values)
        self.setup_func = setup or {}
        self.setup_values = None
        self._read_guards = _read_guards or {}
        for key, func in self.setup_func.items():
            if not callable(func):
                raise SetupError(key, "value must be function or callable class")

    def __getstate__(self) -> dict[str, Any]:
        # Drop derived cached_property entries so worker payloads stay small.
        state = self.__dict__.copy()
        for key in ("graph", "_signal_plan", "_file_stream_params", "_without_sys"):
            state.pop(key, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("_read_guards", {})

    @cached_property
    def graph(self) -> SchemaGraph:
        return SchemaGraph.from_values(self.values)

    def validate(self, *, allow_sys: bool = True, with_sys: bool = False) -> None:
        """Validate signal names and physical column collision rules."""
        validate_signal_names(self.values, allow_sys=allow_sys)
        self.graph.validate_collisions(with_sys=with_sys)

    def _init_setup_values(self) -> dict[str, Any] | None:
        if self.setup_values is not None:
            return self.setup_values
        res = {}
        for key, func in self.setup_func.items():
            try:
                res[key] = func()
            except Exception as ex:
                raise SetupError(key, f"error when call function: '{ex}'") from ex
        self.setup_values = res
        return res

    @staticmethod
    def from_column_types(col_types: dict[str, Any]) -> "SignalSchema":
        signals: dict[str, DataType] = {}
        for field, col_type in col_types.items():
            if isinstance(col_type, SQLType):
                signals[field] = col_type.python_type
            elif isclass(col_type) and issubclass(col_type, SQLType):
                signals[field] = col_type().python_type
            else:
                raise SignalSchemaError(
                    f"signal schema cannot be obtained for column '{field}':"
                    f" unsupported type '{col_type}'"
                )
        return SignalSchema(signals)

    # ── Persistence & partial models (delegated to schema.serde) ──────────

    def serialize(self, *, include_sys: bool = True) -> dict[str, Any]:
        return serialize_schema(self.values, include_sys=include_sys)

    def hash(self) -> str:
        """Create SHA-256 hash of this schema."""
        return schema_hash(self.values)

    @staticmethod
    def deserialize(schema: dict[str, Any]) -> "SignalSchema":
        return SignalSchema(deserialize_schema(schema))

    def to_partial(self, *columns: str) -> "SignalSchema":
        """Return a schema restricted to ``columns``, building partial models."""
        return SignalSchema(build_partial_values(self.graph, columns))

    # ── Row & UDF codecs (delegated to schema.codec) ──────────────────────

    def _data_leaves(self) -> Iterator[SchemaNode]:
        if not self.setup_func:
            yield from self.graph.all_leaves
            return
        for name, root in self.graph.roots.items():
            if name not in self.setup_func:
                yield from root.iter_leaves()

    def to_udf_spec(self) -> dict[str, type[SQLType] | SQLType]:
        return {node.db_name: node.sql_type() for node in self._data_leaves()}

    @cached_property
    def _signal_plan(self) -> dict[str, SignalReader]:
        return build_signal_plan(self.graph, self.setup_func, self._read_guards)

    @cached_property
    def _file_stream_params(self) -> dict[str, bool]:
        return file_stream_params(self.values, self.setup_func)

    def row_reader(self, columns: Sequence[str]) -> Callable[[Any], list[Any]]:
        """Compiled per-row reader for ``columns``."""
        return make_row_reader(
            self._signal_plan,
            self._init_setup_values,
            columns,
        )

    def read_columns(self) -> list[str]:
        """DB columns read for this schema; setup signals read none."""
        cols = [n.db_name for n in self._data_leaves()]
        if not self._read_guards:
            return cols
        seen = set(cols)
        for guard_list in self._read_guards.values():
            for tag, _ in guard_list:
                if tag not in seen:
                    seen.add(tag)
                    cols.append(tag)
        return cols

    def plain_columns(self) -> list[str] | None:
        """DB columns when every signal reads back verbatim, else None."""
        if (
            self.setup_func
            or self._read_guards
            or not all(r.is_plain for r in self._signal_plan.values())
        ):
            return None
        return self.read_columns()

    def set_file_streams(
        self,
        objs: Sequence[Any],
        catalog: "Catalog",
        cache: bool = False,
        download_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        """Give every ``File`` reachable from ``objs`` its catalog stream."""
        set_file_streams(
            self.values, self._file_stream_params, objs, catalog, cache, download_cb
        )

    def slice(
        self,
        params: dict[str, DataType | Any],
        setup: dict[str, Callable] | None = None,
        is_batch: bool = False,
    ) -> "SignalSchema":
        """Validate UDF parameter types and return the sliced input schema."""
        values, guards = slice_schema_values(self.graph, params, setup, is_batch)
        return SignalSchema(values, setup, _read_guards=guards or None)

    # ── Inspection & display ──────────────────────────────────────────────

    def get_file_signal(self) -> str | None:
        return next(
            (
                name
                for name, node in self.graph.roots.items()
                if node.kind == "model"
                and node.model_cls is not None
                and issubclass(node.model_cls, File)
            ),
            None,
        )

    @overload
    def db_signals(
        self,
        name: str | None = None,
        as_columns: Literal[False] = False,
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[str]: ...

    @overload
    def db_signals(
        self,
        name: str | None = None,
        *,
        as_columns: Literal[True],
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[Column]: ...

    def db_signals(
        self,
        name: str | None = None,
        as_columns: bool = False,
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[str] | list[Column]:
        """DB columns as strings or typed ``Column``s, optionally under ``name``."""
        root = (
            lookup_node(self.graph, name, allow_dunder=True)
            if name is not None
            else None
        )
        if name is not None and root is None:
            return []
        return [  # type: ignore[return-value]
            Column(n.db_name, n.sql_type()) if as_columns else n.db_name
            for n in self.graph.walk(
                include_hidden=include_hidden,
                include_sentinels=include_sentinels,
                root=root,
            )
            if n.is_leaf
        ]

    def user_signals(
        self,
        *,
        include_hidden: bool = True,
        include_sys: bool = False,
        include_sentinels: bool = False,
    ) -> list[str]:
        return [
            node.dotted
            for node in self.graph.walk(
                include_hidden=include_hidden,
                include_sys=include_sys,
                include_sentinels=include_sentinels,
            )
            if node.is_leaf
        ]

    def compare_signals(
        self,
        other: "SignalSchema",
        *,
        include_hidden: bool = True,
        include_sys: bool = False,
    ) -> tuple[set[str], set[str]]:
        left = set(
            self.user_signals(include_hidden=include_hidden, include_sys=include_sys)
        )
        right = set(
            other.user_signals(include_hidden=include_hidden, include_sys=include_sys)
        )
        return left - right, right - left

    def get_signals(self, target_type: type[DataModel]) -> Iterator[str]:
        for node in self.graph.all_nodes:
            if node.model_cls is not None and issubclass(node.model_cls, target_type):
                yield node.dotted

    def get_flat_tree(
        self,
        include_hidden: bool = True,
        include_sys: bool = True,
        include_sentinels: bool = True,
    ) -> Iterator[tuple[list[str], DataType, bool, int]]:
        for node in self.graph.walk(
            include_hidden=include_hidden,
            include_sys=include_sys,
            include_sentinels=include_sentinels,
        ):
            yield list(node.path), node.typ, not node.is_leaf, node.depth

    def print_tree(
        self,
        indent: int = 2,
        start_at: int = 0,
        file: IO | None = None,
        *,
        include_hidden: bool = True,
    ) -> None:
        for node in self.graph.walk(
            include_hidden=include_hidden, include_sentinels=False
        ):
            total_indent = start_at + node.depth * indent
            col_name = " " * total_indent + node.raw_name
            print(col_name, format_type_str(node.typ), sep=": ", file=file)

            if get_origin(node.typ) is list:
                args = get_args(node.typ)
                if len(args) > 0 and ModelStore.is_pydantic(args[0]):
                    SignalSchema({"* list of": args[0]}).print_tree(
                        indent=indent,
                        start_at=total_indent + indent,
                        include_hidden=include_hidden,
                        file=file,
                    )

    # ── Schema algebra ────────────────────────────────────────────────────

    def resolve(self, *names: str) -> "SignalSchema":
        schema: dict[str, DataType] = {}
        guards: dict[str, tuple[ReadGuard, ...]] = {}
        for field in names:
            if not isinstance(field, str):
                raise SignalResolvingTypeError("select()", field)
            node = resolve_node(self.graph, field)
            schema[node.dotted] = node.typ
            if node.read_guards:
                guards[node.dotted] = node.read_guards
        return SignalSchema(schema, _read_guards=guards or None)

    def bind_expr(
        self,
        expr: Any,
        *,
        label: str | None = None,
        table: Any = None,
        assumed_present: frozenset["ArmGuard"] = frozenset(),
        coerce: bool = False,
        on_unbound: Callable[[Any], Any] | None = None,
    ) -> BoundExpr:
        """Bind a ``Func``, ``Function``, or SQLAlchemy ``ColumnExpr`` against
        this schema in one memoized pass."""
        return ExprBinder(
            self,
            table=table,
            assumed_present=assumed_present,
            on_unbound=on_unbound,
        ).bind(expr, label=label, coerce=coerce)

    def plan_group_by(
        self,
        partition_by: Sequence[str | Func | ColumnExpr],
        aggs: Mapping[str, Func],
    ) -> tuple["SignalSchema", list[Column], list[Column]]:
        """Plan ``group_by()``, returning ``(schema, select_cols, group_by_cols)``."""
        return _plan_group_by(self, partition_by, aggs)

    def select_except_signals(self, *args: str) -> "SignalSchema":
        """Return a schema excluding ``args`` (supports nested paths via partials)."""
        if not args:
            return self
        keep = dict.fromkeys(self.user_signals(include_hidden=True, include_sys=True))
        for signal in args:
            if not isinstance(signal, str):
                raise SignalResolvingTypeError("select_except()", signal)
            try:
                node = lookup_node(self.graph, signal)
            except AmbiguousSignalError as err:
                node = self.graph.by_dotted.get(err.owner) if err.owner else None
            root = self.graph.multiarm_root_for(node)
            if root is not None and root.dotted != signal:
                raise SignalRemoveError(
                    signal.split("."),
                    f"a Union is atomic; exclude the whole signal ({root.dotted!r}), "
                    "not one of its arms",
                )
            matches = (
                [n.dotted for n in node.iter_leaves(include_sentinels=False)]
                if node is not None
                else []
            )
            if not matches:
                raise SignalRemoveError(
                    signal.split("."),
                    "select_except() error - the signal does not exist",
                )
            for m in matches:
                keep.pop(m, None)
        return self.to_partial(*keep) if keep else SignalSchema({})

    def clone_without_file_signals(self) -> "SignalSchema":
        base = File._datachain_column_types.keys() - File._ADDED_COLUMNS.keys()
        drop = (
            File._datachain_column_types.keys() if base <= self.values.keys() else base
        )
        return SignalSchema({k: v for k, v in self.values.items() if k not in drop})

    @cached_property
    def _without_sys(self) -> "SignalSchema":
        if "sys" not in self.values:
            return self
        return SignalSchema({k: v for k, v in self.values.items() if k != "sys"})

    def clone_without_sys_signals(self) -> "SignalSchema":
        return self._without_sys

    def mutate(self, args_map: dict) -> "SignalSchema":
        new_values = self.values.copy()
        primitives = (bool, str, int, float)

        for name, value in args_map.items():
            current_type = None
            assumed: frozenset[ArmGuard] = frozenset()
            is_nested = name not in self.values and C.is_nested(name)
            if is_nested:
                try:
                    target_node = resolve_node(
                        self.graph, name, allow_dunder=True, allow_subtree=True
                    )
                    current_type = target_node.typ
                    assumed = frozenset(target_node.guards)
                except SignalResolvingError as err:
                    raise ValueError(
                        f"Creating new nested columns directly is not allowed: {name}"
                    ) from err

            if (
                isinstance(value, Column)
                and (src := extract_col_ref(value)[0]) in self.values
            ):
                del new_values[src]
                new_values[name] = self.values[src]
            elif isinstance(value, Column):
                new_values[name] = resolve_node(
                    self.graph, value, allow_subtree=True
                ).typ
            elif isinstance(value, primitives):
                val = literal(value)
                val.type = python_to_sql(type(value))()
                new_values[name] = sql_to_python(val)
            elif isinstance(value, (Func, ColumnExpr)):
                new_values[name] = self.bind_expr(
                    value, assumed_present=assumed
                ).py_type
            else:
                new_values[name] = value

            if is_nested:
                cur_inner, cur_opt = unwrap_optional(current_type)
                widened = self.graph.multiarm_root_for(
                    lookup_node(self.graph, name, allow_dunder=True)
                ) is not None and (unwrap_optional(new_values[name])[0] == current_type)
                fits_optional = cur_opt and new_values[name] == cur_inner
                if (
                    current_type != new_values[name]
                    and not widened
                    and not fits_optional
                ):
                    raise ValueError(
                        f"Altering nested column type is not allowed: {name}, "
                        f"current type: {current_type}, new type: {new_values[name]}"
                    )
                del new_values[name]

        return SignalSchema(new_values)

    def plan_merge(
        self,
        right_schema: "SignalSchema",
        rname: str,
        left_nullable: bool = False,
        right_nullable: bool = False,
    ) -> tuple[
        "SignalSchema",
        dict[str, str],
        tuple[tuple[str, str], ...],
        tuple[tuple[str, str], ...],
    ]:
        """Return ``(merged, right_renames, left_tags, right_tags)`` for ``merge``."""
        return _plan_merge(
            self,
            right_schema,
            rname,
            left_nullable=left_nullable,
            right_nullable=right_nullable,
        )

    def __or__(self, other: "SignalSchema") -> "SignalSchema":
        new_values = dict(self.values)
        existing_roots = {name.partition(".")[0] for name in new_values}
        for name, new_type in other.values.items():
            if name in new_values:
                if new_values[name] != new_type:
                    raise DataChainColumnError(
                        name, "signal already exists with a different type"
                    )
                continue
            root = name.partition(".")[0]
            if root in existing_roots:
                raise DataChainColumnError(name, "signal root already exists in schema")
            new_values[name] = new_type
            existing_roots.add(root)
        return self.__class__(new_values)
