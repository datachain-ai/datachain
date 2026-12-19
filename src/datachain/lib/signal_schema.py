r"""Pure L1 ``SignalSchema`` value object and row-codec facade.

Overview
--------
Every :class:`~datachain.lib.dc.DataChain` carries a ``SignalSchema`` describing
its logical signals (``values: dict[str, DataType]``) and optional UDF setup
callbacks (``setup_func`` / ``setup_values``).

``SignalSchema`` is strictly pure Python (L1): zero SQLAlchemy, ``fsspec``,
``datachain.sql``, ``query``, ``func``, or ``File`` imports. SQL lowering lives
in ``datachain.query.schema_sql``, expression binding in ``datachain.func.binder``,
and ``File`` stream/signal helpers in ``datachain.lib.file``.

Invariants to Preserve
----------------------
1. **Reading previously persisted datasets**: Stored DB column names and the JSON
   wire format handled by ``serialization.py`` must remain backward-compatible so older
   saved datasets stay readable.
2. **Treat ``values`` as immutable after construction**: ``graph``,
   ``_signal_plan``, and ``_without_sys`` are ``@cached_property`` derived from
   ``values``. Always construct a new ``SignalSchema`` rather than mutating
   ``values`` in place.
"""

import hashlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import cached_property
from inspect import isclass
from typing import IO, Any, get_args, get_origin

from datachain import json
from datachain.error import DataChainColumnError
from datachain.lib.data_model import (
    DEFAULT_DELIMITER,
    DataModel,
    DataType,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.codec import (
    SignalReader,
    build_signal_plan,
    compile_row_reader,
    make_record_presence_inferrer,
    make_row_flattener,
    resolve_compat_annotation,
)
from datachain.lib.schema.graph import (
    AmbiguousSignalError,
    ReadGuard,
    SchemaGraph,
    SchemaNode,
    SetupError,
    SignalRemoveError,
    SignalResolvingError,
    SignalResolvingTypeError,
    SignalSchemaError,
    SignalSchemaWarning,
    extract_col_ref,
    is_col_ref,
    lookup_node,
    resolve_node,
    validate_signal_names,
)
from datachain.lib.schema.serialization import (
    create_feature_model,
    deserialize_schema,
    format_type_str,
    serialize_schema,
)
from datachain.lib.schema.transform import build_partial_values

__all__ = [
    "DEFAULT_DELIMITER",
    "AmbiguousSignalError",
    "SetupError",
    "SignalRemoveError",
    "SignalResolvingError",
    "SignalResolvingTypeError",
    "SignalSchema",
    "SignalSchemaError",
    "SignalSchemaWarning",
    "create_feature_model",
    "make_record_presence_inferrer",
    "make_row_flattener",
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
        state = self.__dict__.copy()
        for key in ("graph", "_signal_plan", "_without_sys"):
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

    def serialize(self, *, include_sys: bool = True) -> dict[str, Any]:
        return serialize_schema(self.values, include_sys=include_sys)

    def hash(self) -> str:
        """Create SHA-256 hash of this schema."""
        json_str = json.dumps(self.serialize(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(json_str.encode("utf-8")).hexdigest()

    @staticmethod
    def deserialize(schema: dict[str, Any]) -> "SignalSchema":
        return SignalSchema(deserialize_schema(schema))

    def to_partial(self, *columns: str) -> "SignalSchema":
        """Return a schema restricted to ``columns``, building partial models."""
        return SignalSchema(build_partial_values(self.graph, columns))

    def data_leaves(self) -> Iterator[SchemaNode]:
        """Yield physical leaf ``SchemaNode``s for non-setup signals."""
        if not self.setup_func:
            yield from self.graph.all_leaves
            return
        for name, root in self.graph.roots.items():
            if name not in self.setup_func:
                yield from root.iter_leaves()

    @cached_property
    def _signal_plan(self) -> dict[str, SignalReader]:
        return build_signal_plan(self.graph, self.setup_func, self._read_guards)

    def resolve_compat_types(self) -> "SignalSchema":
        """Replace compat model annotations with their runtime target types."""
        values = {k: resolve_compat_annotation(v) for k, v in self.values.items()}
        if values == self.values:
            return self
        return SignalSchema(values, self.setup_func)

    def row_reader(self, columns: Sequence[str]) -> Callable[[Any], list[Any]]:
        """Compile a per-row reader for ``columns`` once per query."""
        return compile_row_reader(self._signal_plan, columns, self._init_setup_values)

    def read_columns(self) -> list[str]:
        """DB columns read for this schema; setup signals read none."""
        cols = [n.db_name for n in self.data_leaves()]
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

    def slice(
        self,
        params: dict[str, DataType | Any],
        setup: dict[str, Callable] | None = None,
        is_batch: bool = False,
    ) -> "SignalSchema":
        """Validate UDF parameter types and return the sliced input schema."""
        setup_params = setup.keys() if setup else ()
        schema: dict[str, DataType] = {}
        guards: dict[str, tuple[ReadGuard, ...]] = {}
        for param, param_type in params.items():
            if param in setup_params:
                schema[param] = str
                continue
            node = resolve_node(self.graph, param)
            key = node.dotted
            if key in schema:
                raise SignalResolvingError(
                    param.split("."), f"resolves to duplicate signal '{key}'"
                )
            if node.read_guards:
                guards[key] = node.read_guards
            schema_type = node.typ
            if param_type is Any:
                schema[key] = schema_type
                continue
            param_origin = get_origin(param_type)
            schema_inner, schema_opt = unwrap_optional(schema_type)
            can_be_none = schema_opt or bool(node.enclosing_guards)
            if can_be_none:
                if schema_opt and node.is_leaf:
                    schema_type = schema_inner
                param_inner, param_opt = unwrap_optional(param_type)
                if param_opt:
                    param_type = param_inner
            if is_batch:
                if param_type is list:
                    schema[key] = schema_type
                    continue
                if param_origin is not list:
                    raise SignalResolvingError(
                        param.split("."), "is not a list; annotate it as list[T]"
                    )
                param_type = get_args(param_type)[0]
                if param_type is Any:
                    schema[key] = schema_type
                    continue
                if can_be_none:
                    param_type = unwrap_optional(param_type)[0]
            if (
                param_type == schema_inner
                or param_type == resolve_compat_annotation(schema_inner)
                or (
                    isclass(param_type)
                    and isclass(schema_inner)
                    and issubclass(param_type, DataModel)
                    and issubclass(schema_inner, DataModel)
                    and param_type._is_file_model
                    and schema_inner._is_file_model
                )
            ):
                schema[key] = schema_type
                continue
            raise SignalResolvingError(
                param.split("."), f"types mismatch: {param_type} != {schema_inner}"
            )
        return SignalSchema(schema, setup, _read_guards=guards or None)

    def db_signals(
        self,
        name: str | None = None,
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[str]:
        """Physical DB column names, optionally restricted to ``name``."""
        root = (
            lookup_node(self.graph, name, allow_dunder=True)
            if name is not None
            else None
        )
        if name is not None and root is None:
            return []
        return [
            n.db_name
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

    def select_except_signals(self, *args: Any) -> "SignalSchema":
        """Return a schema excluding ``args`` (supports nested paths via partials)."""
        if not args:
            return self
        keep = dict.fromkeys(self.user_signals(include_hidden=True, include_sys=True))
        for arg in args:
            if not is_col_ref(arg):
                raise SignalResolvingTypeError(
                    "select_except()", arg, "`str` or `Column` type"
                )
            raw = extract_col_ref(arg)[0]
            try:
                node = lookup_node(self.graph, arg)
            except AmbiguousSignalError as err:
                if err.owner:
                    raise SignalRemoveError(
                        raw.split("."),
                        f"a Union is atomic; exclude the whole signal "
                        f"({err.owner!r}), not one of its arms",
                    ) from err
                node = None
            root = self.graph.multiarm_root_for(node)
            owner = root.dotted if root is not None and root is not node else None
            if owner is not None:
                raise SignalRemoveError(
                    raw.split("."),
                    f"a Union is atomic; exclude the whole signal ({owner!r}), "
                    "not one of its arms",
                )
            matches = (
                [n.dotted for n in node.iter_leaves(include_sentinels=False)]
                if node is not None
                else []
            )
            if not matches:
                raise SignalRemoveError(
                    raw.split("."),
                    "select_except() error - the signal does not exist",
                )
            for m in matches:
                keep.pop(m, None)
        return self.to_partial(*keep) if keep else SignalSchema({})

    @cached_property
    def _without_sys(self) -> "SignalSchema":
        if "sys" not in self.values:
            return self
        return SignalSchema({k: v for k, v in self.values.items() if k != "sys"})

    def clone_without_sys_signals(self) -> "SignalSchema":
        return self._without_sys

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
