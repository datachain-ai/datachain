import copy
import hashlib
import logging
import math
import types
import warnings
import weakref
from collections.abc import (
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from inspect import isclass
from operator import itemgetter
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Final,
    NamedTuple,
    Optional,
    Union,
    get_args,
    get_origin,
)

from fsspec import Callback
from fsspec.callbacks import DEFAULT_CALLBACK
from pydantic import BaseModel, Field, ValidationError, create_model
from sqlalchemy import and_, asc, cast, desc, nulls_last, or_, true
from sqlalchemy.sql import operators as sa_operators
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BooleanClauseList,
    Cast,
    Grouping,
    Label,
    UnaryExpression,
)
from sqlalchemy.sql.visitors import iterate, replacement_traverse

from datachain import json
from datachain.func import literal
from datachain.func.func import Func
from datachain.lib.convert.flatten import (
    classify_field,
    flatten,
    flatten_value,
    iter_field_columns,
    union_value_match,
)
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.convert.sql_to_python import sql_to_python
from datachain.lib.convert.unflatten import (
    ModelReader,
    read_union,
    unflatten_to_json_pos,
)
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    TYPE_TAG_FIELD,
    DataModel,
    DataType,
    annotation_parts,
    arm_selector,
    compute_model_fingerprint,
    is_mapping_annotation,
    is_sequence_annotation,
    is_tuple_annotation,
    key_needs_json_decode,
    skip_optional_promotion,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import BUILTIN_MODELS, ModelStore
from datachain.lib.utils import (
    DataChainColumnError,
    DataChainParamsError,
    type_to_str,
)
from datachain.query.schema import DEFAULT_DELIMITER, C, Column, ColumnExpr, ColumnMeta
from datachain.sql.types import SQLType, String

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from datachain.catalog import Catalog
    from datachain.lib.data_model import UnionLayout


logger = logging.getLogger(__name__)

NAMES_TO_TYPES = {
    "int": int,
    "str": str,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "bytes": bytes,
    "datetime": datetime,
    "Final": Final,
    "Union": Union,
    "Optional": Optional,
    "List": list,
    "Dict": dict,
    "Tuple": tuple,
    "Literal": Any,
    "Any": Any,
}


# Keyed on the model class, not the annotation: a program defines a fixed handful
# of models but an unbounded variety of annotations, so an annotation-keyed cache
# can thrash. Weak keys keep dynamically created models (`create_model`, setup
# values) collectable in long-lived processes.
_FILE_BEARING_FIELDS: "MutableMapping[type[BaseModel], tuple]" = (
    weakref.WeakKeyDictionary()
)


class SignalSchemaError(DataChainParamsError):
    pass


class SignalSchemaWarning(RuntimeWarning):
    pass


class SignalResolvingError(SignalSchemaError):
    def __init__(self, path: list[str] | None, msg: str):
        self._path = path
        self._msg = msg
        if path:
            name = " '" + ".".join(path) + "'"
            msg = f"cannot resolve signal name{name}: {msg}"
        super().__init__(msg)

    def __reduce__(self):
        return self.__class__, (self._path, self._msg)


class SetupError(SignalSchemaError):
    def __init__(self, name: str, msg: str):
        self._name = name
        self._msg = msg
        super().__init__(f"cannot setup value '{name}': {msg}")

    def __reduce__(self):
        return self.__class__, (self._name, self._msg)


def generate_merge_root_mapping(
    left_names: Iterable[str],
    right_names: Sequence[str],
    *,
    extract_root: Callable[[str], str],
    prefix: str,
) -> dict[str, str]:
    """Compute root renames for schema merges.

    Returns a mapping from each right-side root to the target root name while
    preserving the order in which right-side roots first appear. The mapping
    avoids collisions with roots already present on the left side and among
    the right-side roots themselves. When a conflict is detected, the
    ``prefix`` string is used to derive candidate root names until a unique
    one is found.
    """

    existing_roots = {extract_root(name) for name in left_names}

    right_root_order: list[str] = []
    right_roots: set[str] = set()
    for name in right_names:
        root = extract_root(name)
        if root not in right_roots:
            right_roots.add(root)
            right_root_order.append(root)

    used_roots = set(existing_roots)
    root_mapping: dict[str, str] = {}

    for root in right_root_order:
        if root not in used_roots:
            root_mapping[root] = root
            used_roots.add(root)
            continue

        suffix = 0
        while True:
            base = prefix if root in prefix else f"{prefix}{root}"
            candidate_root = base if suffix == 0 else f"{base}_{suffix}"
            if candidate_root not in used_roots and candidate_root not in right_roots:
                root_mapping[root] = candidate_root
                used_roots.add(candidate_root)
                break
            suffix += 1

    return root_mapping


class SignalResolvingTypeError(SignalResolvingError):
    def __init__(self, method: str, field: Any, supported_types: str = "`str` type"):
        self._method = method
        if isinstance(field, str):
            # Restoring from pickle; field is the pre-computed message
            msg = field
        else:
            msg = (
                f"{method} supports only {supported_types}"
                f" while '{field!r}' has type '{type(field).__name__}'"
            )
        super().__init__(None, msg)

    def __reduce__(self) -> tuple[type, tuple]:
        return self.__class__, (self._method, self._msg)


class SignalRemoveError(SignalSchemaError):
    def __init__(self, path: list[str] | None, msg: str):
        self._path = path
        self._msg = msg
        name = " '" + ".".join(path) + "'" if path else ""
        super().__init__(f"cannot remove signal name{name}: {msg}")

    def __reduce__(self):
        return self.__class__, (self._path, self._msg)


class CustomType(BaseModel):
    schema_version: int = Field(ge=1, le=2, strict=True)
    name: str
    fields: dict[str, str]
    bases: list[tuple[str, str, str | None]]
    hidden_fields: list[str] | None = None
    partial_fingerprint: str | None = None

    @classmethod
    def deserialize(cls, data: dict[str, Any], type_name: str) -> "CustomType":
        version = data.get("schema_version", 1)

        if version == 1:
            data = {
                "schema_version": 1,
                "name": type_name,
                "fields": data,
                "bases": [],
                "hidden_fields": [],
                "partial_fingerprint": None,
            }

        return cls(**data)


def create_feature_model(
    name: str,
    fields: Mapping[str, Any],
    base: type | None = None,
    *,
    partial_fingerprint: str | None = None,
    hidden_fields: list[str] | None = None,
    module: str | None = None,
) -> type[BaseModel]:
    """
    Build and register a dynamic feature model so it can be resolved later by name.

    Used when the original definition is not available (e.g., Studio restores or
    cross-process dataset loads) and when deriving partial models in
    ``SignalSchema.to_partial``.

    Args:
        name: Logical model name. If it includes a version suffix like ``@v1``, the
            version is parsed into ``_version``.
        fields: Mapping of field definitions for the model body.
        base: Base class for the generated model (defaults to ``DataModel``).
        partial_fingerprint: If set, store ``_partial_fingerprint`` metadata.
        hidden_fields: If set, store ``_hidden_fields`` metadata.
        module: Original model module recorded in the saved schema.

    Notes:
        - The generated Python class name is versioned (e.g. ``MyType_v1``) to avoid
          collisions when multiple versions are loaded in one process.
        - ``_modelstore_base_name`` preserves the original/logical name (e.g.
          ``MyType``), and ``ModelStore.register()`` stores the model under both the
          logical name and the runtime class name for robust lookups.
    """
    base_name, parsed_version = ModelStore.parse_name_version(name)
    class_name = f"{base_name}_v{parsed_version}" if parsed_version > 0 else base_name
    model_name = class_name.replace("@", "_")
    # Generated models replay stored schemas; skip the strict-Optional validators.
    with skip_optional_promotion():
        model = create_model(
            model_name,
            __base__=base or DataModel,  # type: ignore[call-overload]
            **{
                field_name: anno if isinstance(anno, tuple) else (anno, None)
                for field_name, anno in fields.items()
            },  # type: ignore[arg-type]
        )

    model._version = parsed_version  # type: ignore[attr-defined]
    model._modelstore_base_name = base_name  # type: ignore[attr-defined]
    if partial_fingerprint is not None:
        model._partial_fingerprint = partial_fingerprint  # type: ignore[attr-defined]
    if hidden_fields is not None:
        model._hidden_fields = hidden_fields  # type: ignore[attr-defined]
    if module is not None:
        model._modelstore_module = module  # type: ignore[attr-defined]

    ModelStore.register(model)

    return model


# Values a plain output column takes as they are: a result of them is its own row.
_PLAIN_VALUE_TYPES = frozenset({str, int, float, bool, bytes, datetime, type(None)})


class SignalReader(NamedTuple):
    """How one signal is read: its annotation, its tagged-union layout or model when
    it has one, and the db columns feeding it, in order."""

    anno: DataType
    layout: "UnionLayout | None"
    model: "type[BaseModel] | None"
    columns: list[str]


class Tag(NamedTuple):
    """A ``_type_tag`` a value depends on: the union or Optional model ``node`` (DB
    name) and dotted ``path``, its tag ``column``, and the ``arm`` holding the value
    (None: any value)."""

    node: str
    path: str
    column: str
    arm: str | None
    layout: "UnionLayout"


def tag_holds(tag: Any, arm: str | None) -> Any:
    """SQL: the tag column ``tag`` is set, and names ``arm`` when one is given."""
    return tag.is_not(None) if arm is None else and_(tag.is_not(None), tag == arm)


# Whether a key node holds a value: its ``(tag, arm)`` discriminator is set (arm
# None) or names ``arm``; None when the node always holds one.
KeyPresence = tuple[str, str | None] | None


def _model_reader(build_model: Callable[[type[BaseModel], dict], Any]) -> ModelReader:
    """Reader that turns a model's flat columns into an instance."""

    def read_model(fr: type[BaseModel], row: Sequence[Any], pos: int):
        values, pos = unflatten_to_json_pos(fr, row, pos, build_model)
        return build_model(fr, values), pos

    return read_model


@dataclass
class SignalSchema:
    values: dict[str, DataType]
    tree: dict[str, Any]
    setup_func: dict[str, Callable]
    setup_values: dict[str, Any] | None

    def __init__(
        self,
        values: dict[str, DataType],
        setup: dict[str, Callable] | None = None,
    ):
        self.values = values
        self.tree = self._build_tree(values)

        self.setup_func = setup or {}
        self.setup_values = None
        for key, func in self.setup_func.items():
            if not callable(func):
                raise SetupError(key, "value must be function or callable class")

    def _init_setup_values(self) -> None:
        if self.setup_values is not None:
            return

        res = {}
        for key, func in self.setup_func.items():
            try:
                res[key] = func()
            except Exception as ex:
                raise SetupError(key, f"error when call function: '{ex}'") from ex
        self.setup_values = res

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

    @staticmethod
    def _get_bases(fr: type) -> list[tuple[str, str, str | None]]:
        bases: list[tuple[str, str, str | None]] = []
        for base in fr.__mro__:
            model_store_name = (
                ModelStore.get_name(base) if issubclass(base, DataModel) else None
            )
            base_name = ModelStore._base_name(base)
            bases.append((base_name, ModelStore.get_module(base), model_store_name))
        return bases

    @staticmethod
    def _serialize_custom_model(
        version_name: str, fr: type[BaseModel], custom_types: dict[str, Any]
    ) -> str:
        """This serializes any custom type information to the provided custom_types
        dict, and returns the name of the type serialized."""
        if version_name in custom_types:
            # This type is already stored in custom_types.
            return version_name
        fields = {}

        for field_name, info in fr.model_fields.items():
            field_type = info.annotation
            # All fields should be typed.
            assert field_type
            fields[field_name] = SignalSchema._serialize_type(field_type, custom_types)

        bases = SignalSchema._get_bases(fr)

        ct = CustomType(
            schema_version=2,
            name=version_name,
            fields=fields,
            bases=bases,
            hidden_fields=getattr(fr, "_hidden_fields", []),
            partial_fingerprint=getattr(fr, "_partial_fingerprint", None),
        )
        custom_types[version_name] = ct.model_dump(exclude_none=True)

        return version_name

    @staticmethod
    def _serialize_type(fr: Any, custom_types: dict[str, Any]) -> str:
        """Serialize a given type to a string, including automatic ModelStore
        registration, and save this type and subtypes to custom_types as well."""
        subtypes: list[Any] = []
        type_name = SignalSchema._type_to_str(fr, subtypes)
        # Iterate over all subtypes (includes the input type).
        for st in subtypes:
            if st is None or not ModelStore.is_pydantic(st):
                continue
            # Register and save feature types.
            st_version_name = ModelStore.get_name(st)
            if st is fr:
                # If the main type is Pydantic, then use the ModelStore version name.
                type_name = st_version_name
            # Save this type to custom_types.
            SignalSchema._serialize_custom_model(st_version_name, st, custom_types)
        return type_name

    def serialize(self) -> dict[str, Any]:
        signals: dict[str, Any] = {}
        custom_types: dict[str, Any] = {}
        for name, fr_type in self.values.items():
            signals[name] = self._serialize_type(fr_type, custom_types)
        if custom_types:
            signals["_custom_types"] = custom_types
        return signals

    def hash(self) -> str:
        """Create SHA hash of this schema"""
        json_str = json.dumps(self.serialize(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(json_str.encode("utf-8")).hexdigest()

    @staticmethod
    def _split_subtypes(type_name: str) -> list[str]:
        """This splits a list of subtypes, including proper square bracket handling."""
        start = 0
        depth = 0
        subtypes = []
        for i, c in enumerate(type_name):
            if c == "[":
                depth += 1
            elif c == "]":
                if depth == 0:
                    raise ValueError(
                        "Extra closing square bracket when parsing subtype list"
                    )
                depth -= 1
            elif c == "," and depth == 0:
                subtypes.append(type_name[start:i].strip())
                start = i + 1
        if depth > 0:
            raise ValueError("Unclosed square bracket when parsing subtype list")
        subtypes.append(type_name[start:].strip())
        return subtypes

    @staticmethod
    def _deserialize_custom_type(
        type_name: str, custom_types: dict[str, Any]
    ) -> type | None:
        """Given a type name like MyType@v1 gets a type from ModelStore or recreates
        it based on the information from the custom types dict that includes fields and
        bases."""
        model_name, target_version = ModelStore.parse_name_version(type_name)

        if type_name in custom_types:
            try:
                ct = CustomType.deserialize(custom_types[type_name], type_name)
            except ValidationError as exc:
                raise SignalSchemaError(
                    f"cannot deserialize custom type '{type_name}': {exc}"
                ) from exc

            module = ct.bases[0][1] if ct.bases else None
            if (
                fr := ModelStore.get(
                    model_name, target_version, module=module, autoload=bool(ct.bases)
                )
            ) and (
                ct.bases
                or ModelStore.get_module(fr) != BUILTIN_MODELS.get(model_name)
                or fr.model_fields.keys() == ct.fields.keys()
            ):
                return fr

            fields = {
                field_name: SignalSchema._resolve_type(field_type_str, custom_types)
                for field_name, field_type_str in ct.fields.items()
            }

            base_model = None
            for _, base_module, model_store_name in ct.bases[1:]:
                if model_store_name:
                    base_model_name, base_version = ModelStore.parse_name_version(
                        model_store_name
                    )
                    base_model = ModelStore.get(
                        base_model_name, base_version, module=base_module
                    )
                    if base_model:
                        break

            return create_feature_model(
                type_name,
                fields,
                base=base_model,
                hidden_fields=ct.hidden_fields,
                partial_fingerprint=ct.partial_fingerprint,
                module=module,
            )
        return ModelStore.get(model_name, target_version)

    @staticmethod
    def _resolve_type(  # noqa: PLR0911
        type_name: str, custom_types: dict[str, Any]
    ) -> object | None:
        """Convert a string-based type back into a python type."""
        type_name = type_name.strip()
        if not type_name:
            raise ValueError("Type cannot be empty")
        if type_name == "NoneType":
            return None

        bracket_idx = type_name.find("[")
        subtypes: tuple[object | types.EllipsisType | None, ...] | None = None
        if bracket_idx > -1:
            if bracket_idx == 0:
                raise ValueError("Type cannot start with '['")
            close_bracket_idx = type_name.rfind("]")
            if close_bracket_idx == -1:
                raise ValueError("Unclosed square bracket when parsing type")
            if close_bracket_idx < bracket_idx:
                raise ValueError("Square brackets are out of order when parsing type")
            if close_bracket_idx == bracket_idx + 1:
                raise ValueError("Empty square brackets when parsing type")
            subtype_names = SignalSchema._split_subtypes(
                type_name[bracket_idx + 1 : close_bracket_idx]
            )
            # Types like Union require the parameters to be a tuple of types.
            subtypes = tuple(
                Ellipsis
                if st == "..."
                else SignalSchema._resolve_type(st, custom_types)
                for st in subtype_names
            )
            type_name = type_name[:bracket_idx].strip()

        fr = NAMES_TO_TYPES.get(type_name)
        if fr:
            if subtypes:
                if len(subtypes) == 1:
                    # Types like Optional require there to be only one argument.
                    return fr[subtypes[0]]  # type: ignore[index]
                if fr is tuple:
                    # Handle variadic tuples with ellipsis (tuple[T, ...])
                    if len(subtypes) == 2 and subtypes[1] is Ellipsis:
                        return fr[subtypes[0], ...]  # type: ignore[index]
                    return fr[subtypes]  # type: ignore[index]
                # Other types like Union require the parameters to be a tuple of types.
                return fr[subtypes]  # type: ignore[index]
            return fr  # type: ignore[return-value]

        fr = SignalSchema._deserialize_custom_type(type_name, custom_types)
        if fr:
            return fr

        # This can occur if a third-party or custom type is used, which is not available
        # when deserializing.
        warnings.warn(
            f"Could not resolve type: '{type_name}'.",
            SignalSchemaWarning,
            stacklevel=2,
        )
        return Any  # type: ignore[return-value]

    @staticmethod
    def deserialize(schema: dict[str, Any]) -> "SignalSchema":
        if not isinstance(schema, dict):
            raise SignalSchemaError(f"cannot deserialize signal schema: {schema}")

        signals: dict[str, DataType] = {}
        custom_types: dict[str, Any] = schema.get("_custom_types", {})
        for signal, type_name in schema.items():
            if signal == "_custom_types":
                # This entry is used as a lookup for custom types,
                # and is not an actual field.
                continue
            if not isinstance(type_name, str):
                raise SignalSchemaError(
                    f"cannot deserialize '{type_name}': "
                    "serialized types must be a string"
                )
            try:
                fr = SignalSchema._resolve_type(type_name, custom_types)
                unresolved = fr is Any or (
                    get_origin(fr) in (Union, types.UnionType)
                    and any(a is Any for a in get_args(fr))
                )
                if unresolved:
                    # Skip if the type is not found, so all data can be displayed.
                    warnings.warn(
                        f"In signal '{signal}': "
                        f"unknown type '{type_name}'."
                        f" Try to add it with `ModelStore.register({type_name})`.",
                        SignalSchemaWarning,
                        stacklevel=2,
                    )
                    continue
            except ValueError as err:
                raise SignalSchemaError(
                    f"cannot deserialize '{signal}': {err}"
                ) from err
            signals[signal] = fr  # type: ignore[assignment]

        return SignalSchema(signals)

    @staticmethod
    def get_flatten_hidden_fields(schema: dict):
        custom_types = schema.get("_custom_types", {})
        if not custom_types:
            return []

        hidden_by_types = {
            name: schema.get("hidden_fields", [])
            for name, schema in custom_types.items()
        }

        hidden_fields = []

        def traverse(prefix, schema_info):
            for field, field_type in schema_info.items():
                if field == "_custom_types":
                    continue

                if field_type in custom_types:
                    hidden_fields.extend(
                        f"{prefix}{field}__{f}" for f in hidden_by_types[field_type]
                    )
                    traverse(
                        prefix + field + "__",
                        custom_types[field_type].get("fields", {}),
                    )

        traverse("", schema)

        return hidden_fields

    def to_udf_spec(self) -> dict[str, type[SQLType] | SQLType]:
        res = {}
        for path, type_, has_subtree, _ in self.get_flat_tree():
            if path[0] in self.setup_func:
                continue
            if not has_subtree:
                db_name = DEFAULT_DELIMITER.join(path)
                res[db_name] = self._db_leaf_sql_type(path, type_)
        return res

    @cached_property
    def _signal_plan(self) -> dict[str, SignalReader]:
        """Each signal's reader, worked out once per schema instead of on every row."""
        plan: dict[str, SignalReader] = {}
        for name, anno in self.values.items():
            layout = union_layout(anno)
            inner, _ = unwrap_optional(anno)
            plan[name] = SignalReader(
                anno=anno,
                layout=layout,
                model=None if layout is not None else ModelStore.to_pydantic(inner),
                columns=(
                    []
                    if name in self.setup_func
                    else [
                        DEFAULT_DELIMITER.join(path)
                        for path in iter_field_columns(anno, tuple(name.split(".")))
                    ]
                ),
            )
        return plan

    @staticmethod
    def _read_signal(
        reader: "SignalReader",
        row: Sequence[Any],
        pos: int,
        read_model: ModelReader,
        convert_scalar: Callable[[DataType, Any], Any] | None = None,
    ) -> tuple[Any, int]:
        """Read one top-level signal value at ``pos``. A tagged union (including
        ``Optional[Model]``) hydrates only its active arm; ``convert_scalar`` (if
        given) post-processes a plain scalar leaf."""
        if reader.layout is not None:
            return read_union(reader.layout, row, pos, read_model)
        if reader.model is not None:
            return read_model(reader.model, row, pos)
        value = row[pos]
        if convert_scalar is not None:
            value = convert_scalar(reader.anno, value)
        return value, pos + 1

    def row_reader(self, columns: Sequence[str]) -> Callable[[Any], list[Any]]:
        """A function reading the signals' values from a db row of `columns`,
        compiled once. Setup signals take their setup values."""
        positions = {name: i for i, name in enumerate(columns)}

        def build_model(fr: type[BaseModel], j: dict) -> Any:
            try:
                return fr(**j)
            except ValidationError as e:
                if self._all_values_none(j):
                    logger.debug("Failed to create input for %s: %s", fr, e)
                    return None
                raise

        read_model = _model_reader(build_model)
        convert = self._convert_feature_value
        plan = []
        for name, reader in self._signal_plan.items():
            keys = [positions[c] for c in reader.columns]
            getter = itemgetter(*keys) if keys else None
            needs_convert = self._row_conversion_required[name]
            plan.append((name, reader, getter, len(keys), needs_convert))

        def read(row: Any) -> list[Any]:
            self._init_setup_values()
            setup = self.setup_values
            objs = []
            for name, reader, getter, size, needs_convert in plan:
                if setup and name in setup:
                    objs.append(setup[name])
                    continue
                values = getter(row) if getter is not None else ()
                if size == 1:
                    values = (values,)
                obj, _ = self._read_signal(
                    reader, values, 0, read_model, convert if needs_convert else None
                )
                objs.append(obj)
            return objs

        return read

    def read_columns(self) -> list[str]:
        """The db columns the signals are read from; setup signals read none."""
        return [c for reader in self._signal_plan.values() for c in reader.columns]

    def plain_columns(self) -> list[str] | None:
        """The db columns of signals that read back as the values they hold: no
        models, unions, conversions or setup values. None when any signal needs
        more."""
        if self.setup_func or any(self._row_conversion_required.values()):
            return None
        readers = self._signal_plan.values()
        if any(r.layout is not None or r.model is not None for r in readers):
            return None
        return self.read_columns()

    def plain_output(self) -> bool:
        """True if no signal is a model or a union: a UDF result is then its
        flat leaf values as they are."""
        return not any(
            union_layout(a) is not None or classify_field(a).is_model
            for a in self.values.values()
        )

    def row_flattener(self) -> Callable[[Any], tuple]:
        """A function turning one result of a UDF with this output schema (a
        value, a tuple of values, or a model) into its flat leaf values in db
        column order, compiled once. A result may hold fewer values than
        declared (the arrow reader omits trailing signals), not more."""
        annos = list(self.values.values())
        names = list(self.values)
        size = len(annos)
        plain = self.plain_output()
        is_plain = _PLAIN_VALUE_TYPES.__contains__

        def obj_values(obj: Any) -> Sequence[Any]:
            return flatten(obj) if isinstance(obj, BaseModel) else [obj]

        def flatten_row(result: Any) -> tuple:
            if plain:
                if size == 1 and is_plain(type(result)):
                    return (result,)
                if (
                    type(result) is tuple
                    and len(result) == size
                    and all(map(is_plain, map(type, result)))
                ):
                    return result
            if size > 1 and not isinstance(result, BaseModel):
                if len(result) > size:
                    raise ValueError(
                        f"UDF returned {len(result)} values but {size} are "
                        "declared in output"
                    )
                flat: list[Any] = []
                for i, (obj, anno) in enumerate(zip(result, annos, strict=False)):
                    # names[i:] are the signals a cover model at this position holds
                    if union_value_match(obj, anno, names[i:]):
                        flat.extend(flatten_value(obj, anno))
                    else:
                        flat.extend(obj_values(obj))
                return tuple(flat)
            if isinstance(result, tuple):
                return result
            if size == 1:
                return flatten_value(result, annos[0])
            return tuple(obj_values(result))

        return flatten_row

    def set_file_streams(
        self,
        objs: Sequence[Any],
        catalog: "Catalog",
        cache: bool = False,
        download_cb: Callback = DEFAULT_CALLBACK,
    ) -> None:
        """Give every `File` reachable from `objs` the stream it needs to read."""
        for obj, name in zip(objs, self.values, strict=True):
            if name not in self._file_stream_params:
                continue
            annotation = self._file_stream_params[name]
            # An untyped param is only inspected when it is a model or a file, so
            # arbitrary (or cyclic) setup containers are never walked.
            if annotation is None and not isinstance(obj, BaseModel):
                continue
            self._set_file_stream(obj, catalog, cache, download_cb, annotation)

    @cached_property
    def _file_stream_params(self) -> dict[str, DataType | None]:
        """Params that may carry a `File`, mapped to the annotation to traverse.

        Params that cannot carry one are absent. A value of `None` means the
        annotation says nothing useful: setup params are typed `str` as a
        placeholder, so their value has to be inspected at runtime instead.
        """
        return {
            name: None if name in self.setup_func else annotation
            for name, annotation in self.values.items()
            if name in self.setup_func
            or self._annotation_contains_type(annotation, File)
        }

    @cached_property
    def _row_conversion_required(self) -> dict[str, bool]:
        return {
            name: self._requires_row_conversion(annotation)
            for name, annotation in self.values.items()
        }

    @classmethod
    def _requires_row_conversion(cls, annotation: DataType) -> bool:
        if ModelStore.is_pydantic(annotation):
            return True

        if get_origin(annotation) in (Union, types.UnionType):
            inner, has_none = unwrap_optional(annotation)
            return has_none and cls._requires_row_conversion(inner)
        parts = annotation_parts(annotation)
        if is_mapping_annotation(annotation):
            return len(parts) == 2 and (
                key_needs_json_decode(parts[0])
                or cls._requires_row_conversion(parts[1])
            )
        if is_sequence_annotation(annotation):
            # a declared tuple always needs rebuilding: the DB hands back a list
            if is_tuple_annotation(annotation):
                return bool(parts)
            return any(cls._requires_row_conversion(part) for part in parts)
        return False

    @staticmethod
    def _annotation_contains_type(annotation: Any, target: type) -> bool:
        """Whether a value declared as `annotation` could contain a `target`."""

        def contains(current: Any, seen: set[type]) -> bool:
            if isclass(current) and issubclass(current, target):
                return True

            if parts := annotation_parts(current):
                return any(contains(part, seen) for part in parts)

            model = ModelStore.to_pydantic(current)
            if model is None or model in seen:
                return False
            seen.add(model)
            return any(
                contains(field.annotation, seen)
                for field in model.model_fields.values()
                if field.annotation is not None
            )

        return contains(annotation, set())

    @staticmethod
    def _file_bearing_fields(model: type[BaseModel]) -> tuple[str, ...]:
        """Names of the fields of `model` that could contain a `File`.

        Names only, never annotations: a recursive model's annotation refers back
        to the model, which would pin the weak key and keep the class alive.
        """
        try:
            return _FILE_BEARING_FIELDS[model]
        except KeyError:
            pass
        fields = tuple(
            name
            for name, finfo in model.model_fields.items()
            if finfo.annotation is not None
            and SignalSchema._annotation_contains_type(finfo.annotation, File)
        )
        # An incomplete model may still have unresolved forward refs, so the answer
        # can change once `model_rebuild()` runs; don't freeze it.
        if getattr(model, "__pydantic_complete__", True):
            _FILE_BEARING_FIELDS[model] = fields
        return fields

    @staticmethod
    def _all_values_none(value: Any) -> bool:
        if isinstance(value, dict):
            return all(SignalSchema._all_values_none(v) for v in value.values())
        if isinstance(value, (list, tuple, set)):
            return all(SignalSchema._all_values_none(v) for v in value)
        if isinstance(value, float):
            # NaN is used to represent NULL and NaN float values in datachain
            # Since SQLite does not have a separate NULL type, we need to check for NaN
            return math.isnan(value) or value is None
        if isinstance(value, (str, bytes)):
            # a NULL list/dict leaf degrades to '' on ClickHouse; treat it as absent
            return len(value) == 0
        return value is None

    def get_file_signal(self) -> str | None:
        for signal_name, signal_type in self.values.items():
            if union_layout(signal_type) is not None:
                continue  # a union has no single file column to export from
            if (fr := ModelStore.to_pydantic(signal_type)) is not None and issubclass(
                fr, File
            ):
                return signal_name
        return None

    def slice(
        self,
        params: dict[str, DataType | Any],
        setup: dict[str, Callable] | None = None,
        is_batch: bool = False,
    ) -> "SignalSchema":
        """
        Returns new schema that combines current schema and setup signals.
        """
        setup_params = setup.keys() if setup else []
        schema: dict[str, DataType] = {}

        for param, param_type in params.items():
            # This is special case for setup params, they are always treated as strings
            if param in setup_params:
                schema[param] = str
                continue

            schema_type = self._find_in_tree(param.split("."))

            if param_type is Any:
                schema[param] = schema_type
                continue

            param_origin = get_origin(param_type)

            # Strip a trailing None arm (Optional) from both sides, but keep a
            # multi-arm Union intact — collapsing it to one arm would make the UDF
            # input expect a single column instead of the union's tag + arm slots.
            schema_inner, schema_opt = unwrap_optional(schema_type)
            if schema_opt:
                # A model keeps Optional so an absent one reaches the UDF as None.
                if not ModelStore.is_pydantic(schema_inner):
                    schema_type = schema_inner
                param_inner, param_opt = unwrap_optional(param_type)
                if param_opt:
                    param_type = param_inner

            if is_batch:
                if param_type is list:
                    schema[param] = schema_type
                    continue

                if param_origin is not list:
                    raise SignalResolvingError(
                        param.split("."), "is not a list; annotate it as list[T]"
                    )

                param_type = get_args(param_type)[0]
                if param_type is Any:
                    schema[param] = schema_type
                    continue
                if schema_opt:
                    param_type = unwrap_optional(param_type)[0]

            if param_type == schema_inner or (
                isclass(param_type)
                and isclass(schema_inner)
                and issubclass(param_type, File)
                and issubclass(schema_inner, File)
            ):
                schema[param] = schema_type
                continue

            raise SignalResolvingError(
                param.split("."),
                f"types mismatch: {param_type} != {schema_inner}",
            )

        return SignalSchema(schema, setup)

    def _convert_feature_value(
        self,
        annotation: DataType,
        value: Any,
    ) -> Any:
        """Convert raw DB value into declared annotation if needed."""
        if value is None:
            return None

        result = value
        origin = get_origin(annotation)

        if origin in (Union, types.UnionType):
            inner, has_none = unwrap_optional(annotation)
            # a None-free or multi-arm Union isn't converted to a single type
            if not has_none or get_origin(inner) in (Union, types.UnionType):
                return result
            annotation = inner
            origin = get_origin(annotation)

        if ModelStore.is_pydantic(annotation):
            if isinstance(value, annotation):
                obj = value
            elif isinstance(value, Mapping):
                obj = annotation(**value)
            else:
                return result
            result = obj
        elif is_sequence_annotation(annotation):
            parts = annotation_parts(annotation)
            if parts and isinstance(value, (list, tuple)):
                # `tuple[A, B]` is positional; every other collection is uniform
                positional = is_tuple_annotation(annotation) and len(parts) > 1
                converted = (
                    list(value)
                    if not positional and not self._requires_row_conversion(parts[0])
                    else [
                        self._convert_feature_value(
                            parts[i] if positional and i < len(parts) else parts[0],
                            item,
                        )
                        if item is not None
                        else None
                        for i, item in enumerate(value)
                    ]
                )
                # the DB hands back a list; a declared tuple must arrive as one
                result = (
                    tuple(converted) if is_tuple_annotation(annotation) else converted
                )
        elif is_mapping_annotation(annotation):
            parts = annotation_parts(annotation)
            if len(parts) == 2 and isinstance(value, Mapping):
                key_type, val_type = parts
                decode_keys = key_needs_json_decode(key_type)
                result = {}
                for key, val in value.items():
                    converted_key = key
                    if decode_keys:
                        try:
                            converted_key = self._convert_feature_value(
                                key_type, json.loads(key)
                            )
                        except ValueError:
                            # Declared type and stored key disagree; keep the raw key
                            # rather than failing the whole row.
                            converted_key = key
                    converted_val = (
                        self._convert_feature_value(val_type, val)
                        if val_type is not Any
                        else val
                    )
                    result[converted_key] = converted_val

        return result

    @staticmethod
    def _set_file_stream(
        obj: Any,
        catalog: "Catalog",
        cache: bool = False,
        download_cb: Callback = DEFAULT_CALLBACK,
        annotation: Any = None,
        _seen: set[int] | None = None,
    ) -> None:
        seen = _seen if _seen is not None else set()
        if id(obj) in seen:
            return
        seen.add(id(obj))

        if isinstance(obj, File):
            obj._set_stream(catalog, caching_enabled=cache, download_cb=download_cb)

        if isinstance(obj, BaseModel):
            model_fields = type(obj).model_fields
            for field in SignalSchema._file_bearing_fields(type(obj)):
                SignalSchema._set_file_stream(
                    getattr(obj, field),
                    catalog,
                    cache,
                    download_cb,
                    model_fields[field].annotation,
                    seen,
                )
        elif isinstance(obj, Mapping):
            parts = annotation_parts(annotation) if annotation is not None else ()
            key_annotation = parts[0] if len(parts) == 2 else None
            value_annotation = parts[1] if len(parts) == 2 else None
            for key, value in obj.items():
                # Keys can be models too, when they are hashable.
                SignalSchema._set_file_stream(
                    key, catalog, cache, download_cb, key_annotation, seen
                )
                SignalSchema._set_file_stream(
                    value, catalog, cache, download_cb, value_annotation, seen
                )
        elif isinstance(obj, (set, Sequence)) and not isinstance(obj, (str, bytes)):
            # abc.Sequence so that a declared Sequence[File] backed by deque or
            # UserList is walked, not only the built-in list/tuple
            parts = annotation_parts(annotation) if annotation is not None else ()
            item_annotation = parts[0] if parts else None
            for value in obj:
                SignalSchema._set_file_stream(
                    value, catalog, cache, download_cb, item_annotation, seen
                )

    def _lookup_node(self, path: tuple[str, ...]) -> tuple[DataType, bool] | None:
        curr_tree: dict[str, Any] | None = self.tree
        curr_type: DataType | None = None
        for part in path:
            if curr_tree is None or (node := curr_tree.get(part)) is None:
                return None
            curr_type, curr_tree = node
        return (curr_type, curr_tree is not None) if curr_type is not None else None

    def get_column_type(self, col_name: str, with_subtree: bool = False) -> DataType:
        """
        Returns column type by column name.

        If `with_subtree` is True, then it will return the type of the column
        even if it has a subtree (e.g. model with nested fields), otherwise it will
        return the type of the column (standard type field, not the model).

        If column is not found, raises `SignalResolvingError`.
        """
        if col_name in self.tree:
            found: list[tuple[str, ...]] = [(col_name,)]
        else:
            delim = "." if "." in col_name else DEFAULT_DELIMITER
            found = self._full_paths(col_name, delim)
            if len(found) > 1:
                names = ", ".join(".".join(p) for p in found)
                raise SignalResolvingError(
                    [col_name], f"is ambiguous across union arms: {names}"
                )
        if found and (node := self._lookup_node(found[0])) is not None:
            _type, has_subtree = node
            if with_subtree or not has_subtree:
                return _type
        if (err := self.multiarm_root_error(col_name)) is not None:
            raise err
        raise SignalResolvingError([col_name], "is not found")

    def is_nullable_column(self, db_col: str, anno: DataType) -> bool:
        """Whether a scalar leaf stores real NULL (``dc_nullable``) instead of the
        type default: its base type is in ``NULLABLE_SCALARS`` and it is either an
        ``Optional[scalar]`` or sits under an ``Optional[DataModel]`` ancestor."""
        inner, is_optional = unwrap_optional(anno)
        if inner not in NULLABLE_SCALARS:
            return False
        return is_optional or self.enclosing_type_tag(db_col) is not None

    def _db_leaf_sql_type(self, path: list[str], anno: DataType) -> Any:
        """SQL type for a leaf at ``path``, marked ``dc_nullable`` per
        ``is_nullable_column`` so the backend stores real NULL, not the type
        default."""
        sql_type = python_to_sql(anno)
        if self.is_nullable_column(DEFAULT_DELIMITER.join(path), anno):
            sql_type = SQLType.as_nullable(sql_type)
        return sql_type

    def db_signals(
        self,
        name: str | None = None,
        as_columns=False,
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[str] | list[Column]:
        """
        Returns DB columns as strings or Column objects with proper types
        Optionally, it can filter results by specific object, returning only his signals
        """

        prefix: tuple[str, ...] | None = None
        if name:
            if name in self.tree:
                prefix = tuple(name.split("."))
            else:
                delim = "." if "." in name else DEFAULT_DELIMITER
                if (full := self.resolve_arm_path(name, _delim=delim)) is None:
                    return []
                prefix = tuple(full.split("."))

        return [  # type: ignore[return-value]
            DEFAULT_DELIMITER.join(path)
            if not as_columns
            else Column(
                DEFAULT_DELIMITER.join(path), self._db_leaf_sql_type(path, _type)
            )
            for path, _type, has_subtree, _ in self.get_flat_tree(
                include_hidden=include_hidden, include_sentinels=include_sentinels
            )
            if not has_subtree
            and (prefix is None or tuple(path[: len(prefix)]) == prefix)
        ]

    def user_signals(
        self,
        *,
        include_hidden: bool = True,
        include_sys: bool = False,
    ) -> list[str]:
        return [
            ".".join(path)
            for path, _, has_subtree, _ in self.get_flat_tree(
                include_hidden=include_hidden,
                include_sys=include_sys,
                include_sentinels=False,
            )
            if not has_subtree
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

    def resolve(self, *names: str) -> "SignalSchema":
        schema = {}
        for field in names:
            if not isinstance(field, str):
                raise SignalResolvingTypeError("select()", field)
            # readable arm path (block.name) -> arm-qualified (block.Text.name)
            field = self.resolve_arm_path(field) or field
            schema[field] = self._find_in_tree(field.split("."))

        return SignalSchema(schema)

    def _find_in_tree(self, path: list[str]) -> DataType:
        if val := self.tree.get(".".join(path)):
            # If the path is a single string, we can directly access it
            # without traversing the tree.
            return val[0]

        curr_tree = self.tree
        curr_type = None
        i = 0
        while curr_tree is not None and i < len(path):
            if val := curr_tree.get(path[i]):
                curr_type, curr_tree = val
            else:
                curr_type = None
                break
            i += 1

        if curr_type is None or i < len(path):
            # If we reached the end of the path and didn't find a type,
            # or if we didn't traverse the entire path, raise an error.
            if (err := self.multiarm_root_error(".".join(path))) is not None:
                raise err
            raise SignalResolvingError(path, "is not found")

        return curr_type

    @cached_property
    def _tag_index(
        self,
    ) -> tuple[dict[str, tuple[Tag, ...]], dict[str, tuple[Tag, ...]]]:
        """Partition tagged entries into (leaf DB cols, dotted subtree nodes)."""
        roots: dict[tuple[str, ...], Tag] = {}
        leaves: dict[str, tuple[Tag, ...]] = {}
        nodes: dict[str, tuple[Tag, ...]] = {}
        for path, type_, has_subtree, _ in self.get_flat_tree():
            key = tuple(path)
            db = DEFAULT_DELIMITER.join(key)
            found: list[Tag] = []
            if roots:
                for i in range(1, len(key)):
                    if (tag := roots.get(key[:i])) is not None:
                        if tag.layout.use_slots and path[i] != TYPE_TAG_FIELD:
                            tag = tag._replace(arm=path[i])
                        found.append(tag)
            if has_subtree and (layout := union_layout(type_)) is not None:
                tag = Tag(
                    node=db,
                    path=".".join(key),
                    column=f"{db}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}",
                    arm=None,
                    layout=layout,
                )
                roots[key] = tag
                found.append(tag)
            if found:
                if has_subtree:
                    nodes[".".join(key)] = tuple(found)
                else:
                    leaves[db] = tuple(found)
        return leaves, nodes

    def _node_path(self, name: str) -> str | None:
        """Canonical dotted subtree path for ``name`` if it names a tagged node."""
        _, nodes = self._tag_index
        if not nodes:
            return None
        if name in self.tree:
            return name if name in nodes else None
        if name in nodes:
            return name
        delim = "." if "." in name else DEFAULT_DELIMITER
        found = self._full_paths(name, delim)
        if len(found) == 1:
            dotted = ".".join(found[0])
            if dotted in nodes:
                return dotted
        return None

    def to_signal_name(self, name: str) -> str:
        """Restore a user-facing dotted signal path from a DB or Column name."""
        if name in self.tree or "." in name:
            return name
        found = self._full_paths(name, DEFAULT_DELIMITER)
        if len(found) == 1:
            return ".".join(found[0])
        return name.replace(DEFAULT_DELIMITER, ".")

    def path_tuple(self, name: str) -> tuple[str, ...]:
        """Canonical tree-path tuple for ``name`` (or dotted segments if absent)."""
        if name in self.tree:
            return tuple(name.split("."))
        delim = "." if "." in name else DEFAULT_DELIMITER
        found = self._full_paths(name, delim)
        if len(found) == 1:
            return tuple(part for seg in found[0] for part in seg.split("."))
        return tuple(name.split("."))

    def tags(self, db_col: str) -> tuple[Tag, ...]:
        """The tags a row needs set to hold leaf ``db_col``, outermost first."""
        return self._tag_index[0].get(db_col, ())

    def own_tag(self, path: str) -> Tag | None:
        """This node's own Tag if ``path`` is itself a union or Optional model."""
        if (dotted := self._node_path(path)) is None:
            return None
        tags = self._tag_index[1][dotted]
        return tags[-1] if tags[-1].path == dotted else None

    def present(self, path: str, table: Any = None) -> Any:
        """SQL: the row's tags hold ``path``; a NULL optional scalar has no tag, so it
        counts. ``table`` is the table or subquery to test, if not the dataset's."""
        if (dotted := self._node_path(path)) is not None:
            tags = self._tag_index[1][dotted]
        else:
            tags = self.tags(self.to_db_col(path))
        holds = []
        for t in tags:
            col = Column(t.column)
            col.table = table
            holds.append(tag_holds(col, t.arm))
        return and_(*holds) if holds else true()

    def column(self, path: str) -> Any:
        """The typed SQL column of ``path``."""
        anno = self.get_column_type(path)
        name = self.to_db_col(path)
        return Column(name, self._db_leaf_sql_type([name], anno))

    def legacy_tag_columns(self, column_types: Mapping[str, Any]) -> list[str]:
        """Discriminator columns stored as a number: the layout written before arm
        names, which queries over this schema cannot read."""
        return [
            tag.column
            for dotted, tags in self._tag_index[1].items()
            if (tag := tags[-1]).path == dotted
            and (stored := column_types.get(tag.column)) is not None
            and not issubclass(stored if isclass(stored) else type(stored), String)
        ]

    @cached_property
    def _tag_values(self) -> list[tuple[str, list[tuple[str, str]]]]:
        """Per column under a tag: the tag columns above it, each with the value it
        has in a row where the column holds a value."""
        leaves, _ = self._tag_index
        return [
            (
                col,
                [(t.column, t.arm or arm_selector(t.layout.arms[0])) for t in tags],
            )
            for col, tags in leaves.items()
            if col != tags[-1].column
        ]

    def infer_type_tags(self, flat: dict[str, Any]) -> None:
        """Fill a pre-flattened record's missing ``_type_tag`` from the columns
        carrying a value: ``to_records()`` hides it, so a round trip rebuilds it."""
        for col, tags in self._tag_values:
            if flat.get(col) is not None:
                for tag, arm in tags:
                    flat.setdefault(tag, arm)

    def enclosing_type_tag(self, db_col: str) -> str | None:
        """DB name of the ``_type_tag`` discriminator for the closest tagged-union
        ancestor of leaf ``db_col``, or None when ``db_col`` is not such a leaf (or is
        itself a discriminator).
        """
        tag = next(reversed(self.tags(db_col)), None)
        return tag.column if tag and db_col != tag.column else None

    def tagged_parent(self, path: str) -> "tuple[str, UnionLayout, Any] | None":
        """The closest optional model or union holding ``path``, as its dotted name,
        its layout and the arm ``path`` is in; None when there is none. ``path`` is
        present only when that parent's ``_type_tag`` selects the arm."""
        if (dotted := self._node_path(path)) is not None:
            tags = [t for t in self._tag_index[1][dotted] if t.path != dotted]
        else:
            db_col = self.to_db_col(path)
            tags = [t for t in self.tags(db_col) if db_col != t.column]
        if not tags:
            return None
        tag = tags[-1]
        arm = next(a for a in tag.layout.arms if tag.arm in (None, arm_selector(a)))
        return tag.path, tag.layout, arm

    def multiarm_union_root(self, col: str) -> str | None:
        """Dotted name of the outermost multi-arm union enclosing ``col``, else None. A
        union is atomic, so group_by/select must carry all its columns, not one arm."""
        leaves, nodes = self._tag_index
        if not nodes:
            return None
        if col in self.tree:
            tags = nodes.get(col, ())
        elif col in nodes:
            tags = nodes[col]
        else:
            delim = "." if "." in col else DEFAULT_DELIMITER
            if not (found := self._full_paths(col, delim)):
                return None
            dotted = ".".join(found[0])
            tags = nodes.get(dotted) or leaves.get(ColumnMeta.to_db_name(dotted), ())
        return next((t.path for t in tags if t.layout.use_slots), None)

    def key_columns(self, name: str) -> tuple[dict[str, str], set[str]]:
        """DB columns of key ``name`` by their path below it, and the paths of its
        ``Optional[DataModel]`` nodes. Such a node's tag names its model class, so it is
        not a column: keys compare whether the node holds a value (``key_presence``).
        A multi-arm union keeps its tag, which names the active arm."""
        root_dotted = self.resolve_arm_path(name) or name
        root = ColumnMeta.to_db_name(root_dotted)
        columns: list[str] = self.resolve(name).db_signals()  # type: ignore[assignment]
        optional = {
            tag.column: dotted
            for dotted, tags in self._tag_index[1].items()
            if (tag := tags[-1]).path == dotted and not tag.layout.use_slots
        }
        root_prefix = f"{root_dotted}."
        return (
            {col.removeprefix(root): col for col in columns if col not in optional},
            {
                ""
                if optional[col] == root_dotted
                else optional[col].removeprefix(root_prefix)
                for col in columns
                if col in optional
            },
        )

    def key_presence(self, name: str, path: str) -> KeyPresence:
        """Whether the node at ``path`` below key ``name`` holds a value, told by its
        innermost tagged node within the key: ``(tag, None)`` when that tag is set,
        ``(tag, arm)`` when it names the union arm holding the node. None when it
        always does: a model under an absent parent still reads as a model."""
        root = self.resolve_arm_path(name) or name
        target = f"{root}.{path}" if path else root
        root_prefix = f"{root}."
        tags = [
            t
            for t in self._tag_index[1].get(target, ())
            if t.path == root or t.path.startswith(root_prefix)
        ]
        return (tags[-1].column, tags[-1].arm) if tags else None

    def reject_union_keys(self, method: str, *paths: str) -> None:
        """Raise when a diff key touches a multi-arm union: the comparison runs over
        its columns, and an inactive arm's NULL has no order."""
        for path in paths:
            if (root := self.multiarm_union_root(path)) is not None:
                raise DataChainColumnError(
                    root,
                    f"a Union cannot be a {method}() key: its inactive arms are NULL"
                    " and never compare equal; key on another column",
                )

    def _full_paths(self, path: str, delim: str) -> list[tuple[str, ...]]:
        """Full path tuples ``path`` names in ``self.tree`` (may skip union arms)."""

        def walk(
            rem: str,
            node: DataType | None,
            subtree: dict[str, Any],
            at: tuple[str, ...],
        ) -> list[tuple[str, ...]]:
            if rem in subtree:
                return [(*at, rem)]
            if delim != ".":
                for key in subtree:
                    if key.replace(".", delim) == rem:
                        return [(*at, key)]
            head, sep, tail = rem.partition(delim)
            if (
                sep
                and (child := subtree.get(head)) is not None
                and (found := walk(tail, child[0], child[1] or {}, (*at, head)))
            ):
                return found
            # Fallback for keys with `delim`, dots, or trailing `_` (e.g. `file___a`).
            steps = [
                (key, rem.removeprefix(norm + delim))
                for key in (subtree if sep else ())
                for norm in (key.replace(".", delim),)
                if norm != head and rem.startswith(norm + delim)
            ]
            # Omitted union arm name: step into every arm unless `head` named one.
            if (
                not steps
                and head not in subtree
                and (layout := union_layout(node))
                and layout.use_slots
            ):
                steps = [(arm, rem) for arm in subtree if arm != TYPE_TAG_FIELD]
            return [
                match
                for key, next_rem in steps
                for match in walk(
                    next_rem, subtree[key][0], subtree[key][1] or {}, (*at, key)
                )
            ]

        return walk(path, None, self.tree, ())

    def resolve_arm_path(self, path: str, *, _delim: str = ".") -> str | None:
        """Full dotted path for a readable one, e.g. ``block.name`` ->
        ``block.Text.name``; None when it names nothing, raises on ambiguity."""
        if _delim not in path or path in self.tree:
            return None
        found = self._full_paths(path, _delim)
        if len(found) > 1:
            names = ", ".join(".".join(p) for p in found)
            raise SignalResolvingError(
                [path], f"is ambiguous across union arms: {names}"
            )
        return ".".join(found[0]) if found else None

    def to_db_col(self, name: str) -> str:
        """Readable path or DB column -> DB column name (arm-qualified)."""
        delim = "." if "." in name else DEFAULT_DELIMITER
        return ColumnMeta.to_db_name(self.resolve_arm_path(name, _delim=delim) or name)

    def multiarm_root_error(self, name: str) -> "DataChainColumnError | None":
        """Error for referencing a signal that has no single column — a multi-arm
        union or an Optional model — by its root name; None if ``name`` is fine."""
        if (tag := self.own_tag(name)) is None:
            return None
        hint = (
            "a multi-arm Union signal has no single column; reference "
            "a specific arm (e.g. C('col.int')) or a scalar key instead"
            if tag.layout.use_slots
            else "an Optional model signal has no single column; reference "
            "a nested field (e.g. C('addr.city')) or use func.isnone"
        )
        return DataChainColumnError(name, hint)

    def order_by_column(
        self, db_col: str, *, descending: bool = False
    ) -> ColumnExpr | None:
        """Order-by expression for a nullable column with explicit ``NULLS LAST``
        (SQLite sorts NULLs first otherwise). None when ``db_col`` isn't nullable."""
        try:
            anno = self.get_column_type(db_col)
        except SignalResolvingError:
            return None
        if not self.is_nullable_column(db_col, anno):
            return None
        col = Column(db_col)
        return nulls_last(desc(col) if descending else asc(col))

    def enrich_expr_types(self, expr: "ColumnExpr") -> "ColumnExpr":
        """Rebuild a ColumnExpr expression with typed columns from the schema.

        dc.C("col") creates untyped columns (NullType). This method rebuilds the
        expression tree replacing them with typed columns so SQLAlchemy propagates
        types correctly through operators.
        """

        typed_cols = {
            c.name: c for c in self.db_signals(as_columns=True) if isinstance(c, Column)
        }

        def replace_col(node, **_kw):
            # readable arm path (C("block.name")) -> arm-qualified column
            if not isinstance(node, Column):
                return None
            db_col = self.to_db_col(node.name)
            if db_col in typed_cols:
                return typed_cols[db_col]
            if (err := self.multiarm_root_error(node.name)) is not None:
                raise err
            return None

        # Reconstruct explicitly so SQLAlchemy recomputes node types from rewritten
        # children (a plain clone would keep stale cached types).
        def rebuild(node):  # noqa: PLR0911
            if isinstance(node, Column):
                replaced = replace_col(node)
                return node if replaced is None else replaced
            if isinstance(node, Label):
                return rebuild(node.element).label(node.name)
            if isinstance(node, Grouping):
                return Grouping(rebuild(node.element))
            if isinstance(node, BinaryExpression):
                return rebuild(node.left).operate(node.operator, rebuild(node.right))
            if isinstance(node, BooleanClauseList):
                joiner = or_ if node.operator is sa_operators.or_ else and_
                return joiner(*[rebuild(c) for c in node.clauses])
            if isinstance(node, UnaryExpression) and node.operator is not None:
                return rebuild(node.element).operate(node.operator)
            if isinstance(node, Cast):
                return cast(rebuild(node.clause), node.typeclause.type)
            # other node types: rewrite columns in place, leave literals untouched
            if any(isinstance(n, Column) for n in iterate(node)):
                return replacement_traverse(node, {}, replace_col)
            return node

        return rebuild(expr)

    @staticmethod
    def _optionalize(py_type: DataType, nullable: bool) -> DataType:
        """Wrap a derived/result column type as ``Optional[T]`` when it may hold
        NULL, so the persisted schema stays nullable and None round-trips."""
        return (py_type | None) if nullable else py_type  # type: ignore[return-value]

    @staticmethod
    def _expr_references_nullable(expr: "ColumnExpr") -> bool:
        """Whether any column referenced by ``expr`` is nullable (Optional[basic] or
        inside an Optional[DataModel] / multi-arm Union)."""
        return any(
            isinstance(node, Column) and getattr(node.type, "dc_nullable", False)
            for node in iterate(expr)
        )

    def group_by(
        self, partition_by: Sequence[str], new_column: Sequence[Column]
    ) -> "SignalSchema":
        orig_schema = SignalSchema(copy.deepcopy(self.values))
        schema = orig_schema.to_partial(*partition_by)

        vals = {
            c.name: self._optionalize(
                sql_to_python(c), getattr(c.type, "dc_nullable", False)
            )
            for c in new_column
        }
        return SignalSchema(schema.values | vals)

    def select_except_signals(self, *args: str) -> "SignalSchema":
        """Return a schema excluding the provided signals.

        Unlike simply deleting top-level schema keys, this method supports nested
        exclusions (e.g. ``"file.path"``) by rebuilding the remaining schema via
        ``to_partial`` and generating partial models as needed.

        The exclusion syntax matches ``DataChain.select_except``:

        - Excluding a leaf: ``"file.path"`` removes just that leaf.
        - Excluding a parent: ``"file"`` removes all leaves under that parent.
        """

        if not args:
            return self

        leaf_signals = set(self.user_signals(include_hidden=True, include_sys=True))
        keep = set(leaf_signals)

        for signal in args:
            if not isinstance(signal, str):
                raise SignalResolvingTypeError("select_except()", signal)

            root = self.multiarm_union_root(signal)
            if root is not None and root != signal:
                raise SignalRemoveError(
                    signal.split("."),
                    f"a Union is atomic; exclude the whole signal ({root!r}), "
                    "not one of its arms",
                )

            matches = {
                s for s in leaf_signals if s == signal or s.startswith(f"{signal}.")
            }
            if not matches:
                raise SignalRemoveError(
                    signal.split("."),
                    "select_except() error - the signal does not exist",
                )
            keep -= matches

        return self.to_partial(*sorted(keep)) if keep else SignalSchema({})

    def clone_without_file_signals(self) -> "SignalSchema":
        schema = copy.deepcopy(self.values)

        for signal in File._datachain_column_types:
            if signal in schema:
                del schema[signal]
        return SignalSchema(schema)

    def mutate(self, args_map: dict) -> "SignalSchema":
        new_values = self.values.copy()
        primitives = (bool, str, int, float)

        for name, value in args_map.items():
            current_type = None
            is_nested = C.is_nested(name) and name not in self.values

            if is_nested:
                try:
                    current_type = self.get_column_type(name)
                except SignalResolvingError as err:
                    msg = f"Creating new nested columns directly is not allowed: {name}"
                    raise ValueError(msg) from err

            if isinstance(value, Column) and value.name in self.values:
                # renaming existing signal
                # Note: it won't touch nested signals here (e.g. file__path)
                # we don't allow removing nested columns to keep objects consistent
                del new_values[value.name]
                new_values[name] = self.values[value.name]
            elif isinstance(value, Column):
                # adding new signal from existing signal field
                new_values[name] = self.get_column_type(value.name, with_subtree=True)
            elif isinstance(value, Func):
                # adding new signal with function
                result_type = value.get_result_type(self)
                new_values[name] = self._optionalize(
                    result_type, value.is_nullable_result(self, result_type)
                )
            elif isinstance(value, primitives):
                # For primitives, store the type, not the value
                val = literal(value)
                val.type = python_to_sql(type(value))()
                new_values[name] = sql_to_python(val)
            elif isinstance(value, ColumnExpr):
                # adding new signal
                enriched = self.enrich_expr_types(value)
                new_values[name] = self._optionalize(
                    sql_to_python(enriched),
                    self._expr_references_nullable(enriched),
                )
            else:
                new_values[name] = value

            if is_nested:
                widened = self.multiarm_union_root(name) is not None and (
                    unwrap_optional(new_values[name])[0] == current_type
                )
                if current_type != new_values[name] and not widened:
                    msg = (
                        f"Altering nested column type is not allowed: {name}, "
                        f"current type: {current_type}, new type: {new_values[name]}"
                    )
                    raise ValueError(msg)
                del new_values[name]

        return SignalSchema(new_values)

    def clone_without_sys_signals(self) -> "SignalSchema":
        schema = copy.deepcopy(self.values)
        schema.pop("sys", None)
        return SignalSchema(schema)

    def _merge_root_mapping(
        self, right_schema: "SignalSchema", rname: str
    ) -> dict[str, str]:
        return generate_merge_root_mapping(
            self.values.keys(),
            list(right_schema.values.keys()),
            extract_root=self._extract_root,
            prefix=rname,
        )

    def merge_right_column_map(
        self,
        right_schema: "SignalSchema",
        rname: str,
        *,
        include_model_tags: bool = False,
    ) -> tuple[tuple[str, str], ...]:
        """Map right-side DB columns to post-merge names using signal roots."""
        root_mapping = self._merge_root_mapping(right_schema, rname)
        pairs: list[tuple[str, str]] = []
        for key, type_ in right_schema.values.items():
            root = self._extract_root(key)
            root_db = ColumnMeta.to_db_name(root)
            mapped_db = ColumnMeta.to_db_name(root_mapping[root])
            cols = [c for c in right_schema.db_signals(name=key) if isinstance(c, str)]
            if include_model_tags and ModelStore.is_pydantic(type_):
                cols.append(
                    f"{ColumnMeta.to_db_name(key)}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"
                )
            for col in cols:
                pairs.append((col, mapped_db + col.removeprefix(root_db)))
        return tuple(pairs)

    def merge(
        self,
        right_schema: "SignalSchema",
        rname: str,
        left_nullable: bool = False,
        right_nullable: bool = False,
    ) -> "SignalSchema":
        def _nullable(type_: DataType, nullable: bool) -> DataType:
            # widen scalars/unions/models; collections can't be Nullable on CH
            inner, is_optional = unwrap_optional(type_)
            if not nullable or is_optional:
                return type_
            if (
                inner in NULLABLE_SCALARS
                or ModelStore.is_pydantic(inner)
                or union_layout(inner) is not None
            ):
                return type_ | None  # type: ignore[return-value]
            return type_

        merged_values = {k: _nullable(t, left_nullable) for k, t in self.values.items()}
        root_mapping = self._merge_root_mapping(right_schema, rname)

        for key, type_ in right_schema.values.items():
            root = self._extract_root(key)
            tail = key.partition(".")[2]
            mapped_root = root_mapping[root]
            new_name = mapped_root if not tail else f"{mapped_root}.{tail}"
            merged_values[new_name] = _nullable(type_, right_nullable)

        return SignalSchema(merged_values)

    @staticmethod
    def _extract_root(name: str) -> str:
        if "." in name:
            return name.split(".", 1)[0]
        return name

    def append(self, right: "SignalSchema") -> "SignalSchema":
        missing_schema = {
            key: right.values[key]
            for key in [k for k in right.values if k not in self.values]
        }
        return SignalSchema(self.values | missing_schema)

    def get_signals(self, target_type: type[DataModel]) -> Iterator[str]:
        for path, type_, has_subtree, _ in self.get_flat_tree():
            # isclass guards issubclass against a Union; unwrap keeps Optional[File].
            inner, _ = unwrap_optional(type_)
            if has_subtree and isclass(inner) and issubclass(inner, target_type):
                yield ".".join(path)

    def create_model(self, name: str) -> type[DataModel]:
        fields = {key: (value, None) for key, value in self.values.items()}

        # Replayed schema, not user intent -> skip promote_default_none.
        with skip_optional_promotion():
            return create_model(
                name,
                __base__=(DataModel,),  # type: ignore[call-overload]
                **fields,  # type: ignore[arg-type]
            )

    @staticmethod
    def _build_tree(
        values: dict[str, DataType],
    ) -> dict[str, tuple[DataType, dict | None]]:
        return {
            name: (val, SignalSchema._build_tree_for_type(val))
            for name, val in values.items()
        }

    def get_flat_tree(
        self,
        include_hidden: bool = True,
        include_sys: bool = True,
        include_sentinels: bool = True,
    ) -> Iterator[tuple[list[str], DataType, bool, int]]:
        yield from self._get_flat_tree(
            self.tree, [], 0, include_hidden, include_sys, include_sentinels
        )

    def _get_flat_tree(
        self,
        tree: dict,
        prefix: list[str],
        depth: int,
        include_hidden: bool,
        include_sys: bool,
        include_sentinels: bool,
    ) -> Iterator[tuple[list[str], DataType, bool, int]]:
        for name, (type_, substree) in tree.items():
            suffix = name.split(".")
            new_prefix = prefix + suffix
            if not include_sys and new_prefix and new_prefix[0] == "sys":
                continue
            if not include_sentinels and name == TYPE_TAG_FIELD:
                continue
            hidden_fields = getattr(type_, "_hidden_fields", None)
            if hidden_fields and substree and not include_hidden:
                substree = {
                    field: info
                    for field, info in substree.items()
                    if field not in hidden_fields
                }

            has_subtree = substree is not None
            yield new_prefix, type_, has_subtree, depth
            if substree is not None:
                yield from self._get_flat_tree(
                    substree,
                    new_prefix,
                    depth + 1,
                    include_hidden,
                    include_sys,
                    include_sentinels,
                )

    def print_tree(
        self,
        indent: int = 2,
        start_at: int = 0,
        file: IO | None = None,
        *,
        include_hidden: bool = True,
    ):
        for path, type_, _, depth in self.get_flat_tree(
            include_hidden=include_hidden, include_sentinels=False
        ):
            total_indent = start_at + depth * indent
            col_name = " " * total_indent + path[-1]
            col_type = SignalSchema._type_to_str(type_)
            print(col_name, col_type, sep=": ", file=file)

            if get_origin(type_) is list:
                args = get_args(type_)
                if len(args) > 0 and ModelStore.is_pydantic(args[0]):
                    sub_schema = SignalSchema({"* list of": args[0]})
                    sub_schema.print_tree(
                        indent=indent,
                        start_at=total_indent + indent,
                        include_hidden=include_hidden,
                        file=file,
                    )

    def get_headers_with_length(
        self,
        include_hidden: bool = True,
        include_sentinels: bool = False,
    ):
        paths = [
            path
            for path, _, has_subtree, _ in self.get_flat_tree(
                include_hidden=include_hidden, include_sentinels=include_sentinels
            )
            if not has_subtree
        ]
        max_length = max([len(path) for path in paths], default=0)
        return [
            path + [""] * (max_length - len(path)) if len(path) < max_length else path
            for path in paths
        ], max_length

    def __or__(self, other):
        new_values = dict(self.values)

        for name, new_type in other.values.items():
            if name in new_values:
                current_type = new_values[name]
                if current_type != new_type:
                    raise DataChainColumnError(
                        name,
                        "signal already exists with a different type",
                    )
                continue

            root = self._extract_root(name)
            if any(self._extract_root(existing) == root for existing in new_values):
                raise DataChainColumnError(
                    name,
                    "signal root already exists in schema",
                )

            new_values[name] = new_type

        return self.__class__(new_values)

    def __contains__(self, name: str):
        return name in self.values

    @staticmethod
    def _type_to_str(
        type_: type | types.EllipsisType | None, subtypes: list | None = None
    ) -> str:
        """Convert a type to a string-based representation."""

        def _warn(msg: str) -> None:
            warnings.warn(msg, SignalSchemaWarning, stacklevel=2)

        return type_to_str(
            type_,
            subtypes,
            warn_with=_warn,
            register_pydantic=True,
        )

    # `_type_tag` = the active arm's selector name (``int``, ``Pet``), or NULL for None
    # — the same name that keys the arm's columns. Leading-underscore internal column.
    _TYPE_TAG_TYPE = str | None  # type: ignore[valid-type]

    @staticmethod
    def _model_subtree(
        fr: type[BaseModel], is_optional: bool
    ) -> dict[str, tuple[DataType, dict | None]]:
        """Flat tree for a model, prepending the ``_type_tag`` discriminator when the
        field is ``Optional[DataModel]``."""
        subtree = SignalSchema._build_tree_for_model(fr) or {}
        if is_optional:
            sentinel: tuple[Any, Any] = (SignalSchema._TYPE_TAG_TYPE, None)
            subtree = {TYPE_TAG_FIELD: sentinel, **subtree}
        return subtree

    @staticmethod
    def _union_subtree(
        layout: "UnionLayout",
    ) -> dict[str, tuple[DataType, dict | None]]:
        """Subtree for a multi-arm union: ``_type_tag`` plus one slot per arm."""
        sentinel: tuple[Any, Any] = (SignalSchema._TYPE_TAG_TYPE, None)
        subtree: dict[str, tuple[DataType, dict | None]] = {TYPE_TAG_FIELD: sentinel}
        for arm in layout.arms:
            arm_sub = (
                SignalSchema._build_tree_for_model(fr)
                if (fr := ModelStore.to_pydantic(arm)) is not None
                else None
            )
            subtree[arm_selector(arm)] = (arm, arm_sub)
        return subtree

    @staticmethod
    def _build_tree_for_type(
        model: DataType,
    ) -> dict[str, tuple[DataType, dict | None]] | None:
        if (layout := union_layout(model)) is not None and layout.use_slots:
            return SignalSchema._union_subtree(layout)
        inner, is_optional = unwrap_optional(model)
        if (fr := ModelStore.to_pydantic(inner)) is not None:
            return SignalSchema._model_subtree(fr, is_optional)
        return None

    @staticmethod
    def _build_tree_for_model(
        model: type[BaseModel],
    ) -> dict[str, tuple[DataType, dict | None]] | None:
        res: dict[str, tuple[DataType, dict | None]] = {}

        for name, f_info in model.model_fields.items():
            anno = f_info.annotation
            res[name] = (anno, SignalSchema._build_tree_for_type(anno))  # type: ignore[assignment, arg-type]

        return res

    def to_partial(self, *columns: str) -> "SignalSchema":  # noqa: C901, PLR0915
        """Return a schema that contains only the requested signals.

        Selection syntax uses dot-separated paths for nested fields:

        - Top-level fields: ``"name"``
        - Nested fields: ``"person.age"``

        Selection merge rules:

        - If a parent is selected (e.g. ``"person"``), it wins over any nested
          selections (``"person.age"`` is redundant).
        - If only some nested fields are selected (e.g. ``"person.age"``), a
          partial model is generated for that nested model.
        - If the nested selection ends up including *all* fields of a model, the
          original model type is reused (no new partial model is created).

        Example:

            class Person(DataModel):
                name: str
                age: int

            schema = SignalSchema({"id": int, "person": Person})
            partial = schema.to_partial("id", "person.age")

            person_type = ModelStore.to_pydantic(partial.values["person"])
            assert person_type is not None
            assert set(person_type.model_fields) == {"age"}

        Args:
            *columns: Signal names to include.

        Returns:
            A new ``SignalSchema`` restricted to the requested signals.
        """
        if not columns:
            return SignalSchema({})

        # readable arm path -> arm-qualified; leave non-str args for the validation
        # below to reject with a clear error
        columns = tuple(
            self.resolve_arm_path(c) or c if isinstance(c, str) else c for c in columns
        )

        selections: dict[str, dict[str, Any] | None] = {}

        def _validate_and_split_path(column: str) -> list[str]:
            parts = column.split(".")
            if parts[0] not in self.tree:
                raise SignalSchemaError(f"Column {column} not found in the schema")

            curr_type, curr_tree = self.tree[parts[0]]

            for part in parts[1:]:
                if curr_tree is None:
                    raise SignalSchemaError(f"Column {column} not found in the schema")

                node = curr_tree.get(part)
                if node is None:
                    inner, _ = unwrap_optional(curr_type)
                    parent_model = ModelStore.to_pydantic(inner)
                    if parent_model is not None:
                        raise SignalSchemaError(
                            f"Field {part} not found in custom type "
                            f"{parent_model.__name__}"
                        )
                    raise SignalSchemaError(f"Column {column} not found in the schema")

                curr_type, curr_tree = node

            return parts

        def _merge_selection(parts: list[str]) -> None:
            curr: dict[str, dict[str, Any] | None] = selections
            missing = object()
            for idx, part in enumerate(parts):
                is_last = idx == len(parts) - 1
                existing = curr.get(part, missing)

                if existing is None:
                    return

                if is_last:
                    curr[part] = None
                    return

                if existing is missing:
                    next_sel: dict[str, Any] = {}
                    curr[part] = next_sel
                    curr = next_sel
                else:
                    curr = existing  # type: ignore[assignment]

        for column in columns:
            if not isinstance(column, str):
                raise SignalResolvingTypeError("to_partial()", column)

            column_parts = _validate_and_split_path(column)
            _merge_selection(column_parts)

        leaf_signals = self.user_signals(include_hidden=True, include_sys=True)

        def _build_partial_type(
            base_type: Any, selection: dict[str, Any] | None, path: list[str]
        ) -> Any:
            if selection is None:
                return base_type

            if not selection:  # pragma: no cover
                raise RuntimeError(
                    "Internal error in SignalSchema.to_partial(): "
                    f"empty selection for '{'.'.join(path)}'"
                )

            # A multi-arm union is an atomic signal: selecting any arm slot (or its
            # discriminator) keeps the whole union rather than a partial model.
            if (layout := union_layout(base_type)) is not None and layout.use_slots:
                return base_type

            # The base may be Optional[Model]; resolve from the inner type and
            # re-wrap the partial as Optional below.
            inner_type, is_optional = unwrap_optional(base_type)
            model = ModelStore.to_pydantic(inner_type)
            assert model is not None, "Expected complex type to be a Pydantic model"

            # Check if all signals under this model are covered by requested columns
            # We don't need to do partial model in that case
            prefix = ".".join(path)
            model_leaves = [s for s in leaf_signals if s.startswith(f"{prefix}.")]
            if all(leaf in columns for leaf in model_leaves):
                return base_type

            field_types: dict[str, Any] = {}
            for field_name, sub_selection in selection.items():
                assert field_name in model.model_fields, (
                    "Selection should match existing model fields"
                )
                field_info = model.model_fields[field_name]
                field_type = field_info.annotation
                assert field_type is not None, "Model fields must be typed"
                partial_type = _build_partial_type(
                    field_type, sub_selection, [*path, field_name]
                )
                if field_info.is_required():
                    field_types[field_name] = partial_type
                else:
                    field_types[field_name] = (partial_type, field_info.default)

            assert field_types, (
                f"Empty field set when building partial for {model.__name__}"
            )

            fingerprint = compute_model_fingerprint(model, selection)
            base_name, _ = ModelStore.parse_name_version(ModelStore.get_name(model))
            base_partial_name = f"{base_name}Partial_{fingerprint[:10]}"
            base_hidden_fields = getattr(model, "_hidden_fields", [])

            version = 1

            existing = ModelStore.get(base_partial_name, version)
            if existing is None:
                partial_model = create_feature_model(
                    f"{base_partial_name}@v{version}",
                    field_types,
                    base=DataModel,
                    partial_fingerprint=fingerprint,
                    hidden_fields=[
                        fname for fname in base_hidden_fields if fname in field_types
                    ],
                )
            elif getattr(existing, "_partial_fingerprint", None) == fingerprint:
                partial_model = existing  # type: ignore[assignment]
            else:
                msg = (
                    f"partial model name collision '{base_partial_name}@v{version}' "
                    "with a different fingerprint"
                )
                raise SignalSchemaError(msg)
            return (partial_model | None) if is_optional else partial_model

        new_values: dict[str, DataType] = {}
        for signal, selection in selections.items():
            base_type = self.values[signal]
            new_values[signal] = _build_partial_type(base_type, selection, [signal])

        return SignalSchema(new_values)
