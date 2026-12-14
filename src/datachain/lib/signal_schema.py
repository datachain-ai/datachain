import copy
import hashlib
import logging
import math
import types
import warnings
import weakref
from collections.abc import (
    Callable,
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
from sqlalchemy import asc, desc, nulls_last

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
    DataModel,
    DataType,
    annotation_parts,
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
from datachain.lib.schema.errors import (
    SetupError,
    SignalRemoveError,
    SignalResolvingError,
    SignalResolvingTypeError,
    SignalSchemaError,
    SignalSchemaWarning,
)
from datachain.lib.schema.expr import bind_expr
from datachain.lib.schema.graph import (
    AddedFileColumn,
    SchemaGraph,
    is_file_owner,
    merge_root_mapping,
    tag_col,
    validate_signal_names,
)
from datachain.lib.schema.resolver import (
    multiarm_root_error,
    resolve_arm_node,
    resolve_db_column,
    resolve_mutate_targets,
    resolve_user_path,
    validate_mutate_plan,
)
from datachain.lib.utils import (
    DataChainColumnError,
    type_to_str,
)
from datachain.query.schema import (
    DEFAULT_DELIMITER,
    Column,
    ColumnExpr,
    ColumnMeta,
)
from datachain.sql.types import SQLType, String

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from datachain.catalog import Catalog
    from datachain.lib.data_model import UnionLayout
    from datachain.lib.schema.graph import ArmGuard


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


class CustomType(BaseModel):
    schema_version: int = Field(ge=1, le=2, strict=True)
    name: str
    fields: dict[str, str]
    bases: list[tuple[str, str, str | None]]
    hidden_fields: list[str] | None = None
    partial_fingerprint: str | None = None
    excluded_added_fields: list[str] | None = None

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
    excluded_added_fields: list[str] | None = None,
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
    if excluded_added_fields:
        model._excluded_file_fields = tuple(excluded_added_fields)  # type: ignore[attr-defined]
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


def _model_reader(build_model: Callable[[type[BaseModel], dict], Any]) -> ModelReader:
    """Reader that turns a model's flat columns into an instance."""

    def read_model(fr: type[BaseModel], row: Sequence[Any], pos: int):
        values, pos = unflatten_to_json_pos(fr, row, pos, build_model)
        return build_model(fr, values), pos

    return read_model


@dataclass
class SignalSchema:
    values: dict[str, DataType]
    setup_func: dict[str, Callable]
    setup_values: dict[str, Any] | None

    def __init__(
        self,
        values: dict[str, DataType],
        setup: dict[str, Callable] | None = None,
    ):
        self.values = values

        self.setup_func = setup or {}
        self.setup_values = None
        for key, func in self.setup_func.items():
            if not callable(func):
                raise SetupError(key, "value must be function or callable class")

    @cached_property
    def _graph(self) -> SchemaGraph:
        return SchemaGraph.from_values(self.values)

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
            excluded_added_fields=list(excluded)
            if (excluded := getattr(fr, "_excluded_file_fields", ()))
            else None,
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
                or (
                    issubclass(fr, File)
                    and fr.model_fields.keys() - File._ADDED_COLUMNS.keys()
                    <= ct.fields.keys()
                    <= fr.model_fields.keys()
                )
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

            if base_model is not None and issubclass(base_model, File):
                for added_field in File._ADDED_COLUMNS:
                    if (
                        added_field in fields
                        and added_field in base_model.model_fields
                        and fields[added_field]
                        == base_model.model_fields[added_field].annotation
                    ):
                        del fields[added_field]

            return create_feature_model(
                type_name,
                fields,
                base=base_model,
                hidden_fields=ct.hidden_fields,
                partial_fingerprint=ct.partial_fingerprint,
                excluded_added_fields=ct.excluded_added_fields,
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
        return {
            node.db_name: node.sql_type()
            for node in self._graph.all_leaves
            if node.path[0] not in self.setup_func
        }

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

            schema_type = resolve_user_path(self._graph, param).typ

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

    def get_column_type(self, col_name: str, with_subtree: bool = False) -> DataType:
        """
        Returns column type by column name.

        If `with_subtree` is True, then it will return the type of the column
        even if it has a subtree (e.g. model with nested fields), otherwise it will
        return the type of the column (standard type field, not the model).

        If column is not found, raises `SignalResolvingError`.
        """
        return resolve_db_column(self._graph, col_name, with_subtree=with_subtree).typ

    def is_nullable_column(self, db_col: str, anno: DataType) -> bool:
        """Whether a scalar leaf stores real NULL (``dc_nullable``) instead of the
        type default: its base type is in ``NULLABLE_SCALARS`` and it is either an
        ``Optional[scalar]`` or sits under an ``Optional[DataModel]`` ancestor."""
        inner, is_optional = unwrap_optional(anno)
        if inner not in NULLABLE_SCALARS:
            return False
        return is_optional or self.enclosing_type_tag(db_col) is not None

    def db_signals(
        self,
        name: str | None = None,
        as_columns=False,
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[str] | list[Column]:
        """Returns DB columns as strings or Column objects with proper types,
        optionally filtered to a single root or nested object."""
        if name:
            node = (
                self._graph.by_dotted.get(name)
                or resolve_arm_node(self._graph, name)
                or self._graph.node_by_db.get(ColumnMeta.to_db_name(name))
            )
            nodes = tuple(node.iter_subtree()) if node is not None else ()
        else:
            nodes = self._graph.all_nodes
        return [  # type: ignore[return-value]
            Column(n.db_name, n.sql_type()) if as_columns else n.db_name
            for n in nodes
            if n.is_leaf
            and (include_hidden or not n.is_hidden)
            and (include_sentinels or not n.is_type_tag)
        ]

    def user_signals(
        self,
        *,
        include_hidden: bool = True,
        include_sys: bool = False,
    ) -> list[str]:
        return [
            node.dotted
            for node in self._graph.walk(
                include_hidden=include_hidden,
                include_sys=include_sys,
                include_sentinels=False,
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

    def resolve(self, *names: str) -> "SignalSchema":
        schema = {}
        for field in names:
            if not isinstance(field, str):
                raise SignalResolvingTypeError("select()", field)
            # readable arm path (block.name) -> arm-qualified (block.Text.name)
            node = resolve_user_path(self._graph, field)
            schema[node.dotted] = node.typ

        return SignalSchema(schema)

    def type_tag_column(self, db_col: str) -> str | None:
        """DB name of the ``_type_tag`` discriminator when ``db_col`` is itself a
        tagged-union node (``Optional[DataModel]`` or a multi-arm union), else None."""
        node = (
            self._graph.by_dotted.get(db_col)
            or (resolve_arm_node(self._graph, db_col) if "." in db_col else None)
            or self._graph.node_by_db.get(db_col)
        )
        return node.type_tag_col if node is not None else None

    def legacy_tag_columns(self, column_types: Mapping[str, Any]) -> list[str]:
        """Discriminator columns stored as a number: the layout written before arm
        names, which queries over this schema cannot read."""
        legacy = []
        for node in self._graph.tagged_roots:
            tag = tag_col(node.db_name)
            stored = column_types.get(tag)
            if stored is None:
                continue
            if not issubclass(stored if isclass(stored) else type(stored), String):
                legacy.append(tag)
        return legacy

    def infer_type_tags(self, flat: dict[str, Any]) -> None:
        """Fill a pre-flattened record's missing ``_type_tag`` from the arm columns
        carrying a value: ``to_records()`` hides it, so a round trip rebuilds it."""
        for node in self._graph.tagged_roots:
            tc = tag_col(node.db_name)
            if tc in flat:
                continue
            arms = (
                [
                    (
                        c.raw_name,
                        {
                            s.db_name
                            for s in c.iter_subtree()
                            if s.is_leaf and not s.is_type_tag
                        },
                    )
                    for c in node.children
                    if not c.is_type_tag
                ]
                if node.is_multiarm_union
                else [
                    (
                        node.guards[-1].arm_tag,
                        {
                            s.db_name
                            for s in node.iter_subtree()
                            if s.is_leaf and not s.is_type_tag
                        },
                    )
                ]
            )
            for name, arm_leaves in arms:
                if any(flat.get(col) is not None for col in arm_leaves):
                    flat[tc] = name
                    break

    def enclosing_type_tag(self, db_col: str) -> str | None:
        """DB name of the ``_type_tag`` discriminator for the closest tagged-union
        ancestor of leaf ``db_col``, or None when ``db_col`` is not such a leaf (or is
        itself a discriminator).
        """
        node = self._graph.by_dotted.get(db_col) or self._graph.node_by_db.get(db_col)
        if node is not None:
            return node.enclosing_tag_col
        # Handle fallback for an interior path not in node_by_db if ever passed
        parts = db_col.split(DEFAULT_DELIMITER)
        for i in range(len(parts), 0, -1):
            cand = self._graph.node_by_db.get(DEFAULT_DELIMITER.join(parts[:i]))
            if cand is not None and cand.is_tagged_root:
                sentinel = tag_col(cand.db_name)
                return None if sentinel == db_col else sentinel
        return None

    def tagged_parent(self, path: str) -> "tuple[str, UnionLayout, Any] | None":
        """The closest optional model or union holding ``path``, as its dotted name,
        its layout and the arm ``path`` is in; None when there is none."""
        if "." in path:
            node = self._graph.by_dotted.get(path)
            return node.tagged_parent_tuple() if node is not None else None
        if path in self._graph.roots:
            return None
        db_col = ColumnMeta.to_db_name(path)
        node = self._graph.leaf_by_db.get(db_col) or self._graph.node_by_db.get(db_col)
        return node.tagged_parent_tuple() if node is not None else None

    def multiarm_union_root(
        self, col: str, *, allow_dunder: bool = False
    ) -> str | None:
        """Dotted name of the outermost multi-arm union enclosing ``col``, else None."""
        node = self._graph.by_dotted.get(col)
        if node is None and ("." in col or (allow_dunder and DEFAULT_DELIMITER in col)):
            sep = "." if "." in col else DEFAULT_DELIMITER
            try:
                node = resolve_arm_node(self._graph, col, allow_dunder=allow_dunder)
            except SignalResolvingError:
                parts = col.split(sep)
                lookup = self._graph.by_dotted if sep == "." else self._graph.node_by_db
                for i in range(len(parts) - 1, 0, -1):
                    if (node := lookup.get(sep.join(parts[:i]))) is not None:
                        break
        if node is None and allow_dunder:
            node = self._graph.node_by_db.get(ColumnMeta.to_db_name(col))
        root = self._graph.multiarm_root_for(node) if node is not None else None
        return root.dotted if root is not None else None

    def added_file_columns(self) -> list[AddedFileColumn]:
        """Added ``File`` fields in this schema, with path, owner, and presence."""
        return [
            n.added_file_info
            for n in self._graph.added_file_nodes
            if n.added_file_info is not None
        ]

    def resolve_arm_path(self, path: str, *, allow_dunder: bool = False) -> str | None:
        """Validate + normalize a readable arm path, e.g. ``block.name`` ->
        ``block.Text.name`` (arms are stored under their type name). None when not a
        multi-arm union arm; raises on an ambiguous field."""
        if path in self._graph.roots:
            return None
        node = resolve_arm_node(self._graph, path, allow_dunder=allow_dunder)
        return node.dotted if node is not None else None

    def to_db_col(self, name: str) -> str:
        """Readable signal/arm path -> DB column name, e.g. ``block.name`` ->
        ``block__Text__name`` (arm stored under its type name)."""
        return ColumnMeta.to_db_name(self.resolve_arm_path(name) or name)

    def multiarm_root_error(self, name: str) -> "DataChainColumnError | None":
        """Error for referencing a signal that has no single column — a multi-arm
        union or an Optional model — by its root name; None if ``name`` is fine."""
        return multiarm_root_error(self._graph, name)

    def order_by_column(
        self, db_col: str, *, descending: bool = False
    ) -> ColumnExpr | None:
        """Order-by expression for a nullable column with explicit ``NULLS LAST``
        (SQLite sorts NULLs first otherwise). None when ``db_col`` isn't nullable."""
        try:
            node = resolve_db_column(self._graph, db_col, with_subtree=False)
        except SignalResolvingError:
            return None
        if not node.is_nullable():
            return None
        col = Column(db_col)
        return nulls_last(desc(col) if descending else asc(col))

    def enrich_expr_types(self, expr: "ColumnExpr") -> "ColumnExpr":
        """Rebuild a ColumnExpr expression with typed columns from the schema."""
        return bind_expr(expr, self._graph).sa_expr

    @staticmethod
    def _optionalize(py_type: DataType, nullable: bool) -> DataType:
        """Wrap a derived/result column type as ``Optional[T]`` when it may hold
        NULL, so the persisted schema stays nullable and None round-trips."""
        return (py_type | None) if nullable else py_type  # type: ignore[return-value]

    def group_by(
        self, partition_by: Sequence[str], new_column: Sequence[Column]
    ) -> "SignalSchema":
        validate_signal_names([c.name for c in new_column], allow_sys=False)
        orig_schema = SignalSchema(copy.deepcopy(self.values))
        schema = orig_schema.to_partial(*partition_by)

        vals = {
            c.name: self._optionalize(
                sql_to_python(c), getattr(c.type, "dc_nullable", False)
            )
            for c in new_column
        }
        result = SignalSchema(schema.values | vals)
        result._graph.validate_collisions(with_sys=False)
        return result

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
        base_file_fields = (
            File._datachain_column_types.keys() - File._ADDED_COLUMNS.keys()
        )
        has_flat_file = base_file_fields <= schema.keys()
        for signal in File._datachain_column_types:
            if signal in File._ADDED_COLUMNS and not has_flat_file:
                continue
            schema.pop(signal, None)
        return SignalSchema(schema)

    def mutate(self, args_map: dict) -> "SignalSchema":
        from datachain.func.func import _eval_scope

        new_values = self.values.copy()
        primitives = (bool, str, int, float)
        targets = resolve_mutate_targets(self._graph, args_map)
        validate_mutate_plan(self._graph, args_map, targets)

        for name, value in args_map.items():
            t_node = targets.get(name)
            current_type = t_node.typ if t_node is not None else None
            assumed: frozenset[ArmGuard] = (
                frozenset(t_node.guards) if t_node is not None else frozenset()
            )
            is_nested = t_node is not None

            if (
                isinstance(value, Column)
                and (src_name := value.signal_name) in self.values
            ):
                # renaming existing signal
                # Note: it won't touch nested signals here (e.g. file__path)
                # we don't allow removing nested columns to keep objects consistent
                del new_values[src_name]
                new_values[name] = self.values[src_name]
            elif isinstance(value, Column):
                src_node = resolve_db_column(
                    self._graph, value.signal_name, with_subtree=True
                )
                has_unassumed = any(g not in assumed for g in src_node.guards)
                if has_unassumed and (
                    src_node.model_cls is not None or src_node.is_tagged_root
                ):
                    raise DataChainColumnError(
                        value.signal_name,
                        f"Cannot copy model or union '{value.signal_name}' out of "
                        "an optional or union parent; copy its scalar fields instead",
                    )
                new_values[name] = self._optionalize(src_node.typ, has_unassumed)
            elif isinstance(value, Func):
                # adding new signal with function
                with _eval_scope(self, assumed_present=assumed):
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
                bound = bind_expr(value, self._graph, assumed_present=assumed)
                new_values[name] = self._optionalize(bound.py_type, bound.nullable)
            else:
                new_values[name] = value

            if is_nested:
                cur_inner, cur_opt = unwrap_optional(current_type)
                widened = self.multiarm_union_root(
                    name, allow_dunder=True
                ) is not None and (unwrap_optional(new_values[name])[0] == current_type)
                fits_optional = cur_opt and new_values[name] == cur_inner
                if (
                    current_type != new_values[name]
                    and not widened
                    and not fits_optional
                ):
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

    def merge(
        self,
        right_schema: "SignalSchema",
        rname: str,
        left_nullable: bool = False,
        right_nullable: bool = False,
    ) -> "SignalSchema":
        merged, _ = self.merge_with_renames(
            right_schema, rname, left_nullable, right_nullable
        )
        return merged

    def merge_with_renames(
        self,
        right_schema: "SignalSchema",
        rname: str,
        left_nullable: bool = False,
        right_nullable: bool = False,
    ) -> "tuple[SignalSchema, dict[str, str]]":
        """Return the merged schema and the DB name of each right-hand schema node."""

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

        if right_nullable:
            right_schema = SignalSchema(
                {k: _nullable(t, True) for k, t in right_schema.values.items()}
            )
        left_leaf_ci = {n.db_name.casefold() for n in self._graph.all_leaves}
        colliding_right = [
            n.path[0]
            for n in right_schema._graph.all_leaves
            if n.db_name.casefold() in left_leaf_ci
        ]
        roots = merge_root_mapping(
            [*map(self._extract_root, self.values), *colliding_right],
            map(self._extract_root, right_schema.values),
            rname,
        )

        def merged_name(name: str) -> str:
            root, sep, tail = name.partition(".")
            return roots[root] + sep + tail

        merged = {k: _nullable(t, left_nullable) for k, t in self.values.items()}
        merged.update((merged_name(k), t) for k, t in right_schema.values.items())

        # Flatten after renaming. A trailing underscore in a root overlaps
        # the DB delimiter, including on a model's _type_tag. Leaves go last,
        # so a model node never shadows a column of the same DB name.
        flat = sorted(right_schema._graph.all_nodes, key=lambda node: node.is_leaf)
        renames = {
            node.db_name: ColumnMeta.to_db_name(merged_name(node.dotted))
            for node in flat
        }
        result = SignalSchema(merged)
        result._graph.validate_collisions()
        return result, renames

    @staticmethod
    def _extract_root(name: str) -> str:
        return name.partition(".")[0]

    def append(self, right: "SignalSchema") -> "SignalSchema":
        missing_schema = {
            key: right.values[key]
            for key in [k for k in right.values if k not in self.values]
        }
        return SignalSchema(self.values | missing_schema)

    def get_signals(self, target_type: type[DataModel]) -> Iterator[str]:
        for node in self._graph.all_nodes:
            inner, _ = unwrap_optional(node.typ)
            if not node.is_leaf and isclass(inner) and issubclass(inner, target_type):
                yield node.dotted

    def create_model(self, name: str) -> type[DataModel]:
        fields = {key: (value, None) for key, value in self.values.items()}

        # Replayed schema, not user intent -> skip promote_default_none.
        with skip_optional_promotion():
            return create_model(
                name,
                __base__=(DataModel,),  # type: ignore[call-overload]
                **fields,  # type: ignore[arg-type]
            )

    def get_flat_tree(
        self,
        include_hidden: bool = True,
        include_sys: bool = True,
        include_sentinels: bool = True,
    ) -> Iterator[tuple[list[str], DataType, bool, int]]:
        for node in self._graph.walk(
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
            list(node.path)
            for node in self._graph.walk(
                include_hidden=include_hidden, include_sentinels=include_sentinels
            )
            if node.is_leaf
        ]
        max_length = max((len(path) for path in paths), default=0)
        return [path + [""] * (max_length - len(path)) for path in paths], max_length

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
            for i in range(1, len(parts) + 1):
                if ".".join(parts[:i]) not in self._graph.by_dotted:
                    parent = (
                        self._graph.by_dotted.get(".".join(parts[: i - 1]))
                        if i > 1
                        else None
                    )
                    if parent is not None and parent.model_cls is not None:
                        raise SignalSchemaError(
                            f"Field {parts[i - 1]} not found in custom type "
                            f"{parent.model_cls.__name__}"
                        )
                    raise SignalSchemaError(f"Column {column} not found in the schema")
            if self._graph.by_dotted[column].is_type_tag:
                raise DataChainColumnError(
                    column, "internal _type_tag column cannot be selected directly"
                )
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
            if all(
                any(leaf == c or leaf.startswith(f"{c}.") for c in columns)
                for leaf in model_leaves
            ):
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

            excluded_added = tuple(
                sorted(
                    {
                        *getattr(model, "_excluded_file_fields", ()),
                        *(
                            fname
                            for fname in File._ADDED_COLUMNS
                            if fname in model.model_fields
                            and fname not in field_types
                            and is_file_owner(model, fname)
                        ),
                    }
                )
            )
            fingerprint = compute_model_fingerprint(model, selection)
            if excluded_added:
                fingerprint = hashlib.sha256(
                    f"{fingerprint}:excl={','.join(excluded_added)}".encode()
                ).hexdigest()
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
                    excluded_added_fields=list(excluded_added) or None,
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
