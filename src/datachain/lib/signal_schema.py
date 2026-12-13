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
from datachain.query.schema import (
    DEFAULT_DELIMITER,
    C,
    Column,
    ColumnExpr,
    ColumnMeta,
    rebuild_expr,
)
from datachain.query.schema import expr_is_nullable as _ast_expr_is_nullable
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


def _tag_col(prefix: str) -> str:
    """DB name of the ``_type_tag`` discriminator under ``prefix``."""
    return f"{prefix}{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"


def validate_signal_name(name: str) -> None:
    """Reject top-level signal names containing '.' or ending with '___type_tag'."""
    if "." in name:
        raise DataChainColumnError(name, "signal name cannot contain '.'")
    reserved = f"{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}"
    if name == TYPE_TAG_FIELD or name.endswith(reserved):
        raise DataChainColumnError(
            name, f"signal name cannot end with reserved '{reserved}'"
        )


# Whether a key node holds a value: its ``(tag, arm)`` discriminator is set (arm
# None) or names ``arm``; None when the node always holds one.
KeyPresence = tuple[str, str | None] | None


class AddedFileColumn(NamedTuple):
    path: list[str]
    db_name: str
    field: str
    presence: KeyPresence
    owner: type
    tagged_parent: "tuple[str, UnionLayout, Any] | None"


class SchemaEntry(NamedTuple):
    path: tuple[str, ...]
    db_name: str
    type_: DataType
    has_subtree: bool
    depth: int
    is_hidden: bool
    is_sys: bool
    is_sentinel: bool
    enclosing_tag: str | None = None
    own_tag: str | None = None
    multiarm_root: str | None = None
    presence: KeyPresence = None
    presences: tuple[tuple[str, str | None], ...] = ()
    tagged_parent: "tuple[str, UnionLayout, Any] | None" = None
    child_owner: type | None = None
    child_presence: KeyPresence = None


class _SchemaIndex(NamedTuple):
    entries: tuple[SchemaEntry, ...]
    leaves: tuple[SchemaEntry, ...]
    leaf_by_db: dict[str, SchemaEntry]
    node_by_db: dict[str, SchemaEntry]
    node_by_path: dict[tuple[str, ...], SchemaEntry]
    tagged_nodes: dict[str, "UnionLayout"]
    added_files: dict[str, AddedFileColumn]
    leaf_db_cf: dict[str, list[tuple[str, ...]]]
    leaf_paths: tuple[str, ...]
    leaves_by_root: dict[str, tuple[str, ...]]
    entries_by_root: dict[str, tuple[SchemaEntry, ...]]


def _ref_name(ref: str | Column) -> str:
    return ref.__dict__.get("signal_name", ref.name) if isinstance(ref, Column) else ref


def _build_schema_index(tree: dict[str, Any]) -> _SchemaIndex:
    entries: list[SchemaEntry] = []
    leaves: list[SchemaEntry] = []
    leaf_by_db: dict[str, SchemaEntry] = {}
    node_by_db: dict[str, SchemaEntry] = {}
    node_by_path: dict[tuple[str, ...], SchemaEntry] = {}
    tagged_nodes: dict[str, UnionLayout] = {}
    added_files: dict[str, AddedFileColumn] = {}
    leaf_db_cf: dict[str, list[tuple[str, ...]]] = {}
    leaf_paths: list[str] = []
    leaves_by_root: dict[str, list[str]] = {}
    entries_by_root: dict[str, list[SchemaEntry]] = {}

    def visit(
        name: str,
        type_: DataType,
        subtree: dict[str, Any] | None,
        prefix: tuple[str, ...],
        depth: int,
        in_hidden: bool,
        presence: KeyPresence,
        owner: type | None,
        tagged: "tuple[str, UnionLayout, Any] | None",
        enclosing_tag: str | None,
        multiarm_root: str | None,
        presences: tuple[tuple[str, str | None], ...],
    ) -> None:
        path = (*prefix, *name.split("."))
        is_sentinel = name == TYPE_TAG_FIELD
        db_name = DEFAULT_DELIMITER.join(path)
        has_subtree = subtree is not None

        child_owner: type | None = None
        child_presence, child_tagged = presence, tagged
        child_presences = presences
        own_tag, child_enclosing = None, enclosing_tag
        entry_multiarm = child_multiarm = multiarm_root
        layout = union_layout(type_) if has_subtree else None
        if has_subtree:
            if layout is not None:
                tagged_nodes[db_name] = layout
                own_tag = child_enclosing = _tag_col(db_name)
                if layout.use_slots and entry_multiarm is None:
                    entry_multiarm = child_multiarm = ".".join(path)
            if layout is None or not layout.use_slots:
                child_owner = ModelStore.to_pydantic(unwrap_optional(type_)[0])
                if layout is not None:
                    child_presence = (_tag_col(db_name), None)
                    child_presences = (*presences, (_tag_col(db_name), None))
                    child_tagged = (
                        f"{'.'.join(path)}.{TYPE_TAG_FIELD}",
                        layout,
                        layout.arms[0],
                    )

        entry = SchemaEntry(
            path=path,
            db_name=db_name,
            type_=type_,
            has_subtree=has_subtree,
            depth=depth,
            is_hidden=in_hidden,
            is_sys=bool(path and path[0] == "sys"),
            is_sentinel=is_sentinel,
            enclosing_tag=None if is_sentinel else enclosing_tag,
            own_tag=own_tag,
            multiarm_root=entry_multiarm,
            presence=presence,
            presences=() if is_sentinel else presences,
            tagged_parent=None if is_sentinel else tagged,
            child_owner=child_owner,
            child_presence=child_presence,
        )
        entries.append(entry)
        entries_by_root.setdefault(path[0], []).append(entry)
        node_by_db.setdefault(db_name, entry)
        node_by_path.setdefault(path, entry)

        if subtree is None:
            leaves.append(entry)
            leaf_by_db.setdefault(db_name, entry)
            if not is_sentinel:
                dotted = ".".join(path)
                leaf_paths.append(dotted)
                leaves_by_root.setdefault(path[0], []).append(dotted)
            leaf_db_cf.setdefault(db_name.casefold(), []).append(path)
            if (
                len(path) >= 2
                and name in File._ADDED_COLUMNS
                and owner is not None
                and _is_file_owner(owner, name)
                and type_ == File.model_fields[name].annotation
            ):
                added_files[db_name] = AddedFileColumn(
                    list(path), db_name, name, presence, owner, tagged
                )
            return

        hidden_fields = getattr(unwrap_optional(type_)[0], "_hidden_fields", None)
        use_slots = layout is not None and layout.use_slots
        tag = _tag_col(db_name) if use_slots else None
        for child_name, (child_type, child_tree) in subtree.items():
            if use_slots and child_name != TYPE_TAG_FIELD:
                assert layout is not None and tag is not None
                c_presence: KeyPresence = (tag, child_name)
                c_owner: type | None = (
                    ModelStore.to_pydantic(unwrap_optional(child_type)[0])
                    if child_tree is not None
                    else None
                )
                c_tagged: tuple[str, UnionLayout, Any] | None = (
                    f"{'.'.join(path)}.{TYPE_TAG_FIELD}",
                    layout,
                    child_type,
                )
                c_presences = (*presences, (tag, child_name))
            else:
                c_presence, c_owner, c_tagged, c_presences = (
                    child_presence,
                    child_owner,
                    child_tagged,
                    child_presences,
                )
            visit(
                child_name,
                child_type,
                child_tree,
                path,
                depth + 1,
                in_hidden
                or (hidden_fields is not None and child_name in hidden_fields),
                c_presence,
                c_owner,
                c_tagged,
                child_enclosing,
                child_multiarm,
                c_presences,
            )

    for name, (type_, subtree) in tree.items():
        visit(name, type_, subtree, (), 0, False, None, None, None, None, None, ())

    return _SchemaIndex(
        entries=tuple(entries),
        leaves=tuple(leaves),
        leaf_by_db=leaf_by_db,
        node_by_db=node_by_db,
        node_by_path=node_by_path,
        tagged_nodes=tagged_nodes,
        added_files=added_files,
        leaf_db_cf=leaf_db_cf,
        leaf_paths=tuple(leaf_paths),
        leaves_by_root={k: tuple(v) for k, v in leaves_by_root.items()},
        entries_by_root={k: tuple(v) for k, v in entries_by_root.items()},
    )


def _is_file_owner(owner: Any, field: str | None = None) -> bool:
    """Whether ``owner`` is ``File``, a ``File`` subclass, or a partial of one
    that did not override ``field``."""
    if not isinstance(owner, type):
        return False
    if issubclass(owner, File):
        return field is None or owner._inherits_added_field(field)
    if getattr(owner, "_partial_fingerprint", None) is None:
        return False
    base_name = getattr(owner, "_modelstore_base_name", owner.__name__)
    orig_name, sep, _ = base_name.partition("Partial_")
    if not sep or not orig_name:
        return False
    orig = ModelStore.get(orig_name)
    return (
        orig is not None
        and issubclass(orig, File)
        and (field is None or orig._inherits_added_field(field))
    )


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
        type_name = SignalSchema.type_to_str(fr, subtypes)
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
        sql_types = self._leaf_sql_types
        return {
            e.db_name: sql_types[e.path]
            for e in self._index.leaves
            if e.path[0] not in self.setup_func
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

            schema_type = self._require_entry(param).type_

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

    def resolve_node(
        self, ref: str | Column, *, allow_db: bool = False
    ) -> SchemaEntry | None:
        """Look up the schema node for a signal path, arm shorthand, or column."""
        raw = _ref_name(ref)
        idx = self._index
        if raw in self.values:
            return idx.node_by_path.get((raw,)) or idx.node_by_path.get(
                tuple(raw.split("."))
            )
        if "." in raw:
            resolved = self.resolve_arm_path(raw) or raw
            return idx.node_by_path.get(tuple(resolved.split(".")))
        if not (isinstance(ref, Column) or allow_db):
            return None
        if (entry := idx.node_by_db.get(raw)) is not None:
            return entry
        if (arm_path := self.resolve_arm_path(raw, allow_dunder=True)) is not None:
            return idx.node_by_path.get(tuple(arm_path.split(".")))
        return None

    def schema_entries(
        self,
        *,
        leaves_only: bool = False,
        include_sys: bool = True,
        include_sentinels: bool = True,
    ) -> Iterator[SchemaEntry]:
        """Iterate indexed schema entries with optional filtering."""
        source = self._index.leaves if leaves_only else self._index.entries
        for entry in source:
            if not include_sys and entry.is_sys:
                continue
            if not include_sentinels and entry.is_sentinel:
                continue
            yield entry

    def resolve_column_name(self, col: str | Column) -> str:
        """Resolve a column reference or string to its canonical signal path."""
        if (entry := self.resolve_node(col)) is not None:
            return ".".join(entry.path)
        return _ref_name(col)

    def canonical_path(self, ref: str | Column) -> tuple[str, ...]:
        """Resolve a string or Column to its canonical tuple path."""
        if (entry := self.resolve_node(ref)) is not None:
            return entry.path
        raw = _ref_name(ref)
        if "." in raw:
            return tuple((self.resolve_arm_path(raw) or raw).split("."))
        return (raw,)

    def get_column_type(
        self,
        col_name: str | Column,
        with_subtree: bool = False,
        *,
        allow_db: bool = False,
    ) -> DataType:
        """
        Returns column type by column name.

        If `with_subtree` is True, then it will return the type of the column
        even if it has a subtree (e.g. model with nested fields), otherwise it will
        return the type of the column (standard type field, not the model).

        If column is not found, raises `SignalResolvingError`.
        """
        if with_subtree:
            if (entry := self.resolve_node(col_name, allow_db=allow_db)) is not None:
                return entry.type_
            raise SignalResolvingError([_ref_name(col_name)], "is not found")
        return self.resolve_leaf(col_name, allow_db=allow_db).type_

    def resolve_leaf(self, ref: str | Column, *, allow_db: bool = False) -> SchemaEntry:
        """Resolve a leaf signal entry, raising ``SignalResolvingError`` if
        missing, a multi-arm root, or a subtree."""
        if (entry := self.resolve_node(ref, allow_db=allow_db)) is not None and (
            not entry.has_subtree
        ):
            return entry
        if (err := self.multiarm_root_error(ref, allow_db=allow_db)) is not None:
            raise err
        raise SignalResolvingError([_ref_name(ref)], "is not found")

    def is_nullable_column(
        self, ref: str | Column, anno: DataType, *, allow_db: bool = True
    ) -> bool:
        """Whether a scalar leaf stores real NULL (``dc_nullable``) instead of the
        type default: its base type is in ``NULLABLE_SCALARS`` and it is either an
        ``Optional[scalar]`` or sits under an ``Optional[DataModel]`` ancestor."""
        inner, is_optional = unwrap_optional(anno)
        if inner not in NULLABLE_SCALARS:
            return False
        return (
            is_optional or self.enclosing_type_tag(ref, allow_db=allow_db) is not None
        )

    @cached_property
    def _leaf_sql_types(self) -> dict[tuple[str, ...], Any]:
        return {
            e.path: (
                SQLType.as_nullable(python_to_sql(e.type_))
                if self.is_nullable_column(".".join(e.path), e.type_)
                else python_to_sql(e.type_)
            )
            for e in self._index.leaves
        }

    def leaf_sql_type(self, ref_or_entry: str | Column | SchemaEntry) -> Any:
        """Return the SQL type (with ``dc_nullable``) for a leaf entry or ref."""
        if isinstance(ref_or_entry, SchemaEntry):
            return self._leaf_sql_types[ref_or_entry.path]
        entry = self.resolve_node(ref_or_entry)
        if entry is None or entry.has_subtree:
            raise SignalResolvingError([_ref_name(ref_or_entry)], "is not found")
        return self._leaf_sql_types[entry.path]

    def sentinel_columns(self, exclude: Iterable[str] = ()) -> list[Column]:
        """Return ``_type_tag`` leaf ``Column`` objects not in ``exclude``."""
        excluded = set(exclude)
        sql_types = self._leaf_sql_types
        return [
            Column(e.db_name, sql_types[e.path])
            for e in self._index.leaves
            if e.is_sentinel and e.db_name not in excluded
        ]

    def db_signals(
        self,
        name: str | Column | None = None,
        as_columns=False,
        include_hidden: bool = True,
        include_sentinels: bool = True,
    ) -> list[str] | list[Column]:
        """
        Returns DB columns as strings or Column objects with proper types
        Optionally, it can filter results by specific object, returning only his signals
        """
        leaves = [
            e
            for e in self._index.leaves
            if (include_hidden or not e.is_hidden)
            and (include_sentinels or not e.is_sentinel)
        ]

        if name is not None and name != "":
            target = self.resolve_node(name)
            if target is None:
                leaves = []
            else:
                tpath = target.path
                tlen = len(tpath)
                leaves = [e for e in leaves if e.path[:tlen] == tpath]

        if not as_columns:
            return [e.db_name for e in leaves]
        sql_types = self._leaf_sql_types
        return [Column(e.db_name, sql_types[e.path]) for e in leaves]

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

    def _require_entry(self, name: str) -> SchemaEntry:
        if (entry := self.resolve_node(name, allow_db=False)) is not None:
            return entry
        if (err := self.multiarm_root_error(name)) is not None:
            raise err
        raise SignalResolvingError(name.split("."), "is not found")

    def resolve(self, *names: str) -> "SignalSchema":
        schema = {}
        for field in names:
            if not isinstance(field, str):
                raise SignalResolvingTypeError("select()", field)
            entry = self._require_entry(field)
            if entry.is_sentinel:
                raise SignalResolvingError(
                    [field],
                    "is an internal _type_tag column and cannot be selected",
                )
            schema[".".join(entry.path)] = entry.type_

        return SignalSchema(schema)

    def type_tag_column(self, col: str | Column) -> str | None:
        """DB name of the ``_type_tag`` discriminator when ``col`` is itself a
        tagged-union node (``Optional[DataModel]`` or a multi-arm union), else None."""
        entry = self.resolve_node(col)
        return None if entry is None else entry.own_tag

    def default_tag_value(self, tag_col: str) -> str:
        """Default selector string for a tagged-union ``_type_tag`` column."""
        prefix = tag_col.removesuffix(f"{DEFAULT_DELIMITER}{TYPE_TAG_FIELD}")
        return arm_selector(self._index.tagged_nodes[prefix].arms[0])

    def model_tags(self) -> tuple[tuple[str, str], ...]:
        """``(tag_col, arm_selector)`` for each plain top-level ``DataModel``."""
        return tuple(
            (_tag_col(ColumnMeta.to_db_name(k)), arm_selector(v))
            for k, v in self.values.items()
            if ModelStore.is_pydantic(v)
        )

    def legacy_tag_columns(self, column_types: Mapping[str, Any]) -> list[str]:
        """Discriminator columns stored as a number: the layout written before arm
        names, which queries over this schema cannot read."""
        legacy = []
        for prefix in self._index.tagged_nodes:
            tag = _tag_col(prefix)
            stored = column_types.get(tag)
            if stored is None:
                continue
            if not issubclass(stored if isclass(stored) else type(stored), String):
                legacy.append(tag)
        return legacy

    @cached_property
    def _tagged_arm_cols(self) -> list[tuple[str, list[tuple[frozenset[str], str]]]]:
        """Per tagged node: its discriminator column, and each arm's leaf DB columns
        with the name its tag holds."""
        idx = self._index
        result: list[tuple[str, list[tuple[frozenset[str], str]]]] = []
        for prefix, layout in idx.tagged_nodes.items():
            npath = idx.node_by_db[prefix].path
            root_entries = idx.entries_by_root.get(npath[0], ())
            arms: list[tuple[frozenset[str], str]] = []
            for arm in layout.arms:
                selector = arm_selector(arm)
                arm_path = (*npath, selector) if layout.use_slots else npath
                alen = len(arm_path)
                cols = frozenset(
                    e.db_name
                    for e in root_entries
                    if not e.has_subtree
                    and not e.is_sentinel
                    and e.path[:alen] == arm_path
                )
                arms.append((cols, selector))
            result.append((_tag_col(prefix), arms))
        return result

    def infer_type_tags(self, flat: dict[str, Any]) -> None:
        """Fill a pre-flattened record's missing ``_type_tag`` from the arm columns
        carrying a value: ``to_records()`` hides it, so a round trip rebuilds it."""
        for tag_col, arms in self._tagged_arm_cols:
            if tag_col in flat:
                continue
            for arm_cols, name in arms:
                if any(flat.get(col) is not None for col in arm_cols):
                    flat[tag_col] = name
                    break

    def enclosing_type_tag(
        self, col: str | Column, *, allow_db: bool = False
    ) -> str | None:
        """DB name of the ``_type_tag`` discriminator for the closest tagged-union
        ancestor of leaf ``col``, or None when ``col`` is not such a leaf (or is
        itself a discriminator).
        """
        entry = self.resolve_node(col, allow_db=allow_db)
        return None if entry is None else entry.enclosing_tag

    def parent_tag(self, path: str) -> "tuple[str, UnionLayout, Any] | None":
        """``(tag_signal, layout, arm)`` for the closest optional model or union
        holding ``path``, or None."""
        entry = self.resolve_node(path)
        return None if entry is None else entry.tagged_parent

    def multiarm_union_root(
        self, col: str | Column, *, allow_db: bool = False
    ) -> str | None:
        """Dotted name of the outermost multi-arm union enclosing ``col``, else None. A
        union is atomic, so group_by/select must carry all its columns, not one arm."""
        entry = self.resolve_node(col, allow_db=allow_db)
        return None if entry is None else entry.multiarm_root

    def _subtree_entries(
        self, name: str, *, include_sys: bool = True
    ) -> tuple[SchemaEntry, tuple[SchemaEntry, ...]]:
        if not isinstance(name, str):
            raise SignalResolvingTypeError("select()", name)
        entry = self._require_entry(name)
        npath = entry.path
        nlen = len(npath)
        return entry, tuple(
            e
            for e in self._index.entries_by_root.get(npath[0], ())
            if (include_sys or not e.is_sys) and e.path[:nlen] == npath
        )

    def _key_entries(
        self, name: str
    ) -> tuple[dict[str, str], set[str], dict[str, KeyPresence]]:
        entry, sub = self._subtree_entries(name)
        klen = len(entry.path)
        columns: dict[str, str] = {}
        optional: set[str] = set()
        presences: dict[str, KeyPresence] = {}
        opt_tags: set[str] = set()
        tags_under_k: set[str] = set()
        for e in sub:
            if e.own_tag is not None:
                tags_under_k.add(e.own_tag)
            rel = (
                ""
                if len(e.path) == klen
                else DEFAULT_DELIMITER + DEFAULT_DELIMITER.join(e.path[klen:])
            )
            if e.has_subtree:
                layout = union_layout(e.type_)
                if layout is not None and not layout.use_slots and e.own_tag:
                    optional.add(rel)
                    opt_tags.add(e.own_tag)
                    presences[rel] = (e.own_tag, None)
            elif not (e.is_sentinel and e.db_name in opt_tags):
                columns[rel] = e.db_name
                presences[rel] = (
                    e.presence
                    if e.presence is not None and e.presence[0] in tags_under_k
                    else None
                )
        return columns, optional, presences

    def added_file_columns(self) -> list[AddedFileColumn]:
        """Added ``File`` fields in this schema, with path, owner, and presence."""
        return list(self._index.added_files.values())

    def check_added_file_collisions(self) -> None:
        """Raise when an added ``File`` field collides on physical DB name with another
        signal in this schema."""
        idx = self._index
        for db_name, info in idx.added_files.items():
            info_path = tuple(info.path)
            for other in idx.leaf_db_cf.get(db_name.casefold(), ()):
                if other != info_path:
                    raise SignalSchemaError(
                        f"Physical column name collision on '{db_name}': added File "
                        f"field '{'.'.join(info.path)}' collides with existing signal "
                        f"'{'.'.join(other)}'"
                    )

    def missing_file_fields(
        self, existing_cols: Iterable[str]
    ) -> list[AddedFileColumn]:
        """Added ``File`` fields absent from ``existing_cols`` whose parent exists."""
        self.check_added_file_collisions()
        existing = set(existing_cols)
        return [
            info
            for db_name, info in self._index.added_files.items()
            if db_name not in existing
            and any(
                col.startswith(
                    f"{DEFAULT_DELIMITER.join(info.path[:-1])}{DEFAULT_DELIMITER}"
                )
                for col in existing
            )
        ]

    def has_inherited_file_field(self, path_or_db: str, field: str) -> bool:
        """Whether ``path_or_db`` resolves to an inherited ``File._ADDED_COLUMNS``
        field named ``field``."""
        try:
            db_col = self.to_db_col(path_or_db, allow_db=True)
        except SignalResolvingError:
            return False
        info = self._index.added_files.get(db_col)
        return info is not None and info.field == field

    @staticmethod
    def _is_file_type(typ: DataType) -> bool:
        inner, _ = unwrap_optional(typ)
        model = ModelStore.to_pydantic(inner)
        return model is not None and issubclass(model, File)

    @classmethod
    def _suggest_file_paths(cls, prefix: str, typ: DataType) -> list[str]:
        if cls._is_file_type(typ):
            return [prefix]
        if (layout := union_layout(typ)) is not None and layout.use_slots:
            if any(cls._is_file_type(arm) for arm in layout.arms):
                return [prefix]
            out: list[str] = []
            for arm in layout.arms:
                out.extend(
                    cls._suggest_file_paths(f"{prefix}.{arm_selector(arm)}", arm)
                )
            return out
        inner, _ = unwrap_optional(typ)
        if (model := ModelStore.to_pydantic(inner)) is not None:
            out = []
            for fname, finfo in model.model_fields.items():
                if finfo.annotation is not None:
                    out.extend(
                        cls._suggest_file_paths(f"{prefix}.{fname}", finfo.annotation)
                    )
            return out
        return []

    def file_export_targets(
        self, signal: str
    ) -> list[tuple[str, tuple[tuple[str, str | None], ...]]]:
        """Return ``[(arm_signal_path, presences), ...]`` for every ``File`` arm of
        ``signal``. Raises ``SignalResolvingError`` if missing, or
        ``DataChainParamsError`` (suggesting nested file subpaths) otherwise."""
        entry = self.resolve_node(signal)
        if entry is None:
            raise SignalResolvingError([signal], "is not found")
        signal_path = ".".join(entry.path)
        if self._is_file_type(entry.type_):
            return [(signal_path, entry.presences)]
        if (layout := union_layout(entry.type_)) is not None and layout.use_slots:
            assert entry.own_tag is not None
            targets = [
                (
                    f"{signal_path}.{arm_selector(arm)}",
                    (*entry.presences, (entry.own_tag, arm_selector(arm))),
                )
                for arm in layout.arms
                if self._is_file_type(arm)
            ]
            if targets:
                return targets
        suggestions = self._suggest_file_paths(signal_path, entry.type_)
        if suggestions:
            hint = ", ".join(f"'{s}'" for s in sorted(set(suggestions)))
            raise DataChainParamsError(
                f"Signal '{signal}' is not a file; did you mean {hint}?"
            )
        raise DataChainParamsError(f"Signal '{signal}' is not a file")

    def inherited_file_columns(self, field: str) -> set[str]:
        """DB column names of all inherited ``File`` fields named ``field``."""
        return {
            db_name
            for db_name, info in self._index.added_files.items()
            if info.field == field
        }

    def widen_file_partials(
        self, wide: "SignalSchema"
    ) -> "tuple[SignalSchema, dict[str, tuple[str, KeyPresence]]]":
        """Return a widened schema and ``{db_name: (field, presence)}`` for any
        narrower ``FilePartial`` signals missing added ``File`` fields present in
        ``wide``."""
        by_root: dict[str, dict[str, AddedFileColumn]] = {}
        for db_name, info in wide._index.added_files.items():
            by_root.setdefault(info.path[0], {})[db_name] = info
        if not by_root:
            return self, {}

        n_db = set(self._index.leaf_by_db)
        to_add: dict[str, tuple[str, KeyPresence]] = {}
        new_values = dict(self.values)
        for root, added_map in by_root.items():
            if root not in self.values or root not in wide.values:
                continue
            w_inner, _ = unwrap_optional(wide.values[root])
            _, n_opt = unwrap_optional(self.values[root])
            widened = (w_inner | None) if n_opt else w_inner
            n_cols = {
                DEFAULT_DELIMITER.join(p)
                for p in iter_field_columns(self.values[root], (root,))
            }
            w_cols = {
                DEFAULT_DELIMITER.join(p) for p in iter_field_columns(widened, (root,))
            }
            missing = w_cols - n_cols
            if not (missing and n_cols <= w_cols and missing <= added_map.keys()):
                continue
            root_add: dict[str, tuple[str, KeyPresence]] = {}
            for db_name in missing:
                info = added_map[db_name]
                parent_path = tuple(info.path[:-1])
                prefix = f"{DEFAULT_DELIMITER.join(parent_path)}{DEFAULT_DELIMITER}"
                parent = self._index.node_by_path.get(parent_path)
                owner = parent.child_owner if parent is not None else None
                if (
                    not _is_file_owner(owner, info.field)
                    or getattr(owner, "_partial_fingerprint", None) is None
                    or info.field in getattr(owner, "_excluded_file_fields", ())
                    or not any(c.startswith(prefix) for c in n_db)
                ):
                    root_add.clear()
                    break
                assert parent is not None
                root_add[db_name] = (info.field, parent.child_presence)
            if root_add:
                to_add.update(root_add)
                new_values[root] = widened
        return (SignalSchema(new_values), to_add) if to_add else (self, {})

    def pair_key(
        self, left_key: str, other: "SignalSchema", right_key: str
    ) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]] | None:
        """Pair a key's fields by name and its Optional-model presence."""
        left_columns, left_nodes, left_pres = self._key_entries(left_key)
        right_columns, right_nodes, right_pres = other._key_entries(right_key)
        if left_columns.keys() != right_columns.keys():
            return None
        pairs = [(column, right_columns[path]) for path, column in left_columns.items()]
        presence = [
            (left_pres.get(path), right_pres.get(path))
            for path in sorted(left_nodes | right_nodes)
        ]
        return pairs, presence

    def pair_compare_leaves(
        self,
        other: "SignalSchema",
        names: Sequence[str],
        right_names: Sequence[str],
    ) -> tuple[list[str] | None, list[str] | None]:
        """DB columns of each compared pair, matched by path below each signal;
        None when the shapes differ."""
        lsubs = [self._subtree_entries(ln, include_sys=False) for ln in names]
        rsubs = [other._subtree_entries(rn, include_sys=False) for rn in right_names]
        lcols: list[str] = []
        rcols: list[str] = []
        for (le, lsub), (re, rsub) in zip(lsubs, rsubs, strict=True):
            lnlen, rnlen = len(le.path), len(re.path)
            lp = {e.path[lnlen:]: (e.db_name, e.has_subtree) for e in lsub}
            rp = {e.path[rnlen:]: (e.db_name, e.has_subtree) for e in rsub}
            if {(k, sub) for k, (_, sub) in lp.items()} != {
                (k, sub) for k, (_, sub) in rp.items()
            }:
                return None, None
            for rel, (col, sub) in lp.items():
                if not sub:
                    lcols.append(col)
                    rcols.append(rp[rel][0])
        return lcols, rcols

    def pair_keys(
        self,
        on: Sequence[str],
        other: "SignalSchema",
        right_on: Sequence[str],
    ) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
        """Pair key columns by path below each key and Optional-model presence."""
        pairs: list[tuple[str, str]] = []
        presence: list[tuple[KeyPresence, KeyPresence]] = []
        for left_key, right_key in zip(on, right_on, strict=True):
            paired = self.pair_key(left_key, other, right_key)
            if paired is None:
                raise DataChainParamsError(
                    f"'on' key {left_key!r} and 'right_on' key {right_key!r} have "
                    "different fields; the key must have the same shape on both sides"
                )
            pairs.extend(paired[0])
            presence.extend(paired[1])
        return pairs, presence

    def common_keys(
        self, other: "SignalSchema"
    ) -> tuple[list[tuple[str, str]], list[tuple[KeyPresence, KeyPresence]]]:
        """Pair all common columns and Optional-model presence between two schemas."""
        presence: list[tuple[KeyPresence, KeyPresence]] = []
        other_columns = set(other._index.leaf_by_db)
        common_signals = [
            e.db_name for e in self._index.leaves if e.db_name in other_columns
        ]
        if not common_signals:
            raise DataChainParamsError("subtract(): no common columns")
        signals = list(zip(common_signals, common_signals, strict=False))
        drop: set[str] = set()
        extra_pairs: list[tuple[str, str]] = []
        for name in sorted(self.values.keys() & other.values.keys()):
            paired = self.pair_key(name, other, name)
            if paired is None or not paired[1]:
                continue
            kpath = tuple(name.split("."))
            klen = len(kpath)
            for schema in (self, other):
                for e in schema._index.entries_by_root.get(kpath[0], ()):
                    if not e.has_subtree and e.path[:klen] == kpath:
                        drop.add(e.db_name)
            extra_pairs.extend(paired[0])
            presence.extend(paired[1])
        if drop:
            signals = [(a, b) for a, b in signals if a not in drop] + extra_pairs
        return signals, presence

    def pair_diff_keys(
        self,
        other: "SignalSchema",
        on: Sequence[str],
        right_on: Sequence[str],
    ) -> tuple[list[str], list[str], list[tuple[KeyPresence, KeyPresence]]]:
        """Pair diff key columns and Optional-model presences across two schemas."""
        lcols: list[str] = []
        rcols: list[str] = []
        presence: list[tuple[KeyPresence, KeyPresence]] = []
        for lk, rk in zip(on, right_on, strict=True):
            paired = self.pair_key(lk, other, rk)
            if paired is not None:
                lcols.extend(a for a, _ in paired[0])
                rcols.extend(b for _, b in paired[0])
                presence.extend(paired[1])
                continue
            lc, _, _ = self._key_entries(lk)
            rc, _, _ = other._key_entries(rk)
            if len(lc) == len(rc):
                lcols.extend(lc.values())
                rcols.extend(rc.values())
            else:
                lcols.extend(
                    e.db_name for e in self._subtree_entries(lk)[1] if not e.has_subtree
                )
                rcols.extend(
                    e.db_name
                    for e in other._subtree_entries(rk)[1]
                    if not e.has_subtree
                )
        return lcols, rcols, presence

    def reject_union_keys(self, method: str, *paths: str) -> None:
        """Raise when a diff key touches a multi-arm union: the comparison runs over
        its columns, and an inactive arm's NULL has no order."""
        for path in paths:
            entry = self.resolve_node(path)
            if entry is None:
                continue
            if entry.multiarm_root is not None:
                msg = (
                    f"a Union cannot be a {method}() key: its inactive arms are NULL"
                    " and never compare equal; key on another column"
                )
                raise DataChainColumnError(entry.multiarm_root, msg)
            kpath = entry.path
            klen = len(kpath)
            for e in self._index.entries_by_root.get(kpath[0], ()):
                if e.has_subtree and e.path[:klen] == kpath and e.multiarm_root:
                    msg = (
                        f"a Union cannot be a {method}() key: its inactive arms are"
                        " NULL and never compare equal; key on another column"
                    )
                    raise DataChainColumnError(".".join(e.path), msg)

    @staticmethod
    def _field_type(cur: DataType, name: str) -> "DataType | None":
        """Annotation of model field ``name`` on ``cur`` (unwrapping Optional), or
        None when ``cur`` is not a model or has no such field."""
        fr = ModelStore.to_pydantic(unwrap_optional(cur)[0])
        if fr is None or name not in fr.model_fields:
            return None
        return fr.model_fields[name].annotation  # type: ignore[return-value]

    def _select_union_arm(
        self, layout: "UnionLayout", segment: str
    ) -> tuple[int | None, DataType | None, int]:
        """The single arm ``segment`` selects, by arm type name (consumes it) or a
        model field name (does not). An arm name wins; an ambiguous field raises.
        Returns ``(index, arm, consumed)``; index None when nothing matches."""
        # an arm name is exact and unique, so it wins over any field of that name
        for idx, arm in enumerate(layout.arms):
            if arm_selector(arm) == segment:
                return idx, arm, 1
        matches = [
            (idx, arm, 0)
            for idx, arm in enumerate(layout.arms)
            if (fr := ModelStore.to_pydantic(arm)) is not None
            and segment in fr.model_fields
        ]
        if len(matches) > 1:
            names = ", ".join(arm_selector(arm) for _, arm, _ in matches)
            raise SignalResolvingError(
                [segment],
                f"is ambiguous across union arms ({names}); reference it with a "
                "type-qualified path like '<signal>.<ArmType>' or "
                "'<signal>.<ArmType>.<field>'",
            )
        if matches:
            return matches[0]
        return None, None, 0

    @staticmethod
    def _dunder_splits(rem: str) -> "Iterator[tuple[str, str]]":
        """Yield ``(head, tail)`` splitting ``rem`` on ``__``, longest head first."""
        yield rem, ""
        step = len(DEFAULT_DELIMITER)
        idx = len(rem)
        while (pos := rem.rfind(DEFAULT_DELIMITER, 0, idx)) > 0:
            yield rem[:pos], rem[pos + step :]
            idx = pos

    def resolve_arm_path(self, path: str, *, allow_dunder: bool = False) -> str | None:
        """Validate + normalize a readable arm path, e.g. ``block.name`` ->
        ``block.Text.name`` (arms are stored under their type name). Dotted by
        default; ``allow_dunder=True`` also resolves ``__``-joined Column refs.
        None when not a multi-arm union arm; raises on an ambiguous field."""
        if path in self.values:
            return None
        if "." in path:
            sep = "."
            root, _, rem = path.partition(".")
            roots = [(root, rem)] if root in self.values and rem else []
        elif allow_dunder and DEFAULT_DELIMITER in path:
            sep = DEFAULT_DELIMITER
            step = len(DEFAULT_DELIMITER)
            roots = sorted(
                (
                    (r, path[len(r) + step :])
                    for r in self.values
                    if path.startswith(r + DEFAULT_DELIMITER)
                ),
                key=lambda item: len(item[0]),
                reverse=True,
            )
        else:
            return None

        def walk(cur: DataType, rem: str, out: list[str], rewrote: bool) -> str | None:
            if not rem:
                return ".".join(out) if rewrote else None
            if sep == ".":
                seg, _, tail = rem.partition(".")
                splits: Iterable[tuple[str, str]] = ((seg, tail),)
            else:
                splits = self._dunder_splits(rem)
            layout = union_layout(cur)
            if layout is not None and layout.use_slots:
                for seg, tail in splits:
                    idx, arm, consumed = self._select_union_arm(layout, seg)
                    if idx is None or arm is None:
                        continue
                    nxt_rem = tail if consumed else rem
                    if (
                        res := walk(arm, nxt_rem, [*out, arm_selector(arm)], True)
                    ) is not None:
                        return res
                return None
            for seg, tail in splits:
                if (nxt := self._field_type(cur, seg)) is not None and (
                    res := walk(nxt, tail, [*out, seg], rewrote)
                ) is not None:
                    return res
            return None

        for root, rem in roots:
            if (res := walk(self.values[root], rem, [root], False)) is not None:
                return res
        return None

    def to_db_col(self, name: str | Column, *, allow_db: bool = False) -> str:
        """Readable signal/arm path -> DB column name, e.g. ``block.name`` ->
        ``block__Text__name`` (arm stored under its type name)."""
        if (entry := self.resolve_node(name, allow_db=allow_db)) is not None:
            return entry.db_name
        return ColumnMeta.to_db_name(_ref_name(name))

    def multiarm_root_error(
        self, name: str | Column, *, allow_db: bool = False
    ) -> "DataChainColumnError | None":
        """Error for referencing a signal that has no single column — a multi-arm
        union or an Optional model — by its root name; None if ``name`` is fine."""
        entry = self.resolve_node(name, allow_db=allow_db)
        if entry is None or (layout := union_layout(entry.type_)) is None:
            return None
        raw = _ref_name(name)
        if layout.use_slots:
            hint = (
                "a multi-arm Union signal has no single column; reference "
                "a specific arm (e.g. C('col.int')) or a scalar key instead"
            )
        else:
            hint = (
                "an Optional model signal has no single column; reference "
                "a nested field (e.g. C('addr.city')) or use func.isnone"
            )
        return DataChainColumnError(raw, hint)

    def order_by_column(
        self, db_col: str, *, descending: bool = False
    ) -> ColumnExpr | None:
        """Order-by expression for a nullable column with explicit ``NULLS LAST``
        (SQLite sorts NULLs first otherwise). None when ``db_col`` isn't nullable."""
        try:
            anno = self.get_column_type(db_col, allow_db=True)
        except SignalResolvingError:
            return None
        if not self.is_nullable_column(db_col, anno, allow_db=True):
            return None
        col = Column(db_col)
        return nulls_last(desc(col) if descending else asc(col))

    def enrich_expr_types(self, expr: "ColumnExpr") -> "ColumnExpr":
        """Rebuild a ColumnExpr expression with typed columns from the schema.

        dc.C("col") creates untyped columns (NullType). This method rebuilds the
        expression tree replacing them with typed columns so SQLAlchemy propagates
        types correctly through operators.
        """
        sql_types = self._leaf_sql_types

        def replace_col(node: Any, **_kw: Any) -> Column | None:
            # readable arm path (C("block.name")) -> arm-qualified column
            if not isinstance(node, Column):
                return None
            entry = self.resolve_node(node)
            if entry is not None and not entry.has_subtree:
                col = Column(entry.db_name, sql_types[entry.path])
                col.signal_name = ".".join(entry.path)
                return col
            if (err := self.multiarm_root_error(node)) is not None:
                raise err
            return None

        return rebuild_expr(expr, replace_col)

    @staticmethod
    def optionalize(py_type: DataType, nullable: bool) -> DataType:
        """Wrap a derived/result column type as ``Optional[T]`` when it may hold
        NULL, so the persisted schema stays nullable and None round-trips."""
        return (py_type | None) if nullable else py_type  # type: ignore[return-value]

    def expr_is_nullable(
        self,
        expr: "ColumnExpr",
        *,
        use_schema: bool = False,
        memo: dict[int, bool] | None = None,
        is_col_nullable: Callable[[Column], bool] | None = None,
    ) -> bool:
        """Whether ``expr`` can evaluate to SQL NULL, walking the DAG in O(|DAG|)."""
        if is_col_nullable is not None:
            return _ast_expr_is_nullable(expr, is_col_nullable, memo=memo)
        if not use_schema:
            return _ast_expr_is_nullable(expr, memo=memo)

        def _default_col_nullable(node: Column) -> bool:
            if getattr(node.type, "dc_nullable", False):
                return True
            entry = self.resolve_node(node)
            return (
                entry is not None
                and not entry.has_subtree
                and self.is_nullable_column(node, entry.type_)
            )

        return _ast_expr_is_nullable(expr, _default_col_nullable, memo=memo)

    def is_nullable_for_target(
        self, expr: Any, target_pres: tuple[tuple[str, str | None], ...]
    ) -> bool:
        """Whether ``expr`` may evaluate to NULL on rows where ``target_pres`` holds."""

        def _col_nullable(col: str | Column) -> bool:
            entry = self.resolve_node(col)
            if entry is not None and not entry.has_subtree:
                _, is_opt = unwrap_optional(entry.type_)
                return is_opt or (
                    len(entry.presences) > len(target_pres)
                    or target_pres[: len(entry.presences)] != entry.presences
                )
            return isinstance(col, Column) and getattr(col.type, "dc_nullable", False)

        if isinstance(expr, Func):
            return expr.can_evaluate_null(self, col_nullable=_col_nullable)
        return isinstance(expr, ColumnExpr) and self.expr_is_nullable(
            expr, use_schema=True, is_col_nullable=_col_nullable
        )

    def group_by(
        self,
        partition_by: Sequence[str],
        new_column: Sequence[Column],
        column_types: Mapping[str, DataType] | None = None,
    ) -> "SignalSchema":
        schema = self.to_partial(*partition_by)

        vals = {
            c.name: column_types[c.name]
            if column_types and c.name in column_types
            else self.optionalize(
                sql_to_python(c), getattr(c.type, "dc_nullable", False)
            )
            for c in new_column
        }
        res = SignalSchema(schema.values | vals)
        res.validate_physical_columns()
        return res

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

        leaf_signals = set(self._index.leaf_paths)
        keep = set(leaf_signals)
        leaves_by_root = self._index.leaves_by_root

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

            entry = self.resolve_node(signal, allow_db=False)
            if entry is None or entry.is_sentinel:
                raise SignalRemoveError(
                    signal.split("."),
                    "select_except() error - the signal does not exist",
                )
            if not entry.has_subtree:
                keep.discard(".".join(entry.path))
            else:
                prefix = f"{'.'.join(entry.path)}."
                keep.difference_update(
                    s
                    for s in leaves_by_root.get(entry.path[0], ())
                    if s == signal or s.startswith(prefix)
                )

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

    def _resolve_mutate_target(
        self, name: str
    ) -> tuple[SchemaEntry | None, str, tuple[str, ...]]:
        if name in self.values or not C.is_nested(name):
            return None, name, (name,)
        entry = self.resolve_node(C(name))
        if entry is None:
            if (err := self.multiarm_root_error(C(name))) is not None:
                raise err
            raise ValueError(
                f"Creating new nested columns directly is not allowed: {name}"
            )
        if entry.is_sentinel:
            raise DataChainColumnError(
                name, f"cannot mutate internal _type_tag column '{name}'"
            )
        if entry.has_subtree:
            raise ValueError(
                f"Mutating nested model or union column directly is not allowed: {name}"
            )
        return entry, entry.db_name, entry.path

    def _resolve_mutate_column(
        self,
        name: str,
        value: Column,
        new_values: dict[str, DataType],
        written_tops: set[str],
        renamed: set[str],
        touched: list[tuple[str, ...]],
        method: str,
    ) -> Column:
        src_entry = self.resolve_node(value)
        if src_entry is None:
            if (err := self.multiarm_root_error(value)) is not None:
                raise err
            raise SignalResolvingError([_ref_name(value)], "is not found")
        if src_entry.is_sentinel:
            raise SignalResolvingError(
                [_ref_name(value)],
                "is an internal _type_tag column and cannot be selected",
            )
        if len(src_entry.path) == 1:
            src_name = src_entry.path[0]
            if src_name in renamed:
                raise DataChainColumnError(
                    src_name,
                    f"cannot rename '{src_name}' multiple times in the same {method}",
                )
            renamed.add(src_name)
            touched.append((src_name,))
            if src_name not in written_tops:
                del new_values[src_name]
            new_values[name] = self.values[src_name]
        else:
            if src_entry.has_subtree and src_entry.enclosing_tag is not None:
                raise DataChainColumnError(
                    _ref_name(value),
                    f"cannot copy '{'.'.join(src_entry.path)}' out of an "
                    "optional or union parent",
                )
            new_values[name] = self.optionalize(
                src_entry.type_, src_entry.enclosing_tag is not None
            )
        col = Column(src_entry.db_name)
        col.signal_name = ".".join(src_entry.path)
        return col

    def mutate_with_targets(
        self,
        args_map: Mapping[str, Any],
        *,
        method: str = "mutate()",
        check_types: bool = False,
    ) -> "tuple[SignalSchema, list[tuple[str, SchemaEntry | None, str, Any]]]":
        from sqlalchemy.sql.sqltypes import NullType

        new_values = self.values.copy()
        primitives = (bool, str, int, float)
        written_tops = {
            name for name in args_map if name in self.values or not C.is_nested(name)
        }
        renamed: set[str] = set()
        seen_targets: dict[str, str] = {}
        touched: list[tuple[str, ...]] = []
        specs: list[tuple[str, SchemaEntry | None, str, Any]] = []

        for name, value in args_map.items():
            validate_signal_name(name)
            target_entry, target_db, target_path = self._resolve_mutate_target(name)
            if (prev_name := seen_targets.get(target_db)) is not None:
                raise DataChainColumnError(
                    name,
                    f"cannot target '{target_db}' multiple times "
                    f"(via '{prev_name}' and '{name}') in {method}",
                )
            seen_targets[target_db] = name
            touched.append(target_path)

            resolved = value
            if isinstance(value, Column):
                resolved = self._resolve_mutate_column(
                    name, value, new_values, written_tops, renamed, touched, method
                )
            elif isinstance(value, Func):
                result_type = value.get_result_type(self)
                new_values[name] = self.optionalize(
                    result_type, value.is_nullable_result(self, result_type)
                )
            elif isinstance(value, primitives):
                val = literal(value)
                val.type = python_to_sql(type(value))()
                new_values[name] = sql_to_python(val)
            elif isinstance(value, ColumnExpr):
                enriched = self.enrich_expr_types(value)
                if check_types and isinstance(enriched.type, NullType):
                    raise DataChainColumnError(
                        name, f"{method} cannot infer type for expression {value}"
                    )
                resolved = enriched
                new_values[name] = self.optionalize(
                    sql_to_python(enriched),
                    self.expr_is_nullable(enriched),
                )
            elif check_types:
                raise DataChainColumnError(
                    name,
                    f"{method} value has type {type(value)} but expected "
                    "bool, str, int, float, Column, Func, or ColumnExpr",
                )
            else:
                new_values[name] = value

            if target_entry is not None:
                current_type = target_entry.type_
                target_inner, target_is_opt = unwrap_optional(current_type)
                val_inner, _ = unwrap_optional(new_values[name])
                val_nullable = self.is_nullable_for_target(
                    resolved, target_entry.presences
                )
                if val_inner != target_inner or (val_nullable and not target_is_opt):
                    raise ValueError(
                        f"Altering nested column type is not allowed: {name}, "
                        f"current type: {current_type}, new type: {new_values[name]}"
                    )
                del new_values[name]
            specs.append((name, target_entry, target_db, resolved))

        for p1 in touched:
            for p2 in touched:
                if len(p1) < len(p2) and p2[: len(p1)] == p1:
                    raise DataChainColumnError(
                        p1[0],
                        f"cannot modify both '{'.'.join(p1)}' and "
                        f"'{'.'.join(p2)}' in the same {method}",
                    )

        res = SignalSchema(new_values)
        res.validate_physical_columns()
        return res, specs

    def mutate(self, args_map: dict) -> "SignalSchema":
        return self.mutate_with_targets(args_map)[0]

    def clone_without_sys_signals(self) -> "SignalSchema":
        if "sys" not in self.values:
            return self
        return SignalSchema({k: v for k, v in self.values.items() if k != "sys"})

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
            right_schema.validate_physical_columns()
        left_db = set(self._index.leaf_by_db)
        right_by_root: dict[str, set[str]] = {}
        for e in right_schema._index.leaves:
            right_by_root.setdefault(e.path[0], set()).add(e.db_name)

        from datachain.query.schema import merge_root_mapping

        used_roots = {self._extract_root(k) for k in self.values}
        right_roots = list(
            dict.fromkeys(self._extract_root(k) for k in right_schema.values)
        )
        roots = merge_root_mapping(
            used_roots,
            right_roots,
            rname,
            should_rename=lambda root: bool(right_by_root.get(root, {root}) & left_db),
            conflict=lambda root, target: bool(
                {target + col[len(root) :] for col in right_by_root.get(root, {root})}
                & left_db
            ),
        )

        def merged_name(name: str) -> str:
            root, sep, tail = name.partition(".")
            return roots[root] + sep + tail

        merged = {k: _nullable(t, left_nullable) for k, t in self.values.items()}
        merged.update((merged_name(k), t) for k, t in right_schema.values.items())

        res = SignalSchema(merged)
        res.validate_physical_columns()

        # Flatten after renaming. A trailing underscore in a root overlaps
        # the DB delimiter, including on a model's _type_tag. Leaves go last,
        # so a model node never shadows a column of the same DB name.
        flat = sorted(right_schema.get_flat_tree(), key=lambda node: not node[2])
        renames = {
            DEFAULT_DELIMITER.join(path): DEFAULT_DELIMITER.join(
                [roots[path[0]], *path[1:]]
            )
            for path, _, _, _ in flat
        }
        return res, renames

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

    @cached_property
    def _index(self) -> _SchemaIndex:
        return _build_schema_index(self.tree)

    def get_flat_tree(
        self,
        include_hidden: bool = True,
        include_sys: bool = True,
        include_sentinels: bool = True,
    ) -> Iterator[tuple[list[str], DataType, bool, int]]:
        for entry in self._index.entries:
            if not include_sys and entry.is_sys:
                continue
            if not include_sentinels and entry.is_sentinel:
                continue
            if not include_hidden and entry.is_hidden:
                continue
            yield list(entry.path), entry.type_, entry.has_subtree, entry.depth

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
            col_type = SignalSchema.type_to_str(type_)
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

    def validate_physical_columns(self) -> None:
        """Raise when two signals map to the same physical DB column."""
        seen: dict[str, str] = {}
        for e in self._index.leaves:
            display = ".".join(e.path[:-1]) if e.is_sentinel else ".".join(e.path)
            if e.db_name in seen:
                raise DataChainColumnError(
                    display,
                    f"maps to the same export column as '{seen[e.db_name]}'; "
                    "rename one of the columns",
                )
            seen[e.db_name] = display

    def __or__(self, other):
        new_values = dict(self.values)
        existing_roots = {self._extract_root(k) for k in new_values}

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
            if root in existing_roots:
                raise DataChainColumnError(
                    name,
                    "signal root already exists in schema",
                )

            new_values[name] = new_type
            existing_roots.add(root)

        res = self.__class__(new_values)
        res.validate_physical_columns()
        return res

    def __contains__(self, name: str):
        return name in self.values

    @staticmethod
    def type_to_str(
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

        selections: dict[str, dict[str, Any] | None] = {}

        def _validate_and_split_path(column: str) -> list[str]:
            if (entry := self.resolve_node(column, allow_db=False)) is not None:
                if entry.is_sentinel:
                    raise SignalSchemaError(
                        f"Internal _type_tag column '{column}' cannot be selected"
                    )
                return list(entry.path)
            parts = column.split(".")
            if parts[0] in self.tree:
                curr_type, curr_tree = self.tree[parts[0]]
                for part in parts[1:]:
                    if curr_tree is None:
                        break
                    if (node := curr_tree.get(part)) is None:
                        inner, _ = unwrap_optional(curr_type)
                        if (parent_model := ModelStore.to_pydantic(inner)) is not None:
                            raise SignalSchemaError(
                                f"Field {part} not found in custom type "
                                f"{parent_model.__name__}"
                            )
                        break
                    curr_type, curr_tree = node
            raise SignalSchemaError(f"Column {column} not found in the schema")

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

            field_types: dict[str, Any] = {}
            all_unchanged = len(selection) == len(model.model_fields)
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
                if partial_type != field_type:
                    all_unchanged = False
                if field_info.is_required():
                    field_types[field_name] = partial_type
                else:
                    field_types[field_name] = (partial_type, field_info.default)

            # Check if all signals under this model are covered unchanged
            # We don't need to do partial model in that case
            if all_unchanged:
                return base_type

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
                            and _is_file_owner(model, fname)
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
