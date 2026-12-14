import hashlib
import re
import types
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)

import sqlalchemy
from pydantic.fields import FieldInfo

from datachain import json
from datachain.func import literal
from datachain.lib.convert.flatten import flatten_value
from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    NULLABLE_SCALARS,
    TYPE_TAG_FIELD,
    DataModel,
    arm_selector,
    is_mapping_annotation,
    is_sequence_annotation,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import (
    SignalSchema,
    SignalSchemaError,
    create_feature_model,
)
from datachain.lib.utils import DataChainColumnError
from datachain.query.dataset import (
    UnionSchemaMismatchError,
    _added_file_column_expr,
    _key_present,
)
from datachain.query.schema import DEFAULT_DELIMITER, Column
from datachain.sql.types import JSON, Array, Binary, DateTime, SQLType

if TYPE_CHECKING:
    from pydantic import BaseModel

    from .datachain import DataChain

T = TypeVar("T", bound="DataChain")


@dataclass
class _Side:
    add: dict[str, Any] = field(default_factory=dict)


_NO_WIDENED_MATCH = object()
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _inherited_added(model: "type[BaseModel]") -> set[str]:
    if not issubclass(model, File):
        return set()
    return {
        f
        for f in File._ADDED_COLUMNS
        if f in model.model_fields and model._inherits_added_field(f)
    }


def _default_fp(default: Any) -> tuple[Any, ...]:
    if default is ...:
        return ("required",)
    if isinstance(default, FieldInfo):
        if default.is_required():
            return ("required",)
        if (factory := default.default_factory) is not None:
            qual = getattr(factory, "__qualname__", repr(factory))
            mod = getattr(factory, "__module__", "")
            return (
                ("factory", mod, qual, id(factory))
                if "<lambda>" in qual
                else ("factory", mod, qual)
            )
        val = default.default
    else:
        val = default
    return ("default", type(val).__qualname__, repr(val))


def _compat_versions_of(model: "type[BaseModel]") -> tuple[Any, ...]:
    compat = getattr(model, "_compat_versions", ())
    if hasattr(compat, "default"):
        compat = compat.default
    return tuple(compat) if isinstance(compat, (tuple, list, set, frozenset)) else ()


def _is_compat_version_pair(
    l_model: "type[BaseModel]", r_model: "type[BaseModel]"
) -> bool:
    l_name, r_name = ModelStore.get_name(l_model), ModelStore.get_name(r_model)
    l_base, l_ver = ModelStore.parse_name_version(l_name)
    r_base, r_ver = ModelStore.parse_name_version(r_name)
    if l_base == r_base and l_ver != r_ver:
        return True
    l_compat = _compat_versions_of(l_model)
    r_compat = _compat_versions_of(r_model)
    return (
        r_model in l_compat
        or l_model in r_compat
        or any(ModelStore.get_name(c) == r_name for c in l_compat)
        or any(ModelStore.get_name(c) == l_name for c in r_compat)
    )


def _field_default(field_info: FieldInfo) -> tuple[bool, Any]:
    """Return `(has_default, default_value)` for a model field."""
    if field_info.is_required():
        return False, None
    try:
        val = field_info.get_default(call_default_factory=True)
    except (TypeError, ValueError):
        return False, None
    if val is None and not unwrap_optional(field_info.annotation)[1]:
        return False, None
    return True, val


def _collect_models(
    anno: Any,
    out: "dict[str, type[BaseModel]]",
    _seen: set[int] | None = None,
) -> bool:
    """Populate `out` with all nested models; return False on internal name conflict."""
    inner, _ = unwrap_optional(anno)
    if (m := ModelStore.to_pydantic(inner)) is not None:
        seen = set() if _seen is None else _seen
        if id(m) in seen:
            return True
        seen.add(id(m))
        mname = ModelStore.get_name(m)
        if mname in out and not _same_type(out[mname], m):
            return False
        out[mname] = m
        return all(
            _collect_models(fi.annotation, out, seen) for fi in m.model_fields.values()
        )
    if get_origin(anno) is not None:
        return all(_collect_models(arg, out, _seen) for arg in get_args(anno))
    return True


def _same_origin_type(
    t1: Any, t2: Any, o1: Any, o2: Any, seen: set[tuple[int, int]] | None
) -> bool:
    if o1 is Literal and o2 is Literal:
        return {(type(v), v) for v in get_args(t1)} == {
            (type(v), v) for v in get_args(t2)
        }
    if o1 in (Union, types.UnionType) and o2 in (Union, types.UnionType):
        a1, a2 = list(get_args(t1)), list(get_args(t2))
        if len(a1) != len(a2):
            return False
        remaining = list(a2)
        for x in a1:
            idx = next(
                (i for i, y in enumerate(remaining) if _same_type(x, y, seen)), None
            )
            if idx is None:
                return False
            remaining.pop(idx)
        return True
    if o1 != o2:
        return False
    args1, args2 = get_args(t1), get_args(t2)
    return len(args1) == len(args2) and all(
        _same_type(x, y, seen) for x, y in zip(args1, args2, strict=True)
    )


def _same_type(t1: Any, t2: Any, _seen: set[tuple[int, int]] | None = None) -> bool:
    """Compare two annotations structurally across containers, unions, and models."""
    if t1 == t2:
        return True
    while get_origin(t1) is Annotated:
        t1 = get_args(t1)[0]
    while get_origin(t2) is Annotated:
        t2 = get_args(t2)[0]
    o1, o2 = get_origin(t1), get_origin(t2)
    if o1 is not None or o2 is not None:
        return _same_origin_type(t1, t2, o1, o2, _seen)
    m1, m2 = ModelStore.to_pydantic(t1), ModelStore.to_pydantic(t2)
    if m1 is None or m2 is None:
        return False
    pair = (id(m1), id(m2))
    seen = set() if _seen is None else _seen
    if pair in seen:
        return True
    seen.add(pair)
    try:
        return (
            ModelStore.get_name(m1) == ModelStore.get_name(m2)
            and m1.model_fields.keys() == m2.model_fields.keys()
            and set(getattr(m1, "_hidden_fields", ()))
            == set(getattr(m2, "_hidden_fields", ()))
            and set(getattr(m1, "_excluded_file_fields", ()))
            == set(getattr(m2, "_excluded_file_fields", ()))
            and _inherited_added(m1) == _inherited_added(m2)
            and all(
                _same_type(
                    m1.model_fields[k].annotation,
                    m2.model_fields[k].annotation,
                    seen,
                )
                for k in m1.model_fields
            )
        )
    finally:
        seen.discard(pair)


def _type_fp(t: Any) -> Any:
    while get_origin(t) is Annotated:
        t = get_args(t)[0]
    origin = get_origin(t)
    if origin is Literal:
        return [
            "Literal",
            sorted([type(v).__qualname__, repr(v)] for v in get_args(t)),
        ]
    if origin in (Union, types.UnionType):
        return ["Union", sorted((_type_fp(a) for a in get_args(t)), key=repr)]
    if origin is not None:
        return [
            getattr(origin, "__qualname__", repr(origin)),
            [_type_fp(a) for a in get_args(t)],
        ]
    if (m := ModelStore.to_pydantic(t)) is not None:
        return [
            "Model",
            ModelStore.get_name(m),
            sorted([k, _type_fp(fi.annotation)] for k, fi in m.model_fields.items()),
            sorted(getattr(m, "_hidden_fields", ())),
            sorted(getattr(m, "_excluded_file_fields", ())),
        ]
    return getattr(t, "__qualname__", repr(t))


def _widened_model_fingerprint(
    field_defs: Mapping[str, tuple[Any, Any]],
    hidden_fields: Sequence[str],
    *,
    base: type | None = None,
    excluded_added_fields: Sequence[str] = (),
) -> str:
    payload: dict[str, Any] = {
        "fields": [
            {"name": k, "fp": _type_fp(anno), "default": list(_default_fp(default))}
            for k, (anno, default) in sorted(field_defs.items())
        ],
        "hidden": sorted(set(hidden_fields)),
    }
    if excluded_added_fields:
        payload["excluded"] = sorted(set(excluded_added_fields))
    if base is not None and base is not DataModel:
        payload["base"] = [ModelStore.get_name(base), ModelStore.get_module(base)]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=repr).encode()
    ).hexdigest()


class _UnionSchemaWidener:
    """Align compatible schemas for ``union()`` and ``delta`` by promoting ``T`` to
    ``Optional[T]`` and projecting typed SQL ``NULL``s for additive ``Optional``
    top-level signals and nested ``DataModel`` fields.
    """

    def __init__(
        self,
        dialect: Any,
        *,
        in_collection: bool = False,
        used_models: "dict[str, type[BaseModel]] | None" = None,
    ) -> None:
        self.dialect = dialect
        self.sides: tuple[_Side, _Side] = (_Side(), _Side())
        self._in_collection = in_collection
        self._used_models: dict[str, type[BaseModel]] = (
            {} if used_models is None else used_models
        )
        self._schemas: tuple[SignalSchema, SignalSchema] | None = None
        self._db_cols: tuple[set[str], set[str]] = (set(), set())
        self._coll_defaults: tuple[
            list[tuple[tuple[str, ...], Any]], list[tuple[tuple[str, ...], Any]]
        ] = ([], [])

    def _models_conflict(self, candidate: Any) -> bool:
        cand_models: dict[str, type[BaseModel]] = {}
        if not _collect_models(candidate, cand_models):
            return True
        return any(
            name in self._used_models and not _same_type(self._used_models[name], m)
            for name, m in cand_models.items()
        )

    def _record_models(self, anno: Any) -> None:
        _collect_models(anno, self._used_models)

    def _clone_for_conflict(self, model: "type[BaseModel]") -> "type[BaseModel]":
        hidden = list(getattr(model, "_hidden_fields", []))
        excluded = list(getattr(model, "_excluded_file_fields", ()))
        base: type[BaseModel] | None = next(
            (
                cls
                for cls in model.__mro__[1:]
                if cls is not DataModel and issubclass(cls, DataModel)
            ),
            None,
        )
        field_defs = {k: (fi.annotation, fi) for k, fi in model.model_fields.items()}
        if base is not None and issubclass(base, File):
            for added_field in _inherited_added(model):
                if added_field in field_defs and added_field in base.model_fields:
                    del field_defs[added_field]
        base_name, _ = ModelStore.parse_name_version(ModelStore.get_name(model))
        base_name = re.sub(r"Widened_[0-9a-f]{10}$", "", base_name) or base_name
        fp = _widened_model_fingerprint(
            field_defs, hidden, base=base, excluded_added_fields=excluded
        )
        widened_base_name = f"{base_name}Widened_{fp[:10]}"
        existing = ModelStore.get(widened_base_name, 1)
        if existing is not None and self._model_matches(
            existing,
            {k: fi.annotation for k, fi in model.model_fields.items()},
            hidden,
            base=base,
            excluded=excluded,
            expected_inherited=_inherited_added(model),
            expected_defaults=field_defs,
        ):
            self._record_models(existing)
            return existing
        created = create_feature_model(
            f"{widened_base_name}@v1",
            field_defs,
            base=base,
            hidden_fields=hidden,
            excluded_added_fields=excluded or None,
            module=ModelStore.get_module(model),
        )
        self._record_models(created)
        return created

    def _resolve_one_sided_conflicts(
        self, side: _Side, path: tuple[str, ...], name: str, typ: Any
    ) -> Any:
        if not self._models_conflict(typ):
            self._record_models(typ)
            return typ
        inner, is_opt = unwrap_optional(typ)
        if (m := ModelStore.to_pydantic(inner)) is not None:
            renamed = self._clone_for_conflict(m)
            if is_opt and arm_selector(m) != arm_selector(renamed):
                tag_name = DEFAULT_DELIMITER.join((*path, name, TYPE_TAG_FIELD))
                tag_expr: Any = sqlalchemy.case(
                    (
                        _key_present(None, (tag_name, None)),
                        literal(arm_selector(renamed)),
                    ),
                    else_=sqlalchemy.null(),
                )
                tag_expr.type = SQLType.as_nullable(python_to_sql(str))
                side.add[tag_name] = tag_expr
            return (renamed | None) if is_opt else renamed
        return typ

    def _can_synthesize_added_file_col(
        self,
        side_idx: int,
        path: tuple[str, ...],
        field_name: str,
    ) -> bool:
        if (
            self._in_collection
            or self._schemas is None
            or field_name not in File._ADDED_COLUMNS
        ):
            return False
        wide_owner = self._schemas[1 - side_idx].file_owner(path, field_name)
        narrow_owner = self._schemas[side_idx].file_owner(path, field_name)
        if (
            wide_owner is None
            or narrow_owner is None
            or getattr(narrow_owner, "_partial_fingerprint", None) is None
            or field_name in getattr(narrow_owner, "_excluded_file_fields", ())
        ):
            return False
        parent_prefix = DEFAULT_DELIMITER.join(path) + DEFAULT_DELIMITER
        return any(c.startswith(parent_prefix) for c in self._db_cols[side_idx])

    def _typed_null_expr(self, col: Column) -> Any:
        col_type = col.type
        if (
            isinstance(col_type, SQLType)
            and not getattr(col_type, "dc_nullable", False)
            and self.dialect.name != "sqlite"
        ):
            return sqlalchemy.literal(
                col_type.default_value(self.dialect), type_=col_type
            )
        return sqlalchemy.cast(sqlalchemy.null(), col_type)

    @staticmethod
    def _leaf_cols(
        path: tuple[str, ...],
        name: str,
        typ: Any,
        *,
        include_sentinels: bool,
    ) -> list[tuple[str, Column]]:
        cols = cast(
            "list[Column]",
            SignalSchema({name: typ}).db_signals(
                as_columns=True, include_sentinels=include_sentinels
            ),
        )
        db_prefix = f"{DEFAULT_DELIMITER.join(path)}{DEFAULT_DELIMITER}" if path else ""
        return [(f"{db_prefix}{c.name}", c) for c in cols]

    def _project_nulls(
        self, side: _Side, path: tuple[str, ...], name: str, typ: Any
    ) -> None:
        for db_name, col in self._leaf_cols(path, name, typ, include_sentinels=True):
            side.add[db_name] = self._typed_null_expr(col)

    def _default_literal_expr(self, val: Any, col_type: Any) -> Any:
        from datachain.data_storage.codec import check_value, encode_json, to_jsonable

        is_sqlite = self.dialect.name == "sqlite"
        if isinstance(col_type, Array):
            val = check_value(col_type, json_array_text=not is_sqlite)(val)
            return sqlalchemy.literal(val, type_=col_type)
        if isinstance(col_type, JSON):
            val = to_jsonable(val) if is_sqlite else encode_json(val)
            return sqlalchemy.literal(val, type_=col_type)
        if isinstance(col_type, Binary) and not is_sqlite and isinstance(val, bytes):
            return sqlalchemy.type_coerce(sqlalchemy.func.unhex(val.hex()), col_type)
        if (
            isinstance(col_type, DateTime)
            and not is_sqlite
            and isinstance(val, datetime)
        ):
            ts = (
                val.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")
                if val.tzinfo is not None
                else val.strftime("%Y-%m-%d %H:%M:%S.%f")
            )
            return sqlalchemy.cast(sqlalchemy.literal(ts), col_type)
        return sqlalchemy.literal(val, type_=col_type)

    def _materialize_collection_defaults(
        self,
        db_name: str,
        col_type: Any,
        defaults: Sequence[tuple[tuple[str, ...], Any]],
        *,
        is_mapping: bool,
    ) -> Any:
        from datachain.data_storage.codec import to_jsonable

        col = Column(db_name)
        je = sqlalchemy.func.json_each(col).table_valued("key", "value")
        val_expr: Any = je.c.value
        for rel_path, default_val in defaults:
            json_path = "$." + ".".join(
                f'"{k.replace(chr(34), chr(92) + chr(34))}"' for k in rel_path
            )
            encoded = json.dumps(
                to_jsonable(default_val), ensure_ascii=False, serialize_numpy=True
            )
            val_expr = sqlalchemy.func.json_insert(
                val_expr, json_path, sqlalchemy.func.json(encoded)
            )
        elem_expr = sqlalchemy.case(
            (je.c.value.is_(None), sqlalchemy.null()), else_=val_expr
        )
        agg = (
            sqlalchemy.func.json_group_object(je.c.key, elem_expr)
            if is_mapping
            else sqlalchemy.func.json_group_array(elem_expr)
        )
        inner = sqlalchemy.select(agg).select_from(je).scalar_subquery()
        return sqlalchemy.type_coerce(
            sqlalchemy.case((col.is_(None), sqlalchemy.null()), else_=inner),
            col_type,
        )

    def _project_default(
        self,
        side: _Side,
        path: tuple[str, ...],
        name: str,
        field_info: FieldInfo,
        guard: str | None,
    ) -> None:
        typ = field_info.annotation
        assert typ is not None
        has_default, default_val = _field_default(field_info)
        if not has_default or default_val is None or unwrap_optional(typ)[1]:
            self._project_nulls(side, path, name, typ)
            return
        cols = self._leaf_cols(path, name, typ, include_sentinels=True)
        flat_vals = flatten_value(default_val, typ)
        for (db_name, col), val in zip(cols, flat_vals, strict=True):
            if val is None:
                side.add[db_name] = self._typed_null_expr(col)
                continue
            expr: Any = self._default_literal_expr(val, col.type)
            if guard is not None:
                null_type = (
                    SQLType.as_nullable(col.type)
                    if isinstance(col.type, SQLType)
                    and col.type.python_type in NULLABLE_SCALARS
                    else col.type
                )
                expr = sqlalchemy.type_coerce(
                    sqlalchemy.case(
                        (_key_present(None, (guard, None)), expr),
                        else_=self._typed_null_expr(Column(db_name, null_type)),
                    ),
                    null_type,
                )
            side.add[db_name] = expr

    def _promote_optional(
        self,
        side: _Side,
        path: tuple[str, ...],
        name: str,
        inner: Any,
        guard: str | None,
    ) -> None:
        for db_name, col in self._leaf_cols(
            path, name, inner | None, include_sentinels=False
        ):
            if db_name in side.add:
                if isinstance(col.type, SQLType) and col.type.dc_nullable:
                    side.add[db_name] = sqlalchemy.type_coerce(
                        side.add[db_name], col.type
                    )
            else:
                ref = Column(db_name)
                ref.type = col.type
                side.add[db_name] = ref
        if ModelStore.is_pydantic(inner):
            tag_lit = literal(arm_selector(inner))
            tag: Any = (
                sqlalchemy.case(
                    (_key_present(None, (guard, None)), tag_lit),
                    else_=sqlalchemy.null(),
                )
                if guard is not None
                else tag_lit
            )
            tag.type = SQLType.as_nullable(python_to_sql(str))
            tag_name = DEFAULT_DELIMITER.join((*path, name, TYPE_TAG_FIELD))
            side.add[tag_name] = tag

    @staticmethod
    def _model_matches(
        model: "type[BaseModel]",
        fields: dict[str, Any],
        hidden: list[str],
        *,
        base: "type[BaseModel] | None" = None,
        excluded: Sequence[str] = (),
        expected_inherited: set[str] | None = None,
        must_default_none: Sequence[str] = (),
        expected_defaults: Mapping[str, tuple[Any, Any]] | None = None,
    ) -> bool:
        return (
            (base is None or issubclass(model, base))
            and model.model_fields.keys() == fields.keys()
            and set(getattr(model, "_hidden_fields", [])) == set(hidden)
            and set(getattr(model, "_excluded_file_fields", ())) == set(excluded)
            and (
                expected_inherited is None
                or _inherited_added(model) == expected_inherited
            )
            and all(
                _same_type(model.model_fields[k].annotation, v)
                for k, v in fields.items()
            )
            and all(
                not model.model_fields[k].is_required()
                and model.model_fields[k].default is None
                and model.model_fields[k].default_factory is None
                for k in must_default_none
            )
            and (
                expected_defaults is None
                or all(
                    _default_fp(model.model_fields[k]) == _default_fp(default)
                    for k, (_, default) in expected_defaults.items()
                )
            )
        )

    @staticmethod
    def _common_widened_base(
        l_model: "type[BaseModel]",
        r_model: "type[BaseModel]",
        widened: dict[str, Any],
    ) -> "type[BaseModel] | None":
        r_mro = set(r_model.__mro__)
        return next(
            (
                cls
                for cls in l_model.__mro__
                if cls is not DataModel
                and issubclass(cls, DataModel)
                and cls in r_mro
                and cls.model_fields.keys() <= widened.keys()
            ),
            None,
        )

    @staticmethod
    def _shared_field_def(w_type: Any, l_fi: Any, r_fi: Any) -> tuple[Any, Any]:
        if l_fi.is_required() and r_fi.is_required():
            return (w_type, ...)
        if unwrap_optional(w_type)[1]:
            return (w_type, None)
        return (w_type, l_fi if not l_fi.is_required() else r_fi)

    def _project_one_sided_field(
        self,
        missing_side: int,
        path: tuple[str, ...],
        name: str,
        typ: Any,
        *,
        is_synth: bool,
        compat_field: FieldInfo | None,
        guard: str | None,
    ) -> Any:
        col_typ = self._resolve_one_sided_conflicts(
            self.sides[1 - missing_side], path, name, typ
        )
        if self._in_collection:
            if not unwrap_optional(col_typ)[1] and compat_field is not None:
                has_def, def_val = _field_default(compat_field)
                if has_def and def_val is not None:
                    self._coll_defaults[missing_side].append(((*path, name), def_val))
            return col_typ
        if is_synth:
            assert self._schemas is not None
            db_name = DEFAULT_DELIMITER.join((*path, name))
            presence = self._schemas[missing_side].presence_for_path(path)
            self.sides[missing_side].add[db_name] = _added_file_column_expr(
                name, presence
            )
        elif not unwrap_optional(col_typ)[1] and compat_field is not None:
            self._project_default(
                self.sides[missing_side], path, name, compat_field, guard
            )
        else:
            self._project_nulls(self.sides[missing_side], path, name, col_typ)
        return col_typ

    def _merge_fields(
        self,
        path: tuple[str, ...],
        l_map: dict[str, Any],
        r_map: dict[str, Any],
        guards: tuple[str | None, str | None],
        compat_fields: tuple[Mapping[str, FieldInfo], Mapping[str, FieldInfo]]
        | None = None,
    ) -> dict[str, Any]:
        l_compat, r_compat = compat_fields or ({}, {})
        synth_l = {
            k
            for k in r_map
            if k not in l_map and self._can_synthesize_added_file_col(0, path, k)
        }
        synth_r = {
            k
            for k in l_map
            if k not in r_map and self._can_synthesize_added_file_col(1, path, k)
        }
        missing_r = {
            k
            for k, v in l_map.items()
            if k not in r_map
            and k not in synth_r
            and not unwrap_optional(v)[1]
            and not (k in l_compat and _field_default(l_compat[k])[0])
        }
        missing_l = {
            k
            for k, v in r_map.items()
            if k not in l_map
            and k not in synth_l
            and not unwrap_optional(v)[1]
            and not (k in r_compat and _field_default(r_compat[k])[0])
        }
        if missing_r or missing_l:
            prefix = f"{'.'.join(path)}." if path else ""
            raise UnionSchemaMismatchError.from_column_sets(
                {f"{prefix}{k}" for k in missing_r},
                {f"{prefix}{k}" for k in missing_l},
            )

        # Pre-register models that will be kept verbatim (shared same-inner and
        # non-conflicting one-sided fields) so widened models avoid name clashes.
        for name in dict.fromkeys([*l_map, *r_map]):
            if name in l_map and name in r_map:
                l_in, _ = unwrap_optional(l_map[name])
                r_in, _ = unwrap_optional(r_map[name])
                if _same_type(l_in, r_in):
                    self._record_models(l_in)
            else:
                one_typ = l_map[name] if name in l_map else r_map[name]
                if not self._models_conflict(one_typ):
                    self._record_models(one_typ)

        widened: dict[str, Any] = {}
        for name in dict.fromkeys([*l_map, *r_map]):
            if name in l_map and name in r_map:
                widened[name] = self._widen_types(
                    path, name, l_map[name], r_map[name], guards
                )
            elif name in r_map:
                widened[name] = self._project_one_sided_field(
                    0,
                    path,
                    name,
                    r_map[name],
                    is_synth=name in synth_l,
                    compat_field=r_compat.get(name),
                    guard=guards[0],
                )
            else:
                widened[name] = self._project_one_sided_field(
                    1,
                    path,
                    name,
                    l_map[name],
                    is_synth=name in synth_r,
                    compat_field=l_compat.get(name),
                    guard=guards[1],
                )
        return widened

    def _widen_models(
        self,
        path: tuple[str, ...],
        l_model: "type[BaseModel]",
        r_model: "type[BaseModel]",
        guards: tuple[str | None, str | None],
    ) -> "type[BaseModel]":
        l_fields, r_fields = l_model.model_fields, r_model.model_fields
        if issubclass(l_model, File) and issubclass(r_model, File):
            for added_field in File._ADDED_COLUMNS:
                if (
                    added_field in l_fields
                    and added_field in r_fields
                    and l_model._inherits_added_field(added_field)
                    != r_model._inherits_added_field(added_field)
                ):
                    col_path = ".".join((*path, added_field))
                    raise UnionSchemaMismatchError(
                        f"Cannot perform union. Incompatible File field ownership for "
                        f"'{col_path}'"
                    )

        is_compat = _is_compat_version_pair(l_model, r_model)
        widened = self._merge_fields(
            path,
            {k: fi.annotation for k, fi in l_fields.items()},
            {k: fi.annotation for k, fi in r_fields.items()},
            guards,
            compat_fields=(l_fields, r_fields) if is_compat else None,
        )
        hidden = list(
            dict.fromkeys(
                [
                    *getattr(l_model, "_hidden_fields", []),
                    *getattr(r_model, "_hidden_fields", []),
                ]
            )
        )
        excluded = sorted(
            set(getattr(l_model, "_excluded_file_fields", ()))
            | set(getattr(r_model, "_excluded_file_fields", ()))
        )
        expected_inherited = {
            f
            for f in File._ADDED_COLUMNS
            if f in widened
            and (
                (
                    f in l_fields
                    and issubclass(l_model, File)
                    and l_model._inherits_added_field(f)
                )
                or (
                    f in r_fields
                    and issubclass(r_model, File)
                    and r_model._inherits_added_field(f)
                )
            )
        }
        one_sided = (
            tuple(
                k
                for k in (l_fields.keys() ^ r_fields.keys())
                if unwrap_optional(widened[k])[1]
            )
            if self._in_collection
            else ()
        )
        candidates = (
            (r_model, l_model)
            if is_compat
            and ModelStore.get_version(r_model) > ModelStore.get_version(l_model)
            else (l_model, r_model)
        )
        for candidate in candidates:
            if self._model_matches(
                candidate,
                widened,
                hidden,
                excluded=excluded,
                expected_inherited=expected_inherited,
                must_default_none=one_sided,
            ) and not self._models_conflict(candidate):
                self._record_models(candidate)
                return candidate

        def _one_sided_field_def(name: str, typ: Any) -> tuple[Any, Any]:
            if unwrap_optional(typ)[1]:
                return (typ, None)
            src_fi = l_fields[name] if name in l_fields else r_fields[name]
            return (typ, src_fi)

        field_defs = {
            k: (
                self._shared_field_def(v, l_fields[k], r_fields[k])
                if k in l_fields and k in r_fields
                else _one_sided_field_def(k, v)
            )
            for k, v in widened.items()
        }
        base = self._common_widened_base(l_model, r_model, widened)
        if base is not None and issubclass(base, File):
            for added_field in expected_inherited:
                if added_field in field_defs and added_field in base.model_fields:
                    del field_defs[added_field]

        base_name, _ = ModelStore.parse_name_version(ModelStore.get_name(l_model))
        base_name = re.sub(r"Widened_[0-9a-f]{10}$", "", base_name) or base_name
        fp = _widened_model_fingerprint(
            field_defs, hidden, base=base, excluded_added_fields=excluded
        )
        widened_base_name = f"{base_name}Widened_{fp[:10]}"
        version = 1
        existing = ModelStore.get(widened_base_name, version)
        if existing is not None:
            if not self._model_matches(
                existing,
                widened,
                hidden,
                base=base,
                excluded=excluded,
                expected_inherited=expected_inherited,
            ):
                raise SignalSchemaError(
                    f"widened model name collision '{widened_base_name}@v{version}' "
                    "with a different shape"
                )
            if self._model_matches(
                existing,
                widened,
                hidden,
                base=base,
                excluded=excluded,
                expected_inherited=expected_inherited,
                must_default_none=one_sided,
                expected_defaults=field_defs,
            ):
                self._record_models(existing)
                return existing
        created = create_feature_model(
            f"{widened_base_name}@v{version}",
            field_defs,
            base=base,
            hidden_fields=hidden,
            excluded_added_fields=excluded or None,
            module=ModelStore.get_module(l_model),
        )
        self._record_models(created)
        return created

    def _widen_collection(
        self,
        path: tuple[str, ...],
        name: str,
        l_inner: Any,
        r_inner: Any,
        *,
        is_opt: bool = False,
    ) -> Any:
        origin = get_origin(l_inner)
        l_args, r_args = get_args(l_inner), get_args(r_inner)
        if (
            origin is None
            or origin is not get_origin(r_inner)
            or origin not in (list, dict, Sequence, Mapping)
            or not l_args
            or not r_args
        ):
            return _NO_WIDENED_MATCH

        type_only = _UnionSchemaWidener(
            self.dialect, in_collection=True, used_models=self._used_models
        )
        prefix_len = len((*path, name))
        is_mapping = False
        result: Any = _NO_WIDENED_MATCH
        try:
            if is_mapping_annotation(l_inner) and len(l_args) == 2 and len(r_args) == 2:
                is_mapping = True
                w_key = type_only._widen_types(
                    path, name, l_args[0], r_args[0], (None, None)
                )
                l_vi, _ = unwrap_optional(l_args[1])
                r_vi, _ = unwrap_optional(r_args[1])
                if (l_vi is Any and not ModelStore.is_pydantic(r_vi)) or (
                    r_vi is Any and not ModelStore.is_pydantic(l_vi)
                ):
                    w_val: Any = Any
                else:
                    w_val = type_only._widen_types(
                        path, name, l_args[1], r_args[1], (None, None)
                    )
                result = origin[w_key, w_val]
            elif (
                is_sequence_annotation(l_inner)
                and len(l_args) == 1
                and len(r_args) == 1
            ):
                w_elem = type_only._widen_types(
                    path, name, l_args[0], r_args[0], (None, None)
                )
                result = origin[w_elem]
        except DataChainColumnError:
            return _NO_WIDENED_MATCH

        if result is _NO_WIDENED_MATCH or self._in_collection:
            return result

        # Materialize missing compat defaults into JSON collections (SQLite) and
        # re-type narrow collection columns when SQL element nullability widens.
        db_name, merged_col = self._leaf_cols(
            path, name, (result | None) if is_opt else result, include_sentinels=False
        )[0]
        for side_idx, (orig_inner, defaults) in enumerate(
            (
                (l_inner, type_only._coll_defaults[0]),
                (r_inner, type_only._coll_defaults[1]),
            )
        ):
            rel_defaults = [
                (p[prefix_len:], v) for p, v in defaults if len(p) > prefix_len
            ]
            if rel_defaults and self.dialect.name == "sqlite":
                self.sides[side_idx].add[db_name] = (
                    self._materialize_collection_defaults(
                        db_name,
                        merged_col.type,
                        rel_defaults,
                        is_mapping=is_mapping,
                    )
                )
            else:
                orig_col = self._leaf_cols(
                    path, name, orig_inner, include_sentinels=False
                )[0][1]
                if (
                    isinstance(merged_col.type, Array)
                    and isinstance(orig_col.type, Array)
                    and getattr(orig_col.type.item_type, "dc_nullable", False)
                    != getattr(merged_col.type.item_type, "dc_nullable", False)
                ):
                    ref = Column(db_name)
                    ref.type = merged_col.type
                    self.sides[side_idx].add[db_name] = ref
        return result

    def _widen_types(
        self,
        path: tuple[str, ...],
        name: str,
        l_type: Any,
        r_type: Any,
        guards: tuple[str | None, str | None],
    ) -> Any:
        if _same_type(l_type, r_type):
            return l_type

        l_layout, r_layout = union_layout(l_type), union_layout(r_type)
        l_inner, l_opt = unwrap_optional(l_type)
        r_inner, r_opt = unwrap_optional(r_type)
        multi_arm = (l_layout is not None and l_layout.use_slots) or (
            r_layout is not None and r_layout.use_slots
        )

        if not multi_arm and _same_type(l_inner, r_inner):
            self._record_models(l_inner)
            merged_inner: Any = l_inner
        elif (
            not multi_arm
            and ModelStore.is_pydantic(l_inner)
            and ModelStore.is_pydantic(r_inner)
        ):
            child_path = (*path, name)
            tag = DEFAULT_DELIMITER.join((*child_path, TYPE_TAG_FIELD))
            merged_inner = self._widen_models(
                child_path,
                l_inner,
                r_inner,
                (tag if l_opt else guards[0], tag if r_opt else guards[1]),
            )
        elif (
            not multi_arm
            and (
                widened_coll := self._widen_collection(
                    path, name, l_inner, r_inner, is_opt=l_opt or r_opt
                )
            )
            is not _NO_WIDENED_MATCH
        ):
            merged_inner = widened_coll
        else:
            l_str = SignalSchema._type_to_str(l_type, register_pydantic=False)
            r_str = SignalSchema._type_to_str(r_type, register_pydantic=False)
            if not path and (l_layout is not None or r_layout is not None):
                raise DataChainColumnError(
                    name,
                    f"cannot union a '{l_str}' signal with a '{r_str}' signal; "
                    "align the column types before union()",
                )
            col_path = ".".join((*path, name))
            raise UnionSchemaMismatchError(
                f"Cannot perform union. Incompatible column types for "
                f"'{col_path}' ({l_str} vs {r_str})"
            )

        if l_opt or r_opt:
            for side, opt, orig_inner, guard in (
                (self.sides[0], l_opt, l_inner, guards[0]),
                (self.sides[1], r_opt, r_inner, guards[1]),
            ):
                if not opt:
                    self._promote_optional(side, path, name, merged_inner, guard)
                elif ModelStore.is_pydantic(merged_inner) and (
                    arm_selector(orig_inner) != arm_selector(merged_inner)
                ):
                    tag_name = DEFAULT_DELIMITER.join((*path, name, TYPE_TAG_FIELD))
                    tag_expr: Any = sqlalchemy.case(
                        (
                            _key_present(None, (tag_name, None)),
                            literal(arm_selector(merged_inner)),
                        ),
                        else_=sqlalchemy.null(),
                    )
                    tag_expr.type = SQLType.as_nullable(python_to_sql(str))
                    side.add[tag_name] = tag_expr
            return merged_inner | None
        return merged_inner

    @staticmethod
    def _check_duplicate_sql_columns(schema: SignalSchema) -> None:
        names = schema.db_signals(include_sentinels=True)
        dupes = [
            n
            for n, c in Counter(n.translate(_ASCII_LOWER) for n in names).items()
            if c > 1
        ]
        if dupes:
            raise UnionSchemaMismatchError(
                f"Cannot perform union. Conflicting physical SQL column(s): "
                f"{', '.join(sorted(dupes))}"
            )

    @staticmethod
    def _validate_strict_union(left: "T", right: "T") -> None:
        l_map = {k: v for k, v in left.signals_schema.values.items() if k != "sys"}
        r_map = {k: v for k, v in right.signals_schema.values.items() if k != "sys"}
        only_left = l_map.keys() - r_map.keys()
        only_right = r_map.keys() - l_map.keys()
        if only_left or only_right:
            raise UnionSchemaMismatchError.from_column_sets(only_left, only_right)
        for name, l_type in l_map.items():
            r_type = r_map[name]
            if not _same_type(l_type, r_type):
                l_str = SignalSchema._type_to_str(l_type, register_pydantic=False)
                r_str = SignalSchema._type_to_str(r_type, register_pydantic=False)
                raise UnionSchemaMismatchError(
                    f"Cannot perform union. Incompatible column types for "
                    f"'{name}' ({l_str} vs {r_str})"
                )
        _UnionSchemaWidener._check_duplicate_sql_columns(SignalSchema(l_map))

    def align(self, left: "T", right: "T", *, widen: bool = True) -> "tuple[T, T]":
        if not widen:
            self._validate_strict_union(left, right)
            return left, right
        lvals = left.signals_schema.values
        rvals = right.signals_schema.values
        l_schema = left.signals_schema.clone_without_sys_signals()
        r_schema = right.signals_schema.clone_without_sys_signals()
        self._schemas = (l_schema, r_schema)
        self._db_cols = (
            set(cast("list[str]", l_schema.db_signals())),
            set(cast("list[str]", r_schema.db_signals())),
        )
        l_map = {k: v for k, v in lvals.items() if k != "sys"}
        r_map = {k: v for k, v in rvals.items() if k != "sys"}
        for k, v in l_map.items():
            if k in r_map and _same_type(v, r_map[k]):
                self._record_models(v)
        widened = self._merge_fields((), l_map, r_map, (None, None))
        self._check_duplicate_sql_columns(SignalSchema(widened))

        res: list[T] = []
        for chain, vals, side in (
            (left, lvals, self.sides[0]),
            (right, rvals, self.sides[1]),
        ):
            changed = bool(side.add) or any(
                vals.get(k) is not v for k, v in widened.items()
            )
            if changed:
                schema = SignalSchema(
                    ({"sys": vals["sys"]} if "sys" in vals else {}) | widened
                )
                chain = chain._evolve(
                    query=chain._query.mutate(*side.add.items(), new_schema=schema)
                    if side.add
                    else chain._query,
                    signal_schema=schema,
                )
            res.append(chain)
        return res[0], res[1]
