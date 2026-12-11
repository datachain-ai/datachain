import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, get_args, get_origin

import sqlalchemy

from datachain.func import literal
from datachain.lib.convert.python_to_sql import (
    python_to_sql,
    unwrap_nullable_annotation,
)
from datachain.lib.data_model import (
    TYPE_TAG_FIELD,
    DataModel,
    arm_selector,
    is_mapping_annotation,
    is_sequence_annotation,
    union_layout,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import (
    SignalSchema,
    SignalSchemaError,
    create_feature_model,
    literal_args,
    types_structurally_equal,
    widened_model_fingerprint,
)
from datachain.lib.utils import DataChainColumnError
from datachain.query.dataset import UnionSchemaMismatchError
from datachain.query.schema import DEFAULT_DELIMITER, Column
from datachain.sql.types import SQLType

if TYPE_CHECKING:
    from pydantic import BaseModel

    from .datachain import DataChain

T = TypeVar("T", bound="DataChain")


@dataclass
class _Side:
    add: dict[str, Any] = field(default_factory=dict)


_NO_WIDENED_MATCH = object()


def _widen_non_model_inner(l_inner: Any, r_inner: Any) -> Any:
    """Widen compatible non-model inner types: unresolved Any, Literal<->Literal,
    and Literal<->str.
    """
    if l_inner is Any and not ModelStore.is_pydantic(r_inner):
        return r_inner
    if r_inner is Any and not ModelStore.is_pydantic(l_inner):
        return l_inner

    l_lit, r_lit = literal_args(l_inner), literal_args(r_inner)
    if l_lit is not None and r_lit is not None:
        if len({type(v) for v in (*l_lit, *r_lit) if v is not None}) <= 1:
            seen_vals: dict[tuple[type, Any], Any] = {}
            for v in (*l_lit, *r_lit):
                seen_vals.setdefault((type(v), v), v)
            return Literal[tuple(seen_vals.values())]
        return _NO_WIDENED_MATCH

    if (
        l_lit is not None and r_inner is str and all(isinstance(v, str) for v in l_lit)
    ) or (
        r_lit is not None and l_inner is str and all(isinstance(v, str) for v in r_lit)
    ):
        return str

    return _NO_WIDENED_MATCH


class _UnionSchemaWidener:
    """Align compatible schemas for ``union()`` and ``delta`` by promoting ``T`` to
    ``Optional[T]`` and projecting typed SQL ``NULL``s for additive ``Optional``
    top-level signals and nested ``DataModel`` fields.
    """

    def __init__(self, dialect: Any) -> None:
        self.dialect = dialect
        self.sides: tuple[_Side, _Side] = (_Side(), _Side())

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
            if db_name not in side.add:
                ref = Column(db_name)
                ref.type = col.type
                side.add[db_name] = ref
        if ModelStore.is_pydantic(inner):
            tag_lit = literal(arm_selector(inner))
            tag: Any = (
                sqlalchemy.case(
                    (Column(guard).is_not(None), tag_lit), else_=sqlalchemy.null()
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
    ) -> bool:
        return (
            (base is None or issubclass(model, base))
            and model.model_fields.keys() == fields.keys()
            and set(getattr(model, "_hidden_fields", [])) == set(hidden)
            and all(
                types_structurally_equal(model.model_fields[k].annotation, v)
                for k, v in fields.items()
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
        if unwrap_nullable_annotation(w_type)[1]:
            return (w_type, None)
        return (w_type, l_fi if not l_fi.is_required() else r_fi)

    def _merge_fields(
        self,
        path: tuple[str, ...],
        l_map: dict[str, Any],
        r_map: dict[str, Any],
        guards: tuple[str | None, str | None],
    ) -> dict[str, Any]:
        missing_r = {
            k
            for k, v in l_map.items()
            if k not in r_map and not unwrap_nullable_annotation(v)[1]
        }
        missing_l = {
            k
            for k, v in r_map.items()
            if k not in l_map and not unwrap_nullable_annotation(v)[1]
        }
        if missing_r or missing_l:
            prefix = f"{'.'.join(path)}." if path else ""
            raise UnionSchemaMismatchError.from_column_sets(
                {f"{prefix}{k}" for k in missing_r},
                {f"{prefix}{k}" for k in missing_l},
            )

        widened: dict[str, Any] = {}
        for name in dict.fromkeys([*l_map, *r_map]):
            if name in l_map and name in r_map:
                widened[name] = self._widen_types(
                    path, name, l_map[name], r_map[name], guards
                )
            elif name in r_map:
                self._project_nulls(self.sides[0], path, name, r_map[name])
                widened[name] = r_map[name]
            else:
                self._project_nulls(self.sides[1], path, name, l_map[name])
                widened[name] = l_map[name]
        return widened

    def _widen_models(
        self,
        path: tuple[str, ...],
        l_model: "type[BaseModel]",
        r_model: "type[BaseModel]",
        guards: tuple[str | None, str | None],
    ) -> "type[BaseModel]":
        l_fields, r_fields = l_model.model_fields, r_model.model_fields
        widened = self._merge_fields(
            path,
            {k: fi.annotation for k, fi in l_fields.items()},
            {k: fi.annotation for k, fi in r_fields.items()},
            guards,
        )
        hidden = list(
            dict.fromkeys(
                [
                    *getattr(l_model, "_hidden_fields", []),
                    *getattr(r_model, "_hidden_fields", []),
                ]
            )
        )
        if self._model_matches(l_model, widened, hidden):
            return l_model
        if self._model_matches(r_model, widened, hidden):
            return r_model

        field_defs = {
            k: (
                self._shared_field_def(v, l_fields[k], r_fields[k])
                if k in l_fields and k in r_fields
                else (v, None)
            )
            for k, v in widened.items()
        }
        base = self._common_widened_base(l_model, r_model, widened)
        base_name, _ = ModelStore.parse_name_version(ModelStore.get_name(l_model))
        base_name = re.sub(r"Widened_[0-9a-f]{10}$", "", base_name) or base_name
        fp = widened_model_fingerprint(field_defs, hidden, base=base)
        widened_base_name = f"{base_name}Widened_{fp[:10]}"
        version = 1
        existing = ModelStore.get(widened_base_name, version)
        if existing is not None:
            if self._model_matches(existing, widened, hidden, base=base):
                return existing
            raise SignalSchemaError(
                f"widened model name collision '{widened_base_name}@v{version}' "
                "with a different shape"
            )
        return create_feature_model(
            f"{widened_base_name}@v{version}",
            field_defs,
            base=base,
            hidden_fields=hidden,
            module=ModelStore.get_module(l_model),
        )

    def _widen_tuple(
        self,
        type_only: "_UnionSchemaWidener",
        path: tuple[str, ...],
        name: str,
        l_args: tuple[Any, ...],
        r_args: tuple[Any, ...],
    ) -> Any:
        if (
            len(l_args) == 2
            and l_args[1] is Ellipsis
            and len(r_args) == 2
            and r_args[1] is Ellipsis
        ):
            w_elem = type_only._widen_types(
                path, name, l_args[0], r_args[0], (None, None)
            )
            return tuple[w_elem, ...]  # type: ignore[valid-type]
        if (
            Ellipsis not in l_args
            and Ellipsis not in r_args
            and len(l_args) == len(r_args)
        ):
            w_elems = tuple(
                type_only._widen_types(path, name, la, ra, (None, None))
                for la, ra in zip(l_args, r_args, strict=True)
            )
            return tuple[w_elems]  # type: ignore[valid-type]
        return _NO_WIDENED_MATCH

    def _widen_collection(
        self,
        path: tuple[str, ...],
        name: str,
        l_inner: Any,
        r_inner: Any,
    ) -> Any:
        origin = get_origin(l_inner)
        l_args, r_args = get_args(l_inner), get_args(r_inner)
        if (
            origin is None
            or origin is not get_origin(r_inner)
            or origin not in (list, dict, tuple, Sequence, Mapping)
            or not l_args
            or not r_args
        ):
            return _NO_WIDENED_MATCH

        # Collections map to a single JSON / Array(JSON) SQL column: widen
        # element types without emitting flat column projections on self.sides.
        type_only = _UnionSchemaWidener(self.dialect)
        widened: Any = _NO_WIDENED_MATCH
        try:
            if is_mapping_annotation(l_inner) and len(l_args) == 2 and len(r_args) == 2:
                w_key = type_only._widen_types(
                    path, name, l_args[0], r_args[0], (None, None)
                )
                w_val = type_only._widen_types(
                    path, name, l_args[1], r_args[1], (None, None)
                )
                widened = origin[w_key, w_val]
            elif origin is tuple:
                widened = self._widen_tuple(type_only, path, name, l_args, r_args)
            elif (
                is_sequence_annotation(l_inner)
                and len(l_args) == 1
                and len(r_args) == 1
            ):
                w_elem = type_only._widen_types(
                    path, name, l_args[0], r_args[0], (None, None)
                )
                widened = origin[w_elem]
        except DataChainColumnError:
            return _NO_WIDENED_MATCH
        return widened

    def _widen_types(
        self,
        path: tuple[str, ...],
        name: str,
        l_type: Any,
        r_type: Any,
        guards: tuple[str | None, str | None],
    ) -> Any:
        if types_structurally_equal(l_type, r_type):
            return l_type

        l_layout, r_layout = union_layout(l_type), union_layout(r_type)
        l_inner, l_opt = unwrap_nullable_annotation(l_type)
        r_inner, r_opt = unwrap_nullable_annotation(r_type)
        multi_arm = (l_layout is not None and l_layout.use_slots) or (
            r_layout is not None and r_layout.use_slots
        )

        if not multi_arm and types_structurally_equal(l_inner, r_inner):
            merged_inner: Any = l_inner
        elif (
            not multi_arm
            and (widened_scalar := _widen_non_model_inner(l_inner, r_inner))
            is not _NO_WIDENED_MATCH
        ):
            merged_inner = widened_scalar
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
            and (widened_coll := self._widen_collection(path, name, l_inner, r_inner))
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
            for side, opt, guard in (
                (self.sides[0], l_opt, guards[0]),
                (self.sides[1], r_opt, guards[1]),
            ):
                if not opt:
                    self._promote_optional(side, path, name, merged_inner, guard)
            return (
                merged_inner
                if unwrap_nullable_annotation(merged_inner)[1]
                else (merged_inner | None)
            )
        return merged_inner

    def align(self, left: "T", right: "T") -> "tuple[T, T]":
        lvals = left.signals_schema.values
        rvals = right.signals_schema.values
        widened = self._merge_fields(
            (),
            {k: v for k, v in lvals.items() if k != "sys"},
            {k: v for k, v in rvals.items() if k != "sys"},
            (None, None),
        )
        names = SignalSchema(widened).db_signals(include_sentinels=True)
        dupes = [n for n, c in Counter(n.casefold() for n in names).items() if c > 1]
        if dupes:
            raise UnionSchemaMismatchError(
                f"Cannot perform union. Conflicting physical SQL column(s): "
                f"{', '.join(sorted(dupes))}"
            )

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
