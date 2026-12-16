import keyword
import types
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Literal,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import sqlalchemy
from pydantic import BaseModel

from datachain.lib.convert.python_to_sql import python_to_sql
from datachain.lib.data_model import (
    DataModel,
    union_layout,
    unwrap_optional,
)
from datachain.lib.file import File
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.compat import (
    inherited_added_file_fields,
    is_real_builtin_model,
    resolve_file_origin,
)
from datachain.lib.schema.graph import (
    SchemaGraph,
    SchemaNode,
    ascii_lower,
    is_file_owner,
)
from datachain.lib.schema.serde import format_type_str, serialize_schema
from datachain.lib.signal_schema import SignalSchema, SignalSchemaError
from datachain.lib.utils import DataChainColumnError
from datachain.query.dataset import (
    RowGenerator,
    SQLGroupBy,
    SQLJoin,
    SQLMutate,
    SQLSelect,
    SQLSelectExcept,
    SQLUnion,
    UDFSignal,
    UnionSchemaMismatchError,
    _added_file_column_expr,
)
from datachain.query.schema import C, Column
from datachain.sql.types import Array, SQLType

if TYPE_CHECKING:
    from .datachain import DataChain

T = TypeVar("T", bound="DataChain")


@dataclass
class _Side:
    add: dict[str, Any] = field(default_factory=dict)


def _to_sql_type(t: Any) -> SQLType | None:
    if isinstance(t, SQLType):
        return t
    if isinstance(t, type) and issubclass(t, SQLType):
        return t()
    return None


def _step_label_sql_type(expr: Any, cols: Mapping[str, SQLType]) -> SQLType | None:
    if (st := _to_sql_type(getattr(expr, "type", None))) is not None:
        return st
    if isinstance(elem := getattr(expr, "element", None), C) and elem.name in cols:
        return cols[elem.name]
    return None


def _project_sql_cols(exprs: Any, cols: Mapping[str, SQLType]) -> dict[str, SQLType]:
    out: dict[str, SQLType] = {}
    for col in exprs:
        if isinstance(col, (str, C)):
            name = col.name if isinstance(col, C) else col
            if name in cols:
                out[name] = cols[name]
        elif isinstance(col_name := getattr(col, "name", None), str):
            inner = col.get_column() if hasattr(col, "get_column") else col
            if (st := _step_label_sql_type(inner, cols)) is not None:
                out[col_name] = st
    return out


def _apply_mutate_sql_types(
    step: SQLMutate, cols: Mapping[str, SQLType]
) -> dict[str, SQLType]:
    out = {k: v for k, v in cols.items() if k not in step.dropped_cols}
    for arg in step.args:
        if (st := _step_label_sql_type(arg, cols)) is not None:
            out[arg.name] = st
        else:
            out.pop(arg.name, None)
    return out


def _apply_udf_sql_types(
    output: Mapping[str, Any], cols: Mapping[str, SQLType], *, reset: bool
) -> dict[str, SQLType]:
    out: dict[str, SQLType] = {} if reset else dict(cols)
    for k, v in output.items():
        if k.startswith("sys__"):
            continue
        if (st := _to_sql_type(v)) is not None:
            out[k] = st
        else:
            out.pop(k, None)
    return out


def _apply_join_sql_types(step: SQLJoin) -> dict[str, SQLType]:
    if step.right_renames is None:
        return {}
    joined = _query_sql_types(step.query1)
    right_cols = _query_sql_types(step.query2)
    renames = dict(step.right_renames)
    for k, v in right_cols.items():
        if (target := renames.get(k)) is not None:
            joined[target] = v
    for tc, _ in (*step.left_tags, *step.right_tags):
        joined[tc] = SQLType.as_nullable(python_to_sql(str))
    return joined


def _apply_step_sql_types(step: Any, cols: dict[str, SQLType]) -> dict[str, SQLType]:
    if isinstance(step, SQLUnion):
        cols = _query_sql_types(step.query1)
    elif isinstance(step, SQLSelect):
        if step.args:
            cols = _project_sql_cols(step.parse_cols(step.args), cols)
    elif isinstance(step, SQLSelectExcept):
        excluded = {
            col.name if isinstance(col, C) else col
            for col in step.parse_cols(step.args)
            if isinstance(col, (str, C))
        }
        cols = {k: v for k, v in cols.items() if k not in excluded}
    elif isinstance(step, SQLMutate):
        cols = _apply_mutate_sql_types(step, cols)
    elif isinstance(step, RowGenerator):
        cols = _apply_udf_sql_types(step.udf.output, cols, reset=True)
    elif isinstance(step, UDFSignal):
        cols = _apply_udf_sql_types(step.udf.output, cols, reset=False)
    elif isinstance(step, SQLGroupBy):
        cols = _project_sql_cols((*step.group_by, *step.cols), cols)
    elif isinstance(step, SQLJoin):
        cols = _apply_join_sql_types(step)
    return cols


def _query_sql_types(
    query: Any, allowed_cols: AbstractSet[str] | None = None
) -> dict[str, SQLType]:
    """Collect known physical SQL column types along a query without executing it."""
    cols: dict[str, SQLType] = {}
    if (step := query.starting_step) is not None:
        version = step.dataset.get_version(step.dataset_version)
        for k, v in (version.schema or {}).items():
            if (st := _to_sql_type(v)) is not None:
                cols[k] = st
    for step in query.steps:
        cols = _apply_step_sql_types(step, cols)
    if allowed_cols is not None:
        return {k: v for k, v in cols.items() if k in allowed_cols}
    return cols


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
    while get_origin(t1) is Annotated:
        t1 = get_args(t1)[0]
    while get_origin(t2) is Annotated:
        t2 = get_args(t2)[0]
    if t1 == t2:
        return True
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
            and inherited_added_file_fields(m1) == inherited_added_file_fields(m2)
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


def _common_model_base(
    l_model: type[BaseModel], r_model: type[BaseModel]
) -> type[BaseModel] | None:
    r_mro = set(r_model.__mro__)
    for base in l_model.__mro__:
        if (
            base in r_mro
            and base not in (DataModel, BaseModel)
            and issubclass(base, BaseModel)
        ):
            return base
    return None


def _builtin_file_base(file_cls: type[File]) -> type[File]:
    for base in file_cls.__mro__:
        if (
            isinstance(base, type)
            and issubclass(base, File)
            and is_real_builtin_model(base, ModelStore._base_name(base))
        ):
            return base
    return File


def _compatible_file_origins(src_file: type[File], dst_file: type[File]) -> bool:
    if issubclass(src_file, dst_file) or issubclass(dst_file, src_file):
        return True
    if ModelStore._base_name(src_file) != ModelStore._base_name(dst_file):
        return False
    src_base = _builtin_file_base(src_file)
    dst_base = _builtin_file_base(dst_file)
    return issubclass(src_base, dst_base) or issubclass(dst_base, src_base)


def _incompatible_type_error(
    col_label: str, l_type: Any, r_type: Any
) -> UnionSchemaMismatchError:
    l_str = format_type_str(l_type)
    r_str = format_type_str(r_type)
    l_inner, _ = unwrap_optional(l_type)
    r_inner, _ = unwrap_optional(r_type)
    if {l_inner, r_inner} == {int, float}:
        hint = (
            f". Use .mutate({col_label}=func.cast('{col_label}', float)) "
            "to cast explicitly before union()"
            if col_label.isidentifier() and not keyword.iskeyword(col_label)
            else ". Use func.cast(..., float) to cast explicitly before union()"
        )
    else:
        hint = ""
    return UnionSchemaMismatchError(
        f"Cannot perform union. Incompatible column types for "
        f"'{col_label}' ({l_str} vs {r_str}){hint}"
    )


class _UnionSchemaWidener:
    """Align compatible schemas for ``union()`` and ``delta`` by promoting ``T`` to
    ``Optional[T]`` and projecting typed SQL ``NULL``s for additive ``Optional``
    columns and nested ``DataModel`` fields.

    Two-phase design:
    1. Choose the target schema without mutating queries or synthesizing new classes
       (for nested ``DataModel`` fields, one side must already be a compatible
       superset of the other).
    2. Project each input side onto that target schema once.
    """

    def __init__(self, dialect: Any) -> None:
        self.dialect = dialect
        self._schemas: tuple[SignalSchema, SignalSchema] | None = None
        self._db_cols: tuple[set[str], set[str]] = (set(), set())
        self._sql_types: tuple[dict[str, SQLType], dict[str, SQLType]] = ({}, {})

    # ── Phase 1: Pure target-schema selection ────────────────────────────────

    def _can_synthesize_added_file_col(
        self, side_idx: int, path: tuple[str, ...], field_name: str
    ) -> bool:
        if self._schemas is None or field_name not in File._ADDED_COLUMNS:
            return False
        dotted = ".".join(path)
        wide_node = self._schemas[1 - side_idx].graph.by_dotted.get(dotted)
        narrow_node = self._schemas[side_idx].graph.by_dotted.get(dotted)
        wide_owner = (
            wide_node.model_cls
            if wide_node is not None and is_file_owner(wide_node.model_cls, field_name)
            else None
        )
        narrow_owner = (
            narrow_node.model_cls
            if narrow_node is not None
            and is_file_owner(narrow_node.model_cls, field_name)
            else None
        )
        if (
            wide_owner is None
            or narrow_owner is None
            or narrow_node is None
            or getattr(narrow_owner, "_partial_fingerprint", None) is None
            or field_name in getattr(narrow_owner, "_excluded_file_fields", ())
        ):
            return False
        return any(
            leaf.db_name in self._db_cols[side_idx]
            for leaf in narrow_node.iter_leaves()
        )

    def _can_widen_type_to(
        self,
        src_type: Any,
        dst_type: Any,
        *,
        src_side: int,
        path: tuple[str, ...],
        in_collection: bool,
    ) -> bool:
        if _same_type(src_type, dst_type):
            return True
        src_layout, dst_layout = union_layout(src_type), union_layout(dst_type)
        src_inner, src_opt = unwrap_optional(src_type)
        dst_inner, dst_opt = unwrap_optional(dst_type)
        if (
            (src_layout is not None and src_layout.use_slots)
            or (dst_layout is not None and dst_layout.use_slots)
            or (src_opt and not dst_opt)
        ):
            return False
        if _same_type(src_inner, dst_inner):
            return True
        if ModelStore.is_pydantic(src_inner) and ModelStore.is_pydantic(dst_inner):
            return self._can_widen_model_to(
                src_inner,
                dst_inner,
                src_side=src_side,
                path=path,
                in_collection=in_collection,
            )
        origin = get_origin(src_inner)
        if origin is get_origin(dst_inner) and origin in (list, dict):
            src_args, dst_args = get_args(src_inner), get_args(dst_inner)
            pair: tuple[Any, Any] | None = None
            if origin is list and len(src_args) == len(dst_args) == 1:
                pair = (src_args[0], dst_args[0])
            elif (
                origin is dict
                and len(src_args) == len(dst_args) == 2
                and _same_type(src_args[0], dst_args[0])
            ):
                pair = (src_args[1], dst_args[1])
            if pair is not None:
                return self._can_widen_type_to(
                    pair[0],
                    pair[1],
                    src_side=src_side,
                    path=path,
                    in_collection=True,
                )
        return False

    def _can_widen_model_to(
        self,
        src_model: "type[BaseModel]",
        dst_model: "type[BaseModel]",
        *,
        src_side: int,
        path: tuple[str, ...],
        in_collection: bool,
    ) -> bool:
        src_fields, dst_fields = src_model.model_fields, dst_model.model_fields
        if (
            not (src_fields.keys() <= dst_fields.keys())
            or set(getattr(src_model, "_excluded_file_fields", ()))
            != set(getattr(dst_model, "_excluded_file_fields", ()))
            or not (
                set(getattr(src_model, "_hidden_fields", ()))
                <= set(getattr(dst_model, "_hidden_fields", ()))
            )
        ):
            return False
        src_file = resolve_file_origin(src_model)
        dst_file = resolve_file_origin(dst_model)
        if (src_file is None) != (dst_file is None) or (
            src_file is not None
            and dst_file is not None
            and (
                not _compatible_file_origins(src_file, dst_file)
                or any(
                    f in src_fields
                    and src_file._inherits_added_field(f)
                    != dst_file._inherits_added_field(f)
                    for f in File._ADDED_COLUMNS
                )
            )
        ):
            return False
        for k, dst_fi in dst_fields.items():
            if k in src_fields:
                if not self._can_widen_type_to(
                    src_fields[k].annotation,
                    dst_fi.annotation,
                    src_side=src_side,
                    path=(*path, k),
                    in_collection=in_collection,
                ):
                    return False
                continue
            if not in_collection and self._can_synthesize_added_file_col(
                src_side, path, k
            ):
                continue
            if not unwrap_optional(dst_fi.annotation)[1] or (
                in_collection
                and (
                    dst_fi.is_required()
                    or dst_fi.default is not None
                    or dst_fi.default_factory is not None
                )
            ):
                return False
        return True

    def _pick_target_type(
        self,
        path: tuple[str, ...],
        name: str,
        l_type: Any,
        r_type: Any,
        *,
        in_collection: bool = False,
        forward_only: bool = False,
    ) -> Any:
        if _same_type(l_type, r_type):
            return r_type if forward_only else l_type

        l_layout, r_layout = union_layout(l_type), union_layout(r_type)
        l_inner, l_opt = unwrap_optional(l_type)
        r_inner, r_opt = unwrap_optional(r_type)
        multi_arm = (l_layout is not None and l_layout.use_slots) or (
            r_layout is not None and r_layout.use_slots
        )

        if not multi_arm and not (forward_only and l_opt and not r_opt):
            if _same_type(l_inner, r_inner):
                return (r_inner | None) if forward_only else (l_inner | None)

            col_path = (*path, name)
            if ModelStore.is_pydantic(l_inner) and ModelStore.is_pydantic(r_inner):
                chosen = self._pick_model_target(
                    col_path,
                    l_inner,
                    r_inner,
                    in_collection=in_collection,
                    forward_only=forward_only,
                )
                if chosen is not None:
                    return (chosen | None) if (l_opt or r_opt) else chosen
                self._raise_model_mismatch(
                    col_path,
                    l_inner,
                    r_inner,
                    in_collection=in_collection,
                    forward_only=forward_only,
                )

            origin = get_origin(l_inner)
            if origin is get_origin(r_inner) and origin in (list, dict):
                l_args, r_args = get_args(l_inner), get_args(r_inner)
                if origin is list and len(l_args) == len(r_args) == 1:
                    w_elem = self._pick_target_type(
                        path,
                        name,
                        l_args[0],
                        r_args[0],
                        in_collection=True,
                        forward_only=forward_only,
                    )
                    merged: Any = origin[w_elem]
                    return (merged | None) if (l_opt or r_opt) else merged
                if (
                    origin is dict
                    and len(l_args) == len(r_args) == 2
                    and _same_type(l_args[0], r_args[0])
                ):
                    w_val = self._pick_target_type(
                        path,
                        name,
                        l_args[1],
                        r_args[1],
                        in_collection=True,
                        forward_only=forward_only,
                    )
                    merged = origin[l_args[0], w_val]
                    return (merged | None) if (l_opt or r_opt) else merged

        if (
            not path
            and not in_collection
            and (l_layout is not None or r_layout is not None)
        ):
            l_str = format_type_str(l_type)
            r_str = format_type_str(r_type)
            raise DataChainColumnError(
                name,
                f"cannot union a '{l_str}' signal with a '{r_str}' signal; "
                "align the column types before union()",
            )
        raise _incompatible_type_error(".".join((*path, name)), l_type, r_type)

    def _pick_model_target(
        self,
        col_path: tuple[str, ...],
        l_inner: type[BaseModel],
        r_inner: type[BaseModel],
        *,
        in_collection: bool,
        forward_only: bool,
    ) -> type[BaseModel] | None:
        l_to_r = self._can_widen_model_to(
            l_inner,
            r_inner,
            src_side=0,
            path=col_path,
            in_collection=in_collection,
        )
        r_to_l = self._can_widen_model_to(
            r_inner,
            l_inner,
            src_side=1,
            path=col_path,
            in_collection=in_collection,
        )
        if forward_only:
            # Delta allows only same-model evolution or widening to a broader
            # base/superset; narrowing File -> ImageFile with identical fields
            # is rejected so existing rows are not re-typed to a subclass.
            if l_to_r and (
                not r_to_l
                or issubclass(l_inner, r_inner)
                or ModelStore._base_name(l_inner) == ModelStore._base_name(r_inner)
            ):
                return r_inner
            return None

        chosen: type[BaseModel] | None = None
        if r_to_l and l_to_r:
            if issubclass(l_inner, r_inner):
                chosen = r_inner
            elif issubclass(r_inner, l_inner):
                chosen = l_inner
            elif ModelStore._base_name(l_inner) == ModelStore._base_name(r_inner):
                chosen = min(
                    (l_inner, r_inner),
                    key=lambda m: (
                        bool(vars(m).get("_is_synthetic", False)),
                        -ModelStore.get_version(m),
                    ),
                )
        elif r_to_l:
            chosen = l_inner
        elif l_to_r:
            chosen = r_inner

        if (
            chosen is None
            and (common := _common_model_base(l_inner, r_inner)) is not None
            and self._can_widen_model_to(
                l_inner,
                common,
                src_side=0,
                path=col_path,
                in_collection=in_collection,
            )
            and self._can_widen_model_to(
                r_inner,
                common,
                src_side=1,
                path=col_path,
                in_collection=in_collection,
            )
        ):
            chosen = common
        return chosen

    def _raise_model_mismatch(
        self,
        path: tuple[str, ...],
        l_model: type[BaseModel],
        r_model: type[BaseModel],
        *,
        in_collection: bool,
        forward_only: bool = False,
    ) -> None:
        l_fields, r_fields = l_model.model_fields, r_model.model_fields
        prefix = f"{'.'.join(path)}." if path else ""
        only_l = {f"{prefix}{k}" for k in l_fields.keys() - r_fields.keys()}
        only_r = {f"{prefix}{k}" for k in r_fields.keys() - l_fields.keys()}
        for k in l_fields.keys() & r_fields.keys():
            l_t: Any = l_fields[k].annotation
            r_t: Any = r_fields[k].annotation
            ok = self._can_widen_type_to(
                l_t, r_t, src_side=0, path=(*path, k), in_collection=in_collection
            ) or (
                not forward_only
                and self._can_widen_type_to(
                    r_t, l_t, src_side=1, path=(*path, k), in_collection=in_collection
                )
            )
            if not ok:
                raise _incompatible_type_error(f"{prefix}{k}", l_t, r_t)
        if only_l or only_r:
            raise UnionSchemaMismatchError.from_column_sets(only_l, only_r)
        raise _incompatible_type_error(".".join(path), l_model, r_model)

    # ── Phase 2: Project each input side onto the chosen target schema ───────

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

    def _resolved_col_type(self, side_idx: int, db_name: str, default_type: Any) -> Any:
        if isinstance(default_type, Array):
            return default_type
        phys = self._sql_types[side_idx].get(db_name) or self._sql_types[
            1 - side_idx
        ].get(db_name)
        if phys is None or isinstance(phys, Array):
            return default_type
        if getattr(default_type, "dc_nullable", False):
            return SQLType.as_nullable(phys)
        return phys

    def _project_missing(
        self, side: _Side, side_idx: int, dst_node: SchemaNode
    ) -> None:
        parent_path = dst_node.path[:-1]
        if self._can_synthesize_added_file_col(
            side_idx, parent_path, dst_node.raw_name
        ):
            assert self._schemas is not None
            pnode = self._schemas[side_idx].graph.by_dotted.get(".".join(parent_path))
            presence = pnode.presence if pnode is not None else None
            side.add[dst_node.db_name] = _added_file_column_expr(
                dst_node.raw_name, presence
            )
            return
        for leaf in dst_node.iter_leaves(include_sentinels=True):
            col_type = self._resolved_col_type(side_idx, leaf.db_name, leaf.sql_type())
            side.add[leaf.db_name] = self._typed_null_expr(
                Column(leaf.db_name, col_type)
            )

    def _project_type(
        self,
        side: _Side,
        side_idx: int,
        src_node: SchemaNode,
        dst_node: SchemaNode,
    ) -> None:
        if _same_type(src_node.typ, dst_node.typ):
            return
        src_opt = unwrap_optional(src_node.typ)[1]
        dst_opt = unwrap_optional(dst_node.typ)[1]

        if src_node.model_cls is not None and dst_node.model_cls is not None:
            for dst_child in dst_node.data_children:
                if (src_child := src_node.child(dst_child.raw_name)) is not None:
                    self._project_type(side, side_idx, src_child, dst_child)
                else:
                    self._project_missing(side, side_idx, dst_child)
        else:
            # Re-type narrow Array columns when element nullability widens.
            src_sql_t = src_node.sql_type()
            dst_sql_t = dst_node.sql_type()
            if (
                isinstance(dst_sql_t, Array)
                and isinstance(src_sql_t, Array)
                and src_sql_t.to_dict() != dst_sql_t.to_dict()
            ):
                side.add[dst_node.db_name] = sqlalchemy.type_coerce(
                    Column(dst_node.db_name), dst_sql_t
                )

        if dst_opt and not src_opt:
            for leaf in dst_node.iter_leaves(include_sentinels=False):
                col_type = self._resolved_col_type(
                    side_idx, leaf.db_name, leaf.sql_type()
                )
                if leaf.db_name in side.add:
                    if isinstance(col_type, SQLType) and col_type.dc_nullable:
                        side.add[leaf.db_name] = sqlalchemy.type_coerce(
                            side.add[leaf.db_name], col_type
                        )
                else:
                    side.add[leaf.db_name] = sqlalchemy.type_coerce(
                        Column(leaf.db_name), col_type
                    )
            if dst_node.kind == "optional_model":
                enc = src_node.enclosing_guard()
                tc, tag = dst_node.optional_tag_expr(
                    enc.predicate() if enc is not None else None
                )
                side.add[tc] = tag
        elif dst_opt and src_opt and dst_node.kind == "optional_model":
            tc, tag = dst_node.optional_tag_expr(dst_node.presence_expr())
            side.add[tc] = tag

    # ── Validation & entry point ─────────────────────────────────────────────

    @staticmethod
    def _check_duplicate_sql_columns(
        graph: SchemaGraph, *, ignore_sys: bool = False
    ) -> None:
        dupes = sorted(
            {
                ascii_lower(n.db_name)
                for a, n in graph.db_collisions
                if not ignore_sys or (a.path[0] != "sys" and n.path[0] != "sys")
            }
        )
        if dupes:
            raise UnionSchemaMismatchError(
                f"Cannot perform union. Conflicting physical SQL column(s): "
                f"{', '.join(dupes)}"
            )

    @staticmethod
    def _check_serializable_target(widened: dict[str, Any]) -> None:
        try:
            serialize_schema(widened, register_pydantic=False)
        except SignalSchemaError as exc:
            raise UnionSchemaMismatchError(f"Cannot perform union. {exc}") from exc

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
                raise _incompatible_type_error(name, l_type, r_type)
        _UnionSchemaWidener._check_duplicate_sql_columns(
            left.signals_schema.graph, ignore_sys=True
        )

    def align(
        self,
        left: "T",
        right: "T",
        *,
        widen: bool = True,
        forward_only: bool = False,
    ) -> "tuple[T, T]":
        if not widen:
            self._validate_strict_union(left, right)
            return left, right

        l_schema = left.signals_schema.clone_without_sys_signals()
        r_schema = right.signals_schema.clone_without_sys_signals()
        self._schemas = (l_schema, r_schema)
        self._db_cols = (
            {n.db_name for n in l_schema.graph.all_leaves},
            {n.db_name for n in r_schema.graph.all_leaves},
        )
        self._sql_types = (
            _query_sql_types(left._query, self._db_cols[0]),
            _query_sql_types(right._query, self._db_cols[1]),
        )
        l_map = l_schema.values
        r_map = r_schema.values

        only_left = {
            k
            for k, v in l_map.items()
            if k not in r_map and (forward_only or not unwrap_optional(v)[1])
        }
        only_right = {
            k for k, v in r_map.items() if k not in l_map and not unwrap_optional(v)[1]
        }
        if only_left or only_right:
            raise UnionSchemaMismatchError.from_column_sets(only_left, only_right)

        widened: dict[str, Any] = {}
        for name in dict.fromkeys([*l_map, *r_map]):
            if name in l_map and name in r_map:
                widened[name] = self._pick_target_type(
                    (), name, l_map[name], r_map[name], forward_only=forward_only
                )
            else:
                widened[name] = l_map[name] if name in l_map else r_map[name]

        target_schema = SignalSchema(widened)
        self._check_duplicate_sql_columns(target_schema.graph)
        self._check_serializable_target(widened)

        sides = (_Side(), _Side())
        for side_idx, src_graph in enumerate((l_schema.graph, r_schema.graph)):
            for name, dst_node in target_schema.graph.roots.items():
                if (src_node := src_graph.roots.get(name)) is not None:
                    self._project_type(sides[side_idx], side_idx, src_node, dst_node)
                else:
                    self._project_missing(sides[side_idx], side_idx, dst_node)

        res: list[T] = []
        for chain, vals, src_cols, side in (
            (left, l_map, self._db_cols[0], sides[0]),
            (right, r_map, self._db_cols[1], sides[1]),
        ):
            changed = bool(side.add) or any(
                vals.get(k) is not v for k, v in widened.items()
            )
            if changed:
                schema = SignalSchema(
                    ({"sys": vals["sys"]} if "sys" in vals else {}) | widened
                )
                if side.add:
                    dropped = frozenset(
                        src_cols - set(schema.db_signals()) - side.add.keys()
                    )
                    query = chain._query.mutate(
                        *side.add.items(), _dropped_cols=dropped
                    )
                else:
                    query = chain._query
                chain = chain._evolve(query=query, signal_schema=schema)
            res.append(chain)
        return res[0], res[1]


def union_chains(
    left: "T",
    right: "T",
    *,
    widen: bool = True,
    forward_only: bool = False,
) -> "T":
    """Align schemas and union two chains (forward-only for delta updates)."""
    aligned_left, aligned_right = _UnionSchemaWidener(
        left.session.catalog.warehouse.db.dialect
    ).align(left, right, widen=widen, forward_only=forward_only)
    return aligned_left._evolve(
        query=aligned_left._query.union(aligned_right._query),
        signal_schema=aligned_left.signals_schema.clone_without_sys_signals(),
    )
