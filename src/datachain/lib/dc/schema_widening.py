import keyword
from typing import TYPE_CHECKING, Any, Generic, TypeVar, get_args, get_origin

from pydantic import BaseModel

from datachain.error import UnionSchemaMismatchError
from datachain.lib.data_model import (
    DataModel,
    resolve_added_columns_origin,
    union_layout,
    unwrap_optional,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.schema.graph import (
    SchemaGraph,
    SchemaNode,
    ascii_lower,
)
from datachain.lib.schema.serialization import (
    format_type_str,
    is_real_builtin_model,
    serialize_schema,
)
from datachain.lib.schema.transform import same_type as _same_type
from datachain.lib.signal_schema import SignalSchema, SignalSchemaError
from datachain.lib.utils import DataChainColumnError
from datachain.query.schema import Column
from datachain.query.schema_sql import (
    added_field_expr,
    coerce_type,
    node_presence_expr,
    node_sql_type,
    optional_tag_expr,
    presence_predicate,
    typed_null_expr,
)
from datachain.sql.types import Array, SQLType

if TYPE_CHECKING:
    from .datachain import DataChain

T = TypeVar("T", bound="DataChain")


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


def _builtin_added_base(file_cls: type[DataModel]) -> type[DataModel]:
    for base in file_cls.__mro__:
        if (
            isinstance(base, type)
            and issubclass(base, DataModel)
            and bool(base._ADDED_COLUMNS)
            and is_real_builtin_model(base, ModelStore._base_name(base))
        ):
            return base
    return file_cls


def _compatible_file_origins(
    src_file: type[DataModel], dst_file: type[DataModel]
) -> bool:
    if issubclass(src_file, dst_file) or issubclass(dst_file, src_file):
        return True
    if ModelStore._base_name(src_file) != ModelStore._base_name(dst_file):
        return False
    src_base = _builtin_added_base(src_file)
    dst_base = _builtin_added_base(dst_file)
    return issubclass(src_base, dst_base) or issubclass(dst_base, src_base)


def _element_types(left: Any, right: Any) -> tuple[Any, Any] | None:
    """Element types of two lists, or value types of two dicts keyed alike."""
    origin = get_origin(left)
    if origin not in (list, dict) or origin is not get_origin(right):
        return None
    l_args, r_args = get_args(left), get_args(right)
    if (
        not l_args
        or len(l_args) != len(r_args)
        or not all(map(_same_type, l_args[:-1], r_args[:-1]))
    ):
        return None
    return l_args[-1], r_args[-1]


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


class _UnionSchemaWidener(Generic[T]):
    """Align compatible schemas for ``union()`` and ``delta`` by promoting ``T`` to
    ``Optional[T]`` and projecting typed SQL ``NULL``s for additive ``Optional``
    columns and nested ``DataModel`` fields.

    Two-phase design:
    1. Choose the target schema without mutating queries or synthesizing new classes
       (for nested ``DataModel`` fields, one side must already be a compatible
       superset of the other).
    2. Project each input side onto that target schema once.
    """

    def __init__(self, left: "T", right: "T", *, forward_only: bool) -> None:
        self.forward_only = forward_only
        self._dialect = left.session.catalog.warehouse.dialect
        self._chains = (left, right)
        self._graphs = (
            left.signals_schema.clone_without_sys_signals().graph,
            right.signals_schema.clone_without_sys_signals().graph,
        )
        self._sql_types = tuple(
            chain._query.infer_sql_types({n.db_name for n in graph.all_leaves})
            for chain, graph in zip(self._chains, self._graphs, strict=True)
        )
        self._add: tuple[dict[str, Any], dict[str, Any]] = ({}, {})

    # ── Phase 1: Pure target-schema selection ────────────────────────────────

    def _added_col_origin(
        self, side: int, path: tuple[str, ...], field_name: str
    ) -> type[DataModel] | None:
        """Model whose added column ``field_name`` this side's stored model predates."""
        dotted = ".".join(path)
        narrow = self._graphs[side].by_dotted.get(dotted)
        wide = self._graphs[1 - side].by_dotted.get(dotted)
        narrow_cls = narrow.model_cls if narrow is not None else None
        origin = resolve_added_columns_origin(wide.model_cls if wide else None)
        narrow_origin = resolve_added_columns_origin(narrow_cls)
        if (
            origin is None
            or narrow_origin is None
            or field_name not in origin._ADDED_COLUMNS
            or not origin._inherits_added_field(field_name)
            or not narrow_origin._inherits_added_field(field_name)
            or getattr(narrow_cls, "_partial_fingerprint", None) is None
            or field_name in getattr(narrow_cls, "_excluded_file_fields", ())
        ):
            return None
        return origin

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
        if (elems := _element_types(src_inner, dst_inner)) is not None:
            return self._can_widen_type_to(
                *elems, src_side=src_side, path=path, in_collection=True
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
        src_file = resolve_added_columns_origin(src_model)
        dst_file = resolve_added_columns_origin(dst_model)
        if (src_file is None) != (dst_file is None) or (
            src_file is not None
            and dst_file is not None
            and (
                not _compatible_file_origins(src_file, dst_file)
                or any(
                    f in src_fields
                    and src_file._inherits_added_field(f)
                    != dst_file._inherits_added_field(f)
                    for f in src_file._ADDED_COLUMNS | dst_file._ADDED_COLUMNS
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
            if not in_collection and (
                self._added_col_origin(src_side, path, k) is not None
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
    ) -> Any:
        if _same_type(l_type, r_type):
            return r_type if self.forward_only else l_type

        l_layout, r_layout = union_layout(l_type), union_layout(r_type)
        l_inner, l_opt = unwrap_optional(l_type)
        r_inner, r_opt = unwrap_optional(r_type)
        multi_arm = (l_layout is not None and l_layout.use_slots) or (
            r_layout is not None and r_layout.use_slots
        )

        if not multi_arm and not (self.forward_only and l_opt and not r_opt):
            if _same_type(l_inner, r_inner):
                return (r_inner | None) if self.forward_only else (l_inner | None)

            col_path = (*path, name)
            if ModelStore.is_pydantic(l_inner) and ModelStore.is_pydantic(r_inner):
                chosen = self._pick_model_target(
                    col_path,
                    l_inner,
                    r_inner,
                    in_collection=in_collection,
                )
                if chosen is not None:
                    return (chosen | None) if (l_opt or r_opt) else chosen
                self._raise_model_mismatch(
                    col_path,
                    l_inner,
                    r_inner,
                    in_collection=in_collection,
                )

            if (elems := _element_types(l_inner, r_inner)) is not None:
                elem = self._pick_target_type(path, name, *elems, in_collection=True)
                merged = get_origin(l_inner)[(*get_args(l_inner)[:-1], elem)]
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
        if self.forward_only:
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
                not self.forward_only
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

    def _resolved_col_type(self, side: int, db_name: str, default_type: Any) -> Any:
        if isinstance(default_type, Array):
            return default_type
        phys = self._sql_types[side].get(db_name) or self._sql_types[1 - side].get(
            db_name
        )
        if phys is None or isinstance(phys, Array):
            return default_type
        if getattr(default_type, "dc_nullable", False):
            return SQLType.as_nullable(phys)
        return phys

    def _project_missing(self, side: int, dst_node: SchemaNode) -> None:
        parent_path = dst_node.path[:-1]
        if (
            orig := self._added_col_origin(side, parent_path, dst_node.raw_name)
        ) is not None:
            pnode = self._graphs[side].by_dotted.get(".".join(parent_path))
            presence = pnode.presence if pnode is not None else None
            self._add[side][dst_node.db_name] = added_field_expr(
                orig, dst_node.raw_name, presence
            )
            return
        for leaf in dst_node.iter_leaves(include_sentinels=True):
            col_type = self._resolved_col_type(side, leaf.db_name, node_sql_type(leaf))
            self._add[side][leaf.db_name] = typed_null_expr(col_type, self._dialect)

    def _project_type(
        self,
        side: int,
        src_node: SchemaNode,
        dst_node: SchemaNode,
    ) -> None:
        if _same_type(src_node.typ, dst_node.typ):
            return
        add = self._add[side]
        src_opt = unwrap_optional(src_node.typ)[1]
        dst_opt = unwrap_optional(dst_node.typ)[1]

        if src_node.model_cls is not None and dst_node.model_cls is not None:
            for dst_child in dst_node.data_children:
                if (
                    src_child := src_node.children_by_name.get(dst_child.raw_name)
                ) is not None:
                    self._project_type(side, src_child, dst_child)
                else:
                    self._project_missing(side, dst_child)
        else:
            # Re-type narrow Array columns when element nullability widens.
            src_sql_t = node_sql_type(src_node)
            dst_sql_t = node_sql_type(dst_node)
            if (
                isinstance(dst_sql_t, Array)
                and isinstance(src_sql_t, Array)
                and src_sql_t.to_dict() != dst_sql_t.to_dict()
            ):
                add[dst_node.db_name] = coerce_type(Column(dst_node.db_name), dst_sql_t)

        if dst_opt and not src_opt:
            for leaf in dst_node.iter_leaves(include_sentinels=False):
                col_type = self._resolved_col_type(
                    side, leaf.db_name, node_sql_type(leaf)
                )
                if leaf.db_name in add:
                    if isinstance(col_type, SQLType) and col_type.dc_nullable:
                        add[leaf.db_name] = coerce_type(add[leaf.db_name], col_type)
                else:
                    add[leaf.db_name] = coerce_type(Column(leaf.db_name), col_type)
            if dst_node.kind == "optional_model":
                enc = src_node.enclosing_guard
                tc, tag = optional_tag_expr(
                    dst_node,
                    presence_predicate(enc.presence) if enc is not None else None,
                )
                add[tc] = tag
        elif dst_opt and src_opt and dst_node.kind == "optional_model":
            tc, tag = optional_tag_expr(dst_node, node_presence_expr(dst_node))
            add[tc] = tag

    # ── Entry point ──────────────────────────────────────────────────────────

    def align(self) -> "tuple[T, T]":
        l_map, r_map = (
            {name: node.typ for name, node in graph.roots.items()}
            for graph in self._graphs
        )
        only_left = {
            k
            for k, v in l_map.items()
            if k not in r_map and (self.forward_only or not unwrap_optional(v)[1])
        }
        only_right = {
            k for k, v in r_map.items() if k not in l_map and not unwrap_optional(v)[1]
        }
        if only_left or only_right:
            raise UnionSchemaMismatchError.from_column_sets(only_left, only_right)

        widened = {**l_map, **r_map}
        for name in [name for name in l_map if name in r_map]:
            widened[name] = self._pick_target_type((), name, l_map[name], r_map[name])

        target = SignalSchema(widened)
        _check_duplicate_sql_columns(target.graph)
        try:
            serialize_schema(widened, register_pydantic=False)
        except SignalSchemaError as exc:
            raise UnionSchemaMismatchError(f"Cannot perform union. {exc}") from exc

        left, right = (self._project(side, target) for side in (0, 1))
        return left, right

    def _project(self, side: int, target: SignalSchema) -> "T":
        chain, graph, add = self._chains[side], self._graphs[side], self._add[side]
        for name, dst_node in target.graph.roots.items():
            if (src_node := graph.roots.get(name)) is not None:
                self._project_type(side, src_node, dst_node)
            else:
                self._project_missing(side, dst_node)
        query = chain._query
        if add:
            src_cols = {n.db_name for n in graph.all_leaves}
            target_cols = {n.db_name for n in target.graph.all_leaves}
            dropped = frozenset(src_cols - target_cols - add.keys())
            query = query.mutate(*add.items(), _dropped_cols=dropped)
        elif all(
            name in graph.roots and graph.roots[name].typ is typ
            for name, typ in target.values.items()
        ):
            return chain
        return chain._evolve(query=query, signal_schema=target)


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


def _validate_strict_union(left: "DataChain", right: "DataChain") -> None:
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
    _check_duplicate_sql_columns(left.signals_schema.graph, ignore_sys=True)


def union_chains(
    left: "T",
    right: "T",
    *,
    widen: bool = True,
    forward_only: bool = False,
) -> "T":
    """Align schemas and union two chains (forward-only for delta updates)."""
    if widen:
        left, right = _UnionSchemaWidener(
            left, right, forward_only=forward_only
        ).align()
    else:
        _validate_strict_union(left, right)
    return left._evolve(
        query=left._query.union(right._query),
        signal_schema=left.signals_schema.clone_without_sys_signals(),
    )
