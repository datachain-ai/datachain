from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from datachain.lib.convert.flatten import _field_kinds, _leaf_count
from datachain.lib.data_model import UnionLayout, arm_for_tag
from datachain.lib.model_store import ModelStore

# Hydrates one model arm of a union: (arm_model, row, pos) -> (value, next_pos).
ModelReader = Callable[[type[BaseModel], Sequence[Any], int], tuple[Any, int]]

# The value of a column the data lacks. Its field is left out of the model's
# arguments, so the model takes the field's default as pydantic gives it.
ABSENT: Any = object()


def unflatten_to_json(model: type[BaseModel], row: Sequence[Any], pos: int = 0) -> dict:
    return unflatten_to_json_pos(model, row, pos)[0]


def _arm_width(arm: Any) -> int:
    if (fr := ModelStore.to_pydantic(arm)) is not None:
        return _leaf_count(fr)
    return 1


def read_union(
    layout: UnionLayout,
    row: Sequence[Any],
    pos: int,
    read_model: ModelReader,
) -> tuple[Any, int]:
    """Read a tagged-union value: the ``_type_tag`` then every arm's columns,
    hydrating only the active arm. A NULL ``_type_tag`` reads back as None, and an
    ABSENT one as ABSENT."""
    if (tag := row[pos]) is ABSENT:
        return ABSENT, pos + 1 + sum(map(_arm_width, layout.arms))
    active = arm_for_tag(layout, tag)
    pos += 1
    result: Any = None
    for arm in layout.arms:
        if arm is active:
            if (fr := ModelStore.to_pydantic(arm)) is not None:
                result, pos = read_model(fr, row, pos)
            else:
                result, pos = row[pos], pos + 1
        else:
            pos += _arm_width(arm)
    return result, pos


def unflatten_to_json_pos(
    model: type[BaseModel],
    row: Sequence[Any],
    pos: int = 0,
    build_model: Callable[[type[BaseModel], dict], Any] | None = None,
) -> tuple[dict, int]:
    """``build_model`` instantiates a union's model arm, so the stored tag decides it
    and not the enclosing model's own validation."""

    def read_arm(fr: type[BaseModel], r: Sequence[Any], p: int) -> tuple[Any, int]:
        fields, p = unflatten_to_json_pos(fr, r, p, build_model)
        return (fields if build_model is None else build_model(fr, fields)), p

    res: dict[str, Any] = {}
    for name, kind, layout in _field_kinds(model):
        if layout is not None:
            value, pos = read_union(layout, row, pos, read_arm)
        elif kind.is_model:
            value, pos = unflatten_to_json_pos(kind.inner, row, pos, build_model)
        else:
            value, pos = row[pos], pos + 1
        if value is not ABSENT:
            res[name] = value
    return res, pos
