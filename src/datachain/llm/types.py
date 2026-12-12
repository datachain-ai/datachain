import math
from collections.abc import Iterable
from typing import Any, ClassVar

from pydantic import BaseModel

_INT64_MAX = (1 << 63) - 1


def _token_int(value: Any) -> int | None:
    ok = isinstance(value, int) and not isinstance(value, bool)
    return value if ok and 0 <= value <= _INT64_MAX else None


def _cost_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        val = float(value)
    except OverflowError:
        return None
    return (0.0 if val == 0.0 else val) if math.isfinite(val) and val >= 0.0 else None


def _sum_tokens(values: Iterable[Any]) -> int | None:
    vals = [v for x in values if (v := _token_int(x)) is not None]
    return min(sum(vals), _INT64_MAX) if vals else None


def _sum_costs(values: Iterable[Any]) -> float | None:
    raw = list(values)
    if not raw:
        return None
    parsed = [_cost_float(v) for v in raw]
    if any(v is None for v in parsed):
        return None
    return _cost_float(sum(v for v in parsed if v is not None))


class Usage(BaseModel):
    """Token counts, optional cache/reasoning/cost metadata, and model for an LLM call.

    Emitted as a second column when ``include_usage=True``.
    ``output_tokens`` is always 0 for embeddings. ``model`` is the provider's
    reported model name (shows which ``fallback`` answered), or ``""``.
    """

    _version: ClassVar[int] = 1

    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    cache_read_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None
