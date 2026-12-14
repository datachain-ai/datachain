import math
import threading
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from datachain.lib.data_model import DataModel

if TYPE_CHECKING:
    from datachain.lib.udf import BindContext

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


class Usage(DataModel):
    """Token counts, optional cache/reasoning/cost metadata, and model for an LLM call.

    Emitted by `dc.llm.usage()` inside `.map()` or `.fill_map()` (or as a
    second column with deprecated `include_usage=True`). `output_tokens` is
    always 0 for embeddings. `model` is the provider's reported model name
    (shows which `fallback` answered), or `""` when empty or aggregated across
    multiple distinct models.
    """

    _version: ClassVar[int] = 2
    _compat_versions: ClassVar[tuple[type[DataModel], ...]] = ()

    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    cache_read_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None


class _UsageV1(DataModel):
    """Legacy `Usage@v1` without cache/reasoning/cost fields (for saved v1 datasets)."""

    _version: ClassVar[int] = 1
    _modelstore_base_name: ClassVar[str] = "Usage"
    _compat_target: ClassVar[type[DataModel]] = Usage

    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    def _to_compat(self) -> Usage:
        return Usage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            model=self.model,
        )


class _UsageV0(DataModel):
    """Legacy unversioned `Usage` (0.59) with `input_tokens` and `output_tokens`."""

    _version: ClassVar[int] = 0
    _modelstore_base_name: ClassVar[str] = "Usage"
    _compat_target: ClassVar[type[DataModel]] = Usage

    input_tokens: int = 0
    output_tokens: int = 0

    def _to_compat(self) -> Usage:
        return Usage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )


Usage._compat_versions = (_UsageV1, _UsageV0)


def sum_usage(usages: Sequence[Usage | None]) -> Usage:
    """Aggregate multiple `Usage` records into one, preserving unknown costs."""
    present = [u for u in usages if u is not None]
    if not present:
        return Usage()
    models = {u.model for u in present}
    return Usage(
        input_tokens=_sum_tokens(u.input_tokens for u in present) or 0,
        output_tokens=_sum_tokens(u.output_tokens for u in present) or 0,
        model=next(iter(models)) if len(models) == 1 else "",
        cache_read_tokens=_sum_tokens(u.cache_read_tokens for u in present),
        reasoning_tokens=_sum_tokens(u.reasoning_tokens for u in present),
        cost_usd=_sum_costs(u.cost_usd if u is not None else None for u in usages),
    )


class _UsageCollector:
    """Thread-local, pickle-safe per-`.map()` / `.fill_map()` buffer for row `Usage`."""

    def __init__(self) -> None:
        self._local = threading.local()

    def __reduce__(self) -> tuple[type["_UsageCollector"], tuple[()]]:
        return (type(self), ())

    def _slots(self) -> dict[str, list[Usage | None]]:
        slots: dict[str, list[Usage | None]] | None = getattr(
            self._local, "slots", None
        )
        if slots is None:
            slots = {}
            self._local.slots = slots
        return slots

    def reset(self, signal: str) -> None:
        self._slots()[signal] = []

    def record(self, signal: str, usage: Usage | None) -> None:
        self._slots().setdefault(signal, []).append(usage)

    def read(self, signals: Sequence[str]) -> Usage:
        slots = self._slots()
        return sum_usage([u for s in signals for u in slots.get(s, ())])


def get_usage_collector(ctx: "BindContext") -> _UsageCollector | None:
    """Return shared per-`.map()` / `.fill_map()` collector if any sibling reads it."""
    if ctx.shared is None or not (
        ctx.siblings
        and any(getattr(v, "consumes_usage", False) for v in ctx.siblings.values())
    ):
        return None
    return ctx.shared.setdefault("llm_usage", _UsageCollector())
