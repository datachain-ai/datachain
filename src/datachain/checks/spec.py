import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from datachain.checks.types import Check
from datachain.lib.udf import BindContext, BoundSpec
from datachain.lib.utils import DataChainParamsError


@dataclass(frozen=True)
class CheckSpec(BoundSpec):
    """A configured deterministic check (`dc.checks.*`) for `.map()`."""

    name: str
    col: str
    fn: Callable[..., Check]
    config: tuple[tuple[str, Any], ...] = ()
    salt: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.col, str) or not self.col:
            raise ValueError("col must be a non-empty column name")

    def input_columns(self) -> list[str]:
        return [self.col]

    @property
    def output_count(self) -> int:
        return 1

    def identity(self) -> str:
        """Return a deterministic SHA-256 cache key over check config and salt."""
        payload = [
            self.name,
            self.fn.__module__,
            self.fn.__qualname__,
            self.col,
            dict(self.config),
            self.salt,
        ]
        raw = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def evaluate(self, value: Any) -> Check:
        """Evaluate the check on a single row's input column value."""
        return self.fn(value, **dict(self.config))

    def bind(self, ctx: BindContext) -> Callable[..., Check]:
        if ctx.target is not None and (
            getattr(ctx.target, "is_output_batched", False)
            or getattr(ctx.target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                f"{self.name}() processes one row at a time; use .map()"
            )
        cache_id = self.identity()

        def run(v0: Any, _id: str = cache_id) -> Check:
            return self.evaluate(v0)

        run.__name__ = run.__qualname__ = self.name.replace(".", "_")
        return run


_RowCheck = CheckSpec
