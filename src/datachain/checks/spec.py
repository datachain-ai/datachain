import copy
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from datachain.checks.types import Check
from datachain.lib.udf import BindContext, BoundSpec
from datachain.lib.utils import DataChainParamsError


@dataclass(frozen=True)
class _RowCheck(BoundSpec):
    """Single-column deterministic check adapter for `.map()`."""

    name: str
    col: str
    fn: Callable[..., Check]
    config: dict[str, Any] = field(default_factory=dict)
    salt: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.col, str) or not self.col:
            raise ValueError("col must be a non-empty column name")
        object.__setattr__(self, "config", copy.deepcopy(self.config))
        object.__setattr__(self, "salt", copy.deepcopy(self.salt))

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
            self.config,
            self.salt,
        ]
        raw = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def evaluate(self, value: Any) -> Check:
        """Evaluate the check on a single row's input column value."""
        return self.fn(value, **self.config)

    def bind(self, ctx: BindContext) -> Callable[..., Check]:
        if ctx.target is not None and (
            getattr(ctx.target, "is_output_batched", False)
            or getattr(ctx.target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                f"{self.name}() processes one row at a time; use .map()"
            )
        # Snapshot mutable config so post-bind edits cannot diverge from `_id`.
        spec = copy.deepcopy(self)
        cache_id = spec.identity()

        def run(v0: Any, _id: str = cache_id) -> Check:
            return spec.evaluate(v0)

        run.__name__ = run.__qualname__ = spec.name.replace(".", "_")
        return run
