import copy
import hashlib
import json
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from datachain.checks.types import Check, Finding
from datachain.lib.udf import BindContext, BoundSpec
from datachain.lib.utils import DataChainParamsError


class CheckSpec(BoundSpec):
    """Base class for deterministic checks usable in `.map()`."""

    col: str
    spec_name: str = "checks"

    def __post_init__(self) -> None:
        if not isinstance(self.col, str) or not self.col:
            raise ValueError("col must be a non-empty column name")

    def input_columns(self) -> list[str]:
        return [self.col]

    @property
    def output_count(self) -> int:
        return 1

    def identity(self) -> str:
        """Return a deterministic SHA-256 cache key over the check configuration."""
        payload = {"check": self.spec_name, **asdict(self)}  # type: ignore[call-overload]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @abstractmethod
    def evaluate(self, value: Any) -> Check:
        """Evaluate the check on a single row's input column value."""

    def _result(self, findings: list[Finding]) -> Check:
        return Check(passed=not findings, findings=findings, source=self.spec_name)

    def _fail(self, rule: str, detail: str) -> Check:
        return self._result([Finding(rule=rule, detail=detail)])

    def bind(self, ctx: BindContext) -> Callable:
        if ctx.target is not None and (
            getattr(ctx.target, "is_output_batched", False)
            or getattr(ctx.target, "is_input_batched", False)
        ):
            raise DataChainParamsError(
                f"{self.spec_name}() processes one row at a time; use .map()"
            )
        # Snapshot mutable config so post-bind edits cannot diverge from `_id`.
        spec = copy.deepcopy(self)
        cache_id = spec.identity()

        def run(v0, _id=cache_id) -> Check:
            return spec.evaluate(v0)

        run.__name__ = run.__qualname__ = spec.spec_name.replace(".", "_")
        return run
