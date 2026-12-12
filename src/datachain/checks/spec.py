import hashlib
import json
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from datachain.checks.types import Check, Finding
from datachain.lib.udf import BindContext, RowSpec


class CheckSpec(RowSpec):
    """Base class for deterministic checks usable in ``.map()`` / ``.fill_map()``."""

    col: str
    spec_name: str = "checks"
    return_type: Any = Check

    def __post_init__(self) -> None:
        if not isinstance(self.col, str) or not self.col:
            raise ValueError("col must be a non-empty column name")

    def input_columns(self) -> list[str]:
        return [self.col]

    def identity(self) -> str:
        """Return a deterministic SHA-256 cache key over the check configuration."""
        payload = {"check": self.spec_name, **asdict(self)}  # type: ignore[call-overload]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @abstractmethod
    def evaluate(self, *values: Any) -> Check:
        """Evaluate the check on a single row's input column values."""

    def _result(self, findings: list[Finding]) -> Check:
        return Check(passed=not findings, findings=findings, source=self.spec_name)

    def _fail(self, rule: str, detail: str) -> Check:
        return self._result([Finding(rule=rule, detail=detail)])

    def bind(self, ctx: BindContext) -> Callable:
        self._validate_target(ctx.target)
        return self._bind_row(self.evaluate, self.identity(), ctx=ctx)
