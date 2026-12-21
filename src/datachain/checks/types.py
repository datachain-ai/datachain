from typing import Literal, Self

from pydantic import Field, model_validator

from datachain.lib.data_model import DataModel

CheckStatus = Literal["pass", "fail", "error"]


class Check(DataModel):
    """Result of a deterministic check (`dc.checks.*`).

    State contract:
        - `status == "pass"`: `rules` and `details` are empty and `error is None`.
        - `status == "fail"`: `rules` is non-empty (`error` may also be set if a
          read failed after partial findings were already recorded).
        - `status == "error"`: `rules` and `details` are empty and `error` is
          set (checking failed with no confirmed findings).

    Attributes:
        status: `"pass"` when clean, `"fail"` when one or more rules fired, or
            `"error"` when the check could not finish (see `error`).
        rules: Unique rule identifiers that fired, in deterministic first-seen
            order (empty when `"pass"` or `"error"`).
        details: Capped diagnostic entries (at most 100 entries plus an optional
            `"... (+N more)"` overflow note). Matched text values are never
            stored.
        error: Why the check could not finish (`None` when fully evaluated).
    """

    status: CheckStatus = "pass"
    rules: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def _validate_state(self) -> Self:
        if self.error is not None and not self.error.strip():
            raise ValueError("Check.error must be non-empty when set")
        if self.status == "pass":
            if self.rules or self.details or self.error is not None:
                raise ValueError(
                    "Check(status='pass') cannot have rules, details, or error"
                )
        elif self.status == "fail":
            if not self.rules:
                raise ValueError("Check(status='fail') requires at least one rule")
        elif self.rules or self.details or self.error is None:
            raise ValueError(
                "Check(status='error') requires error and cannot have rules or details"
            )
        return self
