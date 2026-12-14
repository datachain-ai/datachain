from typing import Self

from pydantic import Field, model_validator

from datachain.lib.data_model import DataModel


class Check(DataModel):
    """Result of a deterministic check (`dc.checks.*`).

    State contract:
        - `passed is True`: `rules` and `details` are empty and `error is None`.
        - `passed is False`: `rules` is non-empty (`error` may also be set if a
          read failed after partial findings were recorded).
        - `passed is None`: `rules` and `details` are empty and `error` is set.

    Attributes:
        passed: `True` when clean, `False` when one or more rules fired, or
            `None` when the check could not run (see `error`).
        rules: Unique rule identifiers that fired, in deterministic first-seen
            order (empty when clean or unread).
        details: Capped diagnostic entries (at most 100 entries plus an optional
            `"... (+N more)"` overflow note). Matched text values are never
            stored.
        error: Why the check could not finish (`None` when fully evaluated).
    """

    passed: bool | None
    rules: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def _validate_state(self) -> Self:
        if self.passed is True:
            if self.rules or self.details or self.error is not None:
                raise ValueError(
                    "Check(passed=True) cannot have rules, details, or error"
                )
        elif self.passed is False:
            if not self.rules:
                raise ValueError("Check(passed=False) requires at least one rule")
        elif self.rules or self.details or self.error is None:
            raise ValueError(
                "Check(passed=None) requires error and cannot have rules or details"
            )
        return self
