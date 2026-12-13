from pydantic import Field

from datachain.lib.data_model import DataModel


class Check(DataModel):
    """Result of a deterministic check (`dc.checks.*`).

    Attributes:
        passed: `True` when clean, `False` when one or more rules fired, or
            `None` when the check could not run (see `error`).
        rules: Rule identifiers that fired (empty when clean or errored).
        details: One short message per fired rule, matching `rules` by index.
        error: Why the check could not run (`None` when evaluated).
    """

    passed: bool | None = None
    rules: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
    error: str | None = None
