from datachain.lib.data_model import DataModel
from datachain.lib.file import File


class Finding(DataModel):
    """Single rule violation emitted by a deterministic check."""

    rule: str
    detail: str
    offset: int | None = None
    file: File | None = None


class Check(DataModel):
    """Result of a deterministic zero-token check (`dc.checks.*`).

    In `evals.compare()`, `Check(passed=True)` counts as `1.0` and
    `Check(passed=False)` counts as `0.0`.
    """

    passed: bool
    findings: list[Finding]
    source: str
