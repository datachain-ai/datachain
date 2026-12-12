from datachain.lib.data_model import DataModel
from datachain.lib.file import File


class Finding(DataModel):
    """Single rule violation emitted by a deterministic check."""

    rule: str
    detail: str
    offset: int | None = None
    file: File | None = None


class Check(DataModel):
    """Result of a deterministic zero-token check (`dc.checks.*`)."""

    passed: bool
    findings: list[Finding]
    source: str
