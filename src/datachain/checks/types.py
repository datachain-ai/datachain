from datachain.lib.data_model import DataModel
from datachain.lib.file import File


class Finding(DataModel):
    """Single rule violation emitted by a deterministic check.

    Attributes:
        rule: Identifier of the rule that triggered (e.g. `"openai"`,
            `"canary"`, `"rate_out_of_tolerance"`, `"robot_type_mismatch"`).
        detail: Human-readable explanation (`"[redacted]"` for secrets so raw
            credentials are never persisted).
        offset: Character offset in the scanned text or file, when applicable.
        file: Source `File` where the violation was found, when scanning files.
    """

    rule: str
    detail: str
    offset: int | None = None
    file: File | None = None


class Check(DataModel):
    """Result of a deterministic zero-token check (`dc.checks.*`)."""

    passed: bool
    findings: list[Finding]
    source: str
