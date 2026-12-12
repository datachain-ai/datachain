from typing import Literal

from datachain.lib.data_model import DataModel
from datachain.lib.file import File
from datachain.llm.types import Usage

OutcomeStatus = Literal["success", "failure", "error", "incomplete"]
ScoreVerdict = Literal["pass", "fail", "abstain"]


class Score(DataModel):
    """Score from a verifier or LLM judge.

    Failures go into `error` (never `0.0` or `passed=False`). Abstentions set
    `verdict="abstain"` with `value=None` and `passed=None`, distinct from
    errors and failures.

    Example:
        Join external verdicts from CSV (e.g., columns `task_id,passed`):

        ```py
        ext = dc.read_csv("verdicts.csv")
        ext = ext.map(ext=lambda passed: Score(passed=passed), output=Score)
        chain = chain.merge(ext, on="task_id", validate="m:1")
        ```
    """

    value: float | None = None
    passed: bool | None = None
    verdict: ScoreVerdict | None = None
    verdict_source: str | None = None
    source: str = ""
    config_hash: str = ""
    input_hash: str = ""
    rationale: str | None = None
    metadata_json: str | None = None
    citations_json: str | None = None
    error: str | None = None
    usage: Usage | None = None


class Outcome(DataModel):
    """Factual trial outcome, separate from judge scores.

    Statuses:
    - `"success"`: trial succeeded (`1.0`).
    - `"failure"`: policy/agent fault, including safety violations (`0.0`).
    - `"error"`: hardware/infra fault (excluded by default in arm comparisons).
    - `"incomplete"`: unfinished trial (treated as `unscored`).
    """

    status: OutcomeStatus
    cause: str | None = None
    detail: str | None = None


class Issue(DataModel):
    """Non-fatal data or indexing issue attached to a row."""

    kind: str
    detail: str = ""
    file: File | None = None
