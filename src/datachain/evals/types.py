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
        ```py
        import datachain as dc
        from datachain.evals import Score

        trials = dc.read_values(task_id=["t1", "t2"])
        verdicts = dc.read_values(task_id=["t1", "t2"], ok=[True, False]).map(
            grade=lambda ok: Score(value=float(ok), passed=ok),
            output=Score,
        )
        scored = trials.merge(verdicts, on="task_id")
        ```
    """

    value: float | None = None
    passed: bool | None = None
    verdict: ScoreVerdict | None = None
    source: str = ""
    config_hash: str = ""
    input_hash: str = ""
    rationale: str | None = None
    error: str | None = None
    usage: Usage | None = None


class Outcome(DataModel):
    """Factual trial outcome, separate from judge scores.

    Statuses:
    - `"success"`: trial succeeded.
    - `"failure"`: policy/agent fault, including safety violations.
    - `"error"`: hardware or infrastructure fault.
    - `"incomplete"`: unfinished trial.
    """

    status: OutcomeStatus
    cause: str | None = None
    detail: str | None = None


class Issue(DataModel):
    """Non-fatal data or indexing issue attached to a row."""

    kind: str
    detail: str = ""
    file: File | None = None
