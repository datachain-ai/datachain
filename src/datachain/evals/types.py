from typing import Literal, Self

from pydantic import Field, model_validator

from datachain.lib.data_model import DataModel

ScoreStatus = Literal["ok", "abstain", "error"]


class Score(DataModel):
    """Score from a verifier or LLM judge.

    - `status="ok"`: evaluation succeeded (`value` is finite; `1.0`/`0.0` for
      pass/fail judges).
    - `status="abstain"`: judge declined due to insufficient evidence
      (`value=None`, explanation in `reason`).
    - `status="error"`: evaluation failed (`value=None`, error in `reason`);
      errors never become `0.0`.

    Example:
        ```py
        import datachain as dc
        from datachain.evals import Score

        trials = dc.read_values(task_id=["t1", "t2"])
        verdicts = dc.read_values(task_id=["t1", "t2"], ok=[True, False]).map(
            grade=lambda ok: Score(value=float(ok)),
            output=Score,
        )
        scored = trials.merge(verdicts, on="task_id")
        ```
    """

    value: float | None = Field(default=None, allow_inf_nan=False)
    status: ScoreStatus = "ok"
    reason: str = ""

    @model_validator(mode="after")
    def _validate_status_value(self) -> Self:
        if (self.status == "ok") != (self.value is not None):
            raise ValueError("Score.value must be set if and only if status == 'ok'")
        return self
