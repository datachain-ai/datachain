from typing import TYPE_CHECKING

from datachain.lazy import lazy_exports

if TYPE_CHECKING:
    from datachain.evals._judge import JudgeSpec, Windowed, judge  # noqa: F401
    from datachain.evals.stats import compare, diff, validate_detector  # noqa: F401
    from datachain.evals.types import Issue, Outcome, Score  # noqa: F401

_LAZY = {
    "Issue": "datachain.evals.types:Issue",
    "JudgeSpec": "datachain.evals._judge:JudgeSpec",
    "Outcome": "datachain.evals.types:Outcome",
    "Score": "datachain.evals.types:Score",
    "Windowed": "datachain.evals._judge:Windowed",
    "compare": "datachain.evals.stats:compare",
    "diff": "datachain.evals.stats:diff",
    "judge": "datachain.evals._judge:judge",
    "validate_detector": "datachain.evals.stats:validate_detector",
}

__all__ = list(_LAZY)

lazy_exports(globals(), _LAZY)
