from typing import TYPE_CHECKING

from datachain.lazy import lazy_exports

if TYPE_CHECKING:
    from datachain.evals.comparison import compare, diff  # noqa: F401
    from datachain.evals.judges import JudgeSpec, Windowed, judge  # noqa: F401
    from datachain.evals.metrics import pass_at_k, pass_hat_k  # noqa: F401
    from datachain.evals.pairing import pair_by  # noqa: F401
    from datachain.evals.types import Score  # noqa: F401
    from datachain.evals.validation import validate  # noqa: F401

_LAZY = {
    "JudgeSpec": "datachain.evals.judges:JudgeSpec",
    "Score": "datachain.evals.types:Score",
    "Windowed": "datachain.evals.judges:Windowed",
    "compare": "datachain.evals.comparison:compare",
    "diff": "datachain.evals.comparison:diff",
    "judge": "datachain.evals.judges:judge",
    "pair_by": "datachain.evals.pairing:pair_by",
    "pass_at_k": "datachain.evals.metrics:pass_at_k",
    "pass_hat_k": "datachain.evals.metrics:pass_hat_k",
    "validate": "datachain.evals.validation:validate",
}

__all__ = list(_LAZY)

lazy_exports(globals(), _LAZY)
