from typing import TYPE_CHECKING

from datachain.lazy import lazy_exports

if TYPE_CHECKING:
    from datachain.evals.judges import JudgeSpec, Windowed, judge  # noqa: F401
    from datachain.evals.pair_by import pair_by  # noqa: F401
    from datachain.evals.types import Score  # noqa: F401

_LAZY = {
    "JudgeSpec": "datachain.evals.judges:JudgeSpec",
    "Score": "datachain.evals.types:Score",
    "Windowed": "datachain.evals.judges:Windowed",
    "judge": "datachain.evals.judges:judge",
    "pair_by": "datachain.evals.pair_by:pair_by",
}

__all__ = list(_LAZY)

lazy_exports(globals(), _LAZY)
