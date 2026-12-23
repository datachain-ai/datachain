from typing import TYPE_CHECKING

from datachain.lazy import lazy_exports

if TYPE_CHECKING:
    from datachain.checks.matching import patterns, pii  # noqa: F401
    from datachain.checks.robotics_checks import (  # noqa: F401
        RoboticsCheck,
        RoboticsCheckSpec,
        check_episode,
        robotics,
    )
    from datachain.checks.security import canary, secrets  # noqa: F401
    from datachain.checks.spec import CheckSpec  # noqa: F401
    from datachain.checks.types import Check  # noqa: F401
    from datachain.checks.validation import media, schema  # noqa: F401

_LAZY = {
    "Check": "datachain.checks.types:Check",
    "CheckSpec": "datachain.checks.spec:CheckSpec",
    "RoboticsCheck": "datachain.checks.robotics_checks:RoboticsCheck",
    "RoboticsCheckSpec": "datachain.checks.robotics_checks:RoboticsCheckSpec",
    "check_episode": "datachain.checks.robotics_checks:check_episode",
    "robotics": "datachain.checks.robotics_checks:robotics",
    "canary": "datachain.checks.security:canary",
    "media": "datachain.checks.validation:media",
    "patterns": "datachain.checks.matching:patterns",
    "pii": "datachain.checks.matching:pii",
    "schema": "datachain.checks.validation:schema",
    "secrets": "datachain.checks.security:secrets",
}

__all__ = list(_LAZY)

lazy_exports(globals(), _LAZY)
