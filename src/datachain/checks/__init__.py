from typing import TYPE_CHECKING

from datachain.lazy import lazy_exports

if TYPE_CHECKING:
    from datachain.checks.robotics import compatible, sensors  # noqa: F401
    from datachain.checks.security import canary, secrets  # noqa: F401
    from datachain.checks.types import Check, Finding  # noqa: F401

_LAZY = {
    "Check": "datachain.checks.types:Check",
    "Finding": "datachain.checks.types:Finding",
    "canary": "datachain.checks.security:canary",
    "compatible": "datachain.checks.robotics:compatible",
    "secrets": "datachain.checks.security:secrets",
    "sensors": "datachain.checks.robotics:sensors",
}

__all__ = list(_LAZY)

lazy_exports(globals(), _LAZY)
