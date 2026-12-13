from typing import TYPE_CHECKING

from datachain.lazy import lazy_exports

if TYPE_CHECKING:
    from datachain.checks.security import canary, secrets  # noqa: F401
    from datachain.checks.types import Check  # noqa: F401

_LAZY = {
    "Check": "datachain.checks.types:Check",
    "canary": "datachain.checks.security:canary",
    "secrets": "datachain.checks.security:secrets",
}

__all__ = list(_LAZY)

lazy_exports(globals(), _LAZY)
