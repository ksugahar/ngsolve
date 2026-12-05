"""scikit-build-core dynamic-metadata provider for the ngsolve wheel.

Computes the PEP 440 package version from the git history, reusing the logic in
``tests/utils.py`` (the single source of truth, also used by the CI ``--check-pip``
and ``--wait-pip`` helpers).

Referenced from ``pyproject.toml``::

    [tool.scikit-build.metadata.version]
    provider = "ngsolve_metadata"
    provider-path = "tests"

scikit-build-core inserts ``provider-path`` (``tests``) onto ``sys.path`` and
imports this module, so ``import utils`` resolves to ``tests/utils.py``.
"""

from __future__ import annotations

import os
import sys
from importlib.metadata import version

# scikit-build-core only keeps provider-path on sys.path while importing this
# module, so resolve and import ``utils`` (tests/utils.py) now, at import time.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils  # noqa: E402

__all__ = ["dynamic_metadata", "get_requires_for_dynamic_metadata"]


def __dir__() -> list[str]:
    return __all__


# BLAS/LAPACK is shipped as a separate wheel on Linux/Windows; macOS uses the
# system Accelerate framework.
_OPENBLAS_REQUIREMENT = "ngsolve-openblas==0.3.33; platform_system != 'Darwin'"


def _netgen_requirement() -> str:
    """Pin the wheel to the matching fork distribution used at build time."""
    from netgen.config import NETGEN_VERSION_PYTHON

    distribution = "netgen-mesher-radia"
    installed = version(distribution)
    if installed != NETGEN_VERSION_PYTHON:
        raise RuntimeError(
            f"Netgen build version {NETGEN_VERSION_PYTHON} differs from "
            f"{distribution} version {installed}"
        )
    return f"{distribution}=={installed}"


def dynamic_metadata(field: str, settings: dict | None = None):
    if settings:
        msg = "No inline configuration is supported"
        raise ValueError(msg)

    if field == "version":
        return utils.get_version(os.getcwd())
    if field == "dependencies":
        return [
            _netgen_requirement(),
            "numpy",
            _OPENBLAS_REQUIREMENT,
        ]

    msg = f"Unsupported field: {field}"
    raise ValueError(msg)


def get_requires_for_dynamic_metadata(_settings: dict | None = None) -> list[str]:
    # get_version() only needs git and the standard library; netgen-mesher is
    # provided by the (non-isolated) build environment, not declared here.
    return []
