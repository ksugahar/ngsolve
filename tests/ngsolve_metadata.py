"""Provide dynamic dependencies for the fork wheel."""

from __future__ import annotations

from importlib.metadata import version
from os import environ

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

    if field == "dependencies":
        return [
            _netgen_requirement(),
            "numpy",
            environ.get("NGSOLVE_BLAS_REQUIREMENT", _OPENBLAS_REQUIREMENT),
            *filter(None, environ.get("NGSOLVE_EXTRA_REQUIREMENTS", "").split(";;")),
        ]

    msg = f"Unsupported field: {field}"
    raise ValueError(msg)


def get_requires_for_dynamic_metadata(_settings: dict | None = None) -> list[str]:
    # The matching Netgen wheel is
    # provided by the non-isolated build environment.
    return []
