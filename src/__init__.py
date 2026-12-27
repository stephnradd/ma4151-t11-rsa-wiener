"""Paket modul inti proyek MA4151 Kriptografi - Topik 11."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "utils",
    "reduction_d",
    "reduction_phi",
    "rabin_oracle",
    "wiener_attack",
    "exp_wiener",
    "crt_small_d",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))