"""Processors: the abstract :class:`Processor` base class and concrete ones.

Concrete processors (added over time) live in their own modules in this
subpackage and subclass :class:`Processor`.
"""

from __future__ import annotations

from mf_engine.processors.base import Processor
from mf_engine.processors.gnps import (
    ANNOTATION_COLUMNS,
    GNPSInput,
    GNPSProcessor,
    GNPSResult,
)

# ANNOTATION_COLUMNS is the public output schema — the ordered list of columns in
# every GNPSResult record — exposed so callers can build headers / validate.
__all__ = [
    "Processor",
    "GNPSProcessor",
    "GNPSInput",
    "GNPSResult",
    "ANNOTATION_COLUMNS",
]
