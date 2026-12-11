"""Processors: the abstract :class:`Processor` base class and concrete ones.

Concrete processors (added over time) live in their own modules in this
subpackage and subclass :class:`Processor`.
"""

from __future__ import annotations

from mf_engine.processors.abundance import (
    AbundanceInput,
    AbundanceProcessor,
    AbundanceResult,
)
from mf_engine.processors.annotation import (
    ANNOTATION_COLUMNS,
    AnnotationInput,
    AnnotationProcessor,
    AnnotationResult,
)
from mf_engine.processors.base import Processor

# ANNOTATION_COLUMNS is the public output schema — the ordered list of columns in
# every AnnotationResult record — exposed so callers can build headers / validate.
__all__ = [
    "Processor",
    "AnnotationProcessor",
    "AnnotationInput",
    "AnnotationResult",
    "ANNOTATION_COLUMNS",
    "AbundanceProcessor",
    "AbundanceInput",
    "AbundanceResult",
]
