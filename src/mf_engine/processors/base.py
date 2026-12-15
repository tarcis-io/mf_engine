"""The abstract base class for all MassFlow processors.

A *processor* takes some input and produces some output. The base class fixes
only the minimal contract shared by every processor — an optional name and a
single abstract :meth:`process` method — leaving the concrete input/output
types to each subclass. See the README for a worked subclass example.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class Processor[TInput, TOutput](ABC):
    """Abstract base class for a processing unit.

    Generic (PEP 695) in its input and output types. Subclasses must implement
    :meth:`process`; they may bind the type parameters
    (``class Merge(Processor[AnnotationInput, AnnotationResult])``) for a precise,
    checkable signature, or leave them unbound (``class Foo(Processor)``, which
    resolves them to ``Any``) — so the simple ``def process(self, data): ...`` form
    in the README keeps working unchanged. The base class provides a shared
    initialiser that records an optional ``name`` (defaulting to the subclass name),
    handy for logging and identifying processors at run time.
    """

    def __init__(self, name: str | None = None) -> None:
        # A falsy name (``None`` or ``""``) falls back to the class name, so name
        # is always a non-empty label; a non-empty string, whitespace included, is
        # kept as given.
        self.name: str = name or type(self).__name__

    @abstractmethod
    def process(self, data: TInput) -> TOutput:
        """Run the processor's work on ``data`` and return its result.

        Concrete subclasses define the exact input and output types via the class's
        type parameters.
        """
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
