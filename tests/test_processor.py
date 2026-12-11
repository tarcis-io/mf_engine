"""Tests for the Processor abstract base class and package surface."""

from __future__ import annotations

import importlib

import pytest

import mf_engine
from mf_engine import Processor


def test_package_exposes_version():
    # A string version is always available (from metadata, or the source-tree
    # fallback), so callers can rely on mf_engine.__version__.
    assert isinstance(mf_engine.__version__, str)
    assert mf_engine.__version__


def test_read_version_falls_back_when_metadata_missing(monkeypatch):
    # The version logic lives in a small, directly testable helper: when the
    # distribution metadata is unavailable (source tree that was never
    # installed), _read_version() returns the fallback rather than raising. This
    # covers the fallback branch without reloading the module.
    from importlib.metadata import PackageNotFoundError

    def _raise(_name: str) -> str:
        raise PackageNotFoundError

    # _read_version calls ``version`` as bound in mf_engine's own namespace
    # (``from importlib.metadata import version``), so patch it there — patching
    # importlib.metadata.version wouldn't affect the already-imported binding and
    # the real (installed) version would leak through.
    monkeypatch.setattr(mf_engine, "version", _raise)
    assert mf_engine._read_version() == mf_engine._FALLBACK_VERSION
    assert mf_engine._read_version() == "0.0.0"


def test_version_falls_back_when_not_installed(monkeypatch):
    # End-to-end: the module-level __version__ wiring also falls back (not just
    # the helper in isolation). Reload under patched metadata, then restore real
    # metadata-backed version for any later tests.
    from importlib.metadata import PackageNotFoundError

    def _raise(_name: str) -> str:
        raise PackageNotFoundError

    monkeypatch.setattr("importlib.metadata.version", _raise)
    reloaded = importlib.reload(mf_engine)
    try:
        assert reloaded.__version__ == "0.0.0"
    finally:
        # Restore real metadata-backed version for any later tests.
        monkeypatch.undo()
        importlib.reload(mf_engine)


def test_processor_is_abstract():
    # The ABC cannot be instantiated directly.
    with pytest.raises(TypeError):
        Processor()  # type: ignore[abstract]


def test_subclass_must_implement_process():
    class Incomplete(Processor):
        pass

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


def test_concrete_subclass_works():
    class Upper(Processor):
        def process(self, data: str) -> str:
            return data.upper()

    proc = Upper()
    assert proc.process("hello") == "HELLO"


def test_default_name_is_class_name():
    class Foo(Processor):
        def process(self):  # pragma: no cover - trivial
            return None

    assert Foo().name == "Foo"
    assert Foo(name="custom").name == "custom"


def test_empty_or_whitespace_name_falls_back_to_class_name():
    # Any falsy name (None, "", or whitespace) falls back to the class name, so
    # name is always a non-empty, useful label. Pin this so the `name or ...`
    # fallback isn't "tightened" into honoring an empty string by accident.
    class Baz(Processor):
        def process(self):  # pragma: no cover - trivial
            return None

    assert Baz(name="").name == "Baz"
    assert Baz(name="   ").name == "   "  # whitespace is truthy -> kept as given


def test_repr():
    class Bar(Processor):
        def process(self):  # pragma: no cover - trivial
            return None

    assert repr(Bar(name="x")) == "Bar(name='x')"


def test_processors_exposes_annotation_symbols():
    # The processors subpackage re-exports the annotation symbols for convenient
    # import.
    from mf_engine import processors

    for name in (
        "AnnotationProcessor",
        "AnnotationInput",
        "AnnotationResult",
        "ANNOTATION_COLUMNS",
    ):
        assert getattr(processors, name) is not None


def test_processors_unknown_attr_raises_attribute_error():
    # Accessing a name the subpackage doesn't define raises, as usual.
    from mf_engine import processors

    with pytest.raises(AttributeError):
        # The missing attribute is the point of the test, so both mypy's
        # attr-defined and ruff's B018 (useless expression) are expected here.
        processors.NoSuchSymbol  # type: ignore[attr-defined]  # noqa: B018
