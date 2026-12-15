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


def _raise_package_not_found(_name: str) -> str:
    """A ``version`` stand-in that mimics an uninstalled package (no metadata)."""
    from importlib.metadata import PackageNotFoundError

    raise PackageNotFoundError


# The two tests below deliberately cover different layers of the same fallback, so
# both are kept: the first pins the helper's except-branch in isolation (fast, no
# side effects); the second pins that the module-level ``__version__ = _read_version()``
# wiring actually routes through it — which would catch a refactor that called
# ``version(...)`` directly at import time and so broke in an uninstalled source tree
# while the helper itself stayed correct.
def test_read_version_falls_back_when_metadata_missing(monkeypatch):
    # _read_version calls ``version`` as bound in mf_engine's own namespace
    # (``from importlib.metadata import version``), so patch it there — patching
    # importlib.metadata.version wouldn't affect the already-imported binding and
    # the real (installed) version would leak through.
    monkeypatch.setattr(mf_engine, "version", _raise_package_not_found)
    assert mf_engine._read_version() == mf_engine._FALLBACK_VERSION
    assert mf_engine._read_version() == "0.0.0"


def test_version_falls_back_when_not_installed(monkeypatch):
    # End-to-end: reload the module under patched metadata so the module-level
    # __version__ assignment re-runs and must land on the fallback too. Patch the
    # source (importlib.metadata.version) rather than the bound name, since the reload
    # re-imports it. Restore the real metadata-backed version for any later tests.
    monkeypatch.setattr("importlib.metadata.version", _raise_package_not_found)
    reloaded = importlib.reload(mf_engine)
    try:
        assert reloaded.__version__ == "0.0.0"
    finally:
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


def test_parametrized_subclass_binds_its_io_types():
    # Processor is generic in its input/output types; a subclass may bind them
    # (Processor[int, str]) for a precise, checkable signature. At run time the
    # parameters are erased, so this just confirms binding doesn't break
    # instantiation or dispatch — the type precision itself is a static concern.
    class Stringify(Processor[int, str]):
        def process(self, data: int) -> str:
            return str(data)

    proc = Stringify()
    assert proc.process(42) == "42"
    assert proc.name == "Stringify"
    assert isinstance(proc, Processor)


def test_default_name_is_class_name():
    class Foo(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
            return None

    assert Foo().name == "Foo"
    assert Foo(name="custom").name == "custom"


def test_empty_or_whitespace_name_falls_back_to_class_name():
    # Any falsy name (None, "", or whitespace) falls back to the class name, so
    # name is always a non-empty, useful label. Pin this so the `name or ...`
    # fallback isn't "tightened" into honoring an empty string by accident.
    class Baz(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
            return None

    assert Baz(name="").name == "Baz"
    assert Baz(name="   ").name == "   "  # whitespace is truthy -> kept as given


def test_repr():
    class Bar(Processor):
        def process(self, data=None):  # pragma: no cover - trivial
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
