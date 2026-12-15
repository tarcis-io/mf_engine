"""Shared test support for the fixture-backed integration tests.

The two integration suites (``test_annotation_fixtures.py`` and
``test_abundance_fixtures.py``) run every check against the same committed export
sets under ``tests/fixtures/batch_N/``. They each used to carry their own copy of
the ``TESTS_DIR`` constant, the batch-id list, and the CSV/TSV loader; those are
collected here so there is one definition.

pytest makes ``conftest.py`` importable from any test module in this directory
(the default ``prepend`` import mode puts ``tests/`` on ``sys.path``), so each
suite does ``from conftest import TESTS_DIR, BATCH_IDS, load_records``.

What is *not* shared lives in each suite: the ``Dataset`` dataclass (the two
suites need different per-dataset fields) and the per-suite input/output cache
(the cached objects differ by processor).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd

# Directory holding the tests and the ``fixtures/`` tree.
TESTS_DIR = Path(__file__).parent

# The committed export sets. Adding a batch directory plus the matching registry
# entry in a suite is all it takes to run the whole suite against it.
BATCH_IDS = [f"batch_{i}" for i in range(3)]


def load_records(path: Path, *, sep: str = ",") -> list[dict[str, Any]]:
    """Load a committed fixture as records; a missing one is a broken checkout.

    ``low_memory=False`` suppresses pandas' mixed-dtype chunking warning on very
    wide files and has no effect on the records handed to the processor. The return
    is narrowed to ``list[dict[str, Any]]`` (the processors' records boundary):
    ``to_dict("records")`` is typed ``list[dict[Hashable, Any]]``, but fixture CSV
    headers are always ``str``, so callers get the boundary type without each adding
    its own cast.
    """
    assert path.exists(), f"committed fixture missing: {path}"
    frame = pd.read_csv(path, sep=sep, low_memory=False)
    return cast("list[dict[str, Any]]", frame.to_dict("records"))
