"""Feature-id canonicalisation shared by every processor.

The same feature can appear across tables with its id spelled differently — ``1``
(int), ``1.0`` (float from a CSV with blanks) and ``"1"`` (str from a plain CSV
reader) are one feature. :func:`_canonical_id` collapses those spellings onto a
single key so the tables merge, and so that two processors run over the same inputs
key their results identically (the one-to-one annotation↔abundance join relies on
this). Living in a neutral module keeps the processors decoupled: each depends on
this shared contract, not on the other's internals.

The *column* spellings a feature id hides behind — ``row ID`` / ``id`` / ``#Scan#``
and friends — are the same kind of cross-tool naming concern, so the per-table
candidate lists live here too. Both processors import them from this neutral module:
that is what guarantees they recognise the same id columns (and so key their results
identically) without either depending on the other.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pandas as pd

from mf_engine.processors._records import _isna_scalar

# Sentinel returned by :func:`_canonical_id` for a value that is not a usable
# feature id (a missing/blank id, i.e. ``None``, ``NaN`` or pandas ``NA``). Rows
# carrying it are dropped during indexing rather than merged together under a
# bogus shared key.
_MISSING_ID = object()

# Candidate names for the shared feature id in each input table, in preference
# order (first present wins). The spellings differ per list by design — each is the
# set of header variants that tool actually emits. (Both processors import these from
# here so they key features identically; see the module docstring for why.)
_ANNOTATION_ID_CANDIDATES = ["id", "row ID", "featureID", "#Scan#"]
_FEATURE_TABLE_ID_CANDIDATES = ["row ID", "id", "featureID"]
_LIBRARY_ID_CANDIDATES = ["#Scan#", "scan", "Scan", "feature_id"]


def _is_bool(value: Any) -> bool:
    # Match numpy bool too: it is not a Python ``bool`` but exposes ``__index__``,
    # so without this it would slip into the int path and collide with feature 0/1.
    return isinstance(value, (bool, np.bool_))


def _canonical_id(value: Any) -> Any:
    """Normalise a feature id so the same feature matches across tables.

    The rules:

    * An integer-valued id becomes ``int`` (full precision for large ids), a
      non-integer number becomes ``float``.
    * A **string** is parsed with ``int()`` then ``float()``, so it collapses onto
      whatever number those accept (zero-padded, signed, scientific, underscored,
      non-ASCII digits, bare leading/trailing dot). An unparseable string, and an
      ``"inf"`` / ``"-inf"`` / ``"Infinity"`` that parses to infinity, stay ``str``.
    * A **bool** (Python or numpy) becomes the text ``"True"`` / ``"False"``, not
      the ints ``1`` / ``0`` — so it can't collide with feature 0/1, though it then
      matches the literal string ``"True"`` / ``"False"``.
    * A missing id (``None`` / ``NaN`` / ``pd.NA`` / blank or ``"nan"`` string)
      returns :data:`_MISSING_ID` so the row is dropped rather than crashing.
    """
    if _isna_scalar(value):
        return _MISSING_ID
    if _is_bool(value):
        return str(value)
    # __index__ also catches numpy integer scalars; ints are never routed through
    # float, so ids beyond 2**53 keep full precision.
    if isinstance(value, int):
        return value
    if hasattr(value, "__index__"):
        return int(value)
    if isinstance(value, str):
        if not value.strip():
            return _MISSING_ID  # blank cell, not a usable id
        # Exact integer parse first (full precision), then float ("1.0"/"1e3");
        # the accepted surface is whatever int()/float() take (see this function's
        # docstring).
        try:
            return int(value)
        except ValueError:
            pass
        try:
            as_float = float(value)
        except ValueError:
            return value  # genuine text id, kept as-is
        # "nan" -> _MISSING_ID (dropped like a blank); "inf"/"-inf"/"Infinity" ->
        # kept as this text id. _from_float decides both via fallback=value.
        return _from_float(as_float, fallback=value)
    # Any other numeric-ish value (e.g. a numpy/pandas float).
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    return _from_float(as_float, fallback=str(value))


def _from_float(as_float: float, fallback: Any) -> Any:
    """Canonicalise a parsed float: int when integer-valued, else float.

    NaN -> missing sentinel; ±inf -> ``fallback`` kept as text (see
    :func:`_canonical_id` for why neither is a usable id).
    """
    if math.isnan(as_float):
        return _MISSING_ID
    if math.isinf(as_float):
        return str(fallback)
    as_int = int(as_float)
    return as_int if as_float == as_int else as_float


def _canonical_index(index: pd.Index) -> pd.Index:
    """Apply :func:`_canonical_id` to every label, as an object-dtype Index."""
    labels = [_canonical_id(v) for v in index]
    return cast(pd.Index, pd.Index(labels, name=index.name, dtype=object))


def _unique_by_canonical_id(indexed: pd.DataFrame) -> pd.DataFrame:
    """Canonicalise a just-set index, drop missing ids, keep the first per id.

    Shared by every indexing path so they stay consistent. Rows whose canonical
    id is :data:`_MISSING_ID` (a missing/blank id) are dropped. Collapsing
    cross-type duplicates (e.g. ``1`` and ``"1"``) keeps the first, which
    upstream has already ordered so the best-scoring row wins.
    """
    indexed = indexed.copy()
    indexed.index = _canonical_index(indexed.index)
    indexed = indexed[[label is not _MISSING_ID for label in indexed.index]]
    return indexed[~indexed.index.duplicated(keep="first")]


def _sort_key(value: Any) -> tuple[int, str, Any]:
    """Order ids so mixed/incomparable types never raise.

    Numbers sort (numerically) before non-numbers, each in natural order. The
    numeric value is kept as-is rather than cast to ``float``, so two integer ids
    that differ only beyond 2**53 still order correctly. The tuple shape is
    uniform across groups, but number-vs-string comparisons are gated by the
    first element, so ``int``/``float`` and ``str`` are never compared directly.
    """
    if _is_bool(value):  # bool is an int subclass; order as text
        return (1, str(value), None)
    if isinstance(value, (int, float)):
        return (0, "", value)
    return (1, str(value), None)
