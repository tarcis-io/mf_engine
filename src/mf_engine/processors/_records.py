"""Record-level primitives shared by every processor.

A *record* is a single table row as a mapping of column name -> value; a table is
a ``list`` of them. These helpers operate on that boundary representation and carry
no processor-specific knowledge, so both processors import them from here rather
than from each other.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

Record = dict[str, Any]
Records = list[Record]


def _first_present(columns: Any, candidates: list[str]) -> str | None:
    """Return the first column name from ``candidates`` present in ``columns``."""
    cols = set(columns)
    for col in candidates:
        if col in cols:
            return col
    return None


def _isna_scalar(value: Any) -> bool:
    """True for ``None`` and any pandas NA *scalar* (``NaN``, ``pd.NA``, ``NaT``).

    ``value is None`` alone misses ``pd.NA`` — the blank that pandas' nullable
    dtypes (and the pandas>=3 default string dtype) yield for an empty cell, which
    an object column carries intact through ``to_dict("records")``. Routed through
    ``pd.isna`` so every blank form is treated consistently. An array-like makes
    ``pd.isna`` return an array whose truthiness raises; that is not a scalar
    missing value, so it is swallowed and reported ``False``.

    This is the single scalar-safe NA test used across the package: the id
    canonicaliser treats such a value as a missing id, and :func:`_to_text`
    renders it as the empty string.
    """
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _to_text(value: Any) -> str:
    """Render a text-column cell as a string: blank -> "".

    Real exports supply these columns as strings already. The one subtlety is a
    stray numeric: a bare ``str(1.0)`` would leak ``"1.0"``, so an integer-valued
    float is rendered without the trailing ``.0`` (``1.0`` -> ``"1"``), matching
    how the same value reads as a feature id. Non-finite floats (``inf`` / ``nan``)
    and scalar NA values (``None`` / ``pd.NA`` / ``NaT``) both render as "".
    """
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if _isna_scalar(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)
