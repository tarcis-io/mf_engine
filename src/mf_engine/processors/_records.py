"""Record-level primitives shared by every processor.

A *record* is a single table row as a mapping of column name -> value; a table is
a ``list`` of them. These helpers operate on that boundary representation and carry
no processor-specific knowledge, so both processors import them from here rather
than from each other.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd

Record = dict[str, Any]
Records = list[Record]


def _check_records(records: Any, name: str) -> None:
    """Raise a clear ``TypeError`` unless ``records`` is a list of mappings.

    The processors accept plain records (``list[dict]``) at their boundary. A
    common slip is to hand a processor a ``DataFrame`` directly (the very thing the
    records come *from*), or a list of something other than dicts; left unchecked
    that fails deep inside pandas with a message that doesn't point back at the
    caller's mistake. This guard turns it into one that names the offending field.

    A plain ``list`` of mappings is required — not merely any iterable — so a
    ``DataFrame`` (iterable of column names) or a generator is rejected rather than
    silently half-consumed. ``Mapping`` (not ``dict``) is accepted so callers may
    pass ``OrderedDict`` / other mapping rows; the elements are not otherwise
    inspected, as an empty list is valid.
    """
    if not isinstance(records, list):
        raise TypeError(
            f"{name} must be a list of record dicts, got {type(records).__name__}; "
            f"if you have a DataFrame, pass df.to_dict('records')"
        )
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise TypeError(
                f"{name}[{i}] must be a record dict (mapping of column -> value), "
                f"got {type(row).__name__}"
            )


def _to_finite_numeric(values: Any) -> pd.Series:
    """Coerce a column of cells to numeric, with non-finite values masked to NaN.

    The single numeric-coercion rule for the whole package, so the two processors
    treat messy cells identically and can't drift apart. Two steps:

    * ``pd.to_numeric(errors="coerce")`` — blanks, ``None``, and non-numeric text
      (and numbers written as strings, which *do* parse) become NaN / their number;
    * ``.where(np.isfinite(...))`` — ``±inf`` (whether it arrived as a float or
      parsed from ``"inf"``) is then masked to NaN as well.

    So a zero stays a real measurement while every "not a usable number" form —
    blank, junk, or infinite — collapses to a single NaN the callers drop or render
    as ``None``. Callers that build a plain-``float`` output still guard the reduced
    *scalar* with ``np.isfinite`` too, because a finite-input reduction (e.g. a
    ``sum`` that overflows) can itself produce ``inf``.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    return cast(pd.Series, numeric.where(np.isfinite(numeric)))


def _first_present(columns: Any, candidates: list[str]) -> str | None:
    """Return the first column name from ``candidates`` present in ``columns``."""
    cols = set(columns)
    for col in candidates:
        if col in cols:
            return col
    return None


def _ordered_columns(records: Records) -> list[str]:
    """The union of the records' keys, in first-seen order.

    Real tables are rectangular, so this is usually just the first record's keys;
    the full scan tolerates ragged records (a column some rows omit) without
    dropping it. First-seen order is preserved so callers that care about column
    order — id-candidate precedence (:func:`_first_present`), within-group order —
    behave exactly as if they had read ``DataFrame(records).columns``, but without
    building the (possibly very wide) frame first. A ``dict`` is used as an
    ordered set.
    """
    seen: dict[str, None] = {}
    for record in records:
        for key in record:
            if key not in seen:
                seen[key] = None
    return list(seen)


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

    The ``float`` checks also cover ``numpy`` floats (``np.floating``) — ``np.float64``
    happens to subclass ``float`` but ``np.float32`` does not, and pandas hands back
    either — so an ``np.float32`` integer value / infinity is treated the same as its
    Python counterpart. The final rendering is ``str(value)``, not
    ``str(float(value))``: widening a ``np.float32`` to ``float`` first would expand
    ``0.1`` to ``"0.10000000149011612"``, whereas numpy's own ``str`` prints ``"0.1"``.
    """
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return ""
    if _isna_scalar(value):
        return ""
    if isinstance(value, (float, np.floating)) and value.is_integer():
        return str(int(value))
    return str(value)
