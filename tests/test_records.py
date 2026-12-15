"""Tests for the shared record-level primitives in ``processors/_records.py``.

These helpers carry no processor-specific knowledge and are used by both
processors, so they are exercised here directly (``_to_text`` has historically been
covered from ``test_annotation.py``; the newer shared helpers are pinned here).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mf_engine.processors._records import (
    _check_records,
    _first_present,
    _ordered_columns,
    _to_finite_numeric,
    _to_text,
)

# ---------------------------------------------------------------------------
# _to_finite_numeric — the single coerce-and-mask-non-finite rule
# ---------------------------------------------------------------------------


def test_to_finite_numeric_coerces_and_masks_non_finite():
    # Numbers (and numbers written as strings) pass through; blanks, non-numeric
    # text, and ±inf all become NaN. A zero is kept — it is a real value, not a
    # blank. This is the behaviour both processors rely on, so pin it once here.
    s = pd.Series(
        [1.0, "2.5", 0.0, None, "junk", float("inf"), float("-inf")], dtype=object
    )
    out = list(_to_finite_numeric(s))
    assert out[0] == 1.0
    assert out[1] == 2.5
    assert out[2] == 0.0  # zero kept, not treated as missing
    assert pd.isna(out[3])  # blank -> NaN
    assert pd.isna(out[4])  # non-numeric -> NaN
    assert pd.isna(out[5])  # +inf -> NaN
    assert pd.isna(out[6])  # -inf -> NaN


def test_to_finite_numeric_masks_string_infinity_too():
    # "inf" / "Infinity" parse to infinity via to_numeric; they must be masked like
    # a float inf, not survive as a usable number.
    out = list(_to_finite_numeric(pd.Series(["inf", "-inf", "Infinity"], dtype=object)))
    assert all(pd.isna(v) for v in out)


def test_to_finite_numeric_returns_a_series():
    assert isinstance(_to_finite_numeric(pd.Series([1, 2, 3])), pd.Series)


# ---------------------------------------------------------------------------
# _ordered_columns — first-seen union of record keys
# ---------------------------------------------------------------------------


def test_ordered_columns_preserves_first_seen_order():
    # The column order a DataFrame would have, derived without building the frame.
    records = [{"row ID": 1, "a": 2, "b": 3}, {"row ID": 4, "a": 5, "b": 6}]
    assert _ordered_columns(records) == ["row ID", "a", "b"]


def test_ordered_columns_unions_ragged_records():
    # A column some rows omit is still discovered, appended in first-seen order, so
    # a ragged table never silently drops a column.
    records = [{"a": 1}, {"a": 2, "b": 3}, {"c": 4, "a": 5}]
    assert _ordered_columns(records) == ["a", "b", "c"]


def test_ordered_columns_empty_is_empty():
    assert _ordered_columns([]) == []


def test_ordered_columns_matches_dataframe_columns():
    # The whole point: same answer as DataFrame(records).columns, but without
    # materialising a (possibly very wide) frame.
    records = [{"row ID": 1, "x Peak area": 2.0, "junk": "z"}]
    assert _ordered_columns(records) == list(pd.DataFrame(records).columns)


# ---------------------------------------------------------------------------
# _check_records — the records-boundary input guard
# ---------------------------------------------------------------------------


def test_check_records_accepts_a_list_of_dicts():
    # The happy path: a list of record dicts (including an empty list) passes the
    # guard without raising (the guard returns None; not raising is the assertion).
    _check_records([], "x")
    _check_records([{"a": 1}, {"b": 2}], "x")


def test_check_records_accepts_any_mapping_rows():
    # Rows need only be mappings, not specifically dict — an OrderedDict row is fine.
    from collections import OrderedDict

    _check_records([OrderedDict(a=1)], "x")


def test_check_records_rejects_a_dataframe_with_a_helpful_message():
    # The classic slip: passing the DataFrame the records come from. The error names
    # the field and points at the fix rather than failing deep inside pandas.
    with pytest.raises(TypeError, match="must be a list of record dicts"):
        _check_records(pd.DataFrame([{"a": 1}]), "feature_table")


def test_check_records_rejects_a_non_list():
    with pytest.raises(TypeError, match="feature_table must be a list"):
        _check_records("not a list", "feature_table")


def test_check_records_rejects_a_list_of_non_mappings():
    # A list whose elements aren't mappings (here ints) names the offending index.
    with pytest.raises(TypeError, match=r"annotations\[1\] must be a record dict"):
        _check_records([{"a": 1}, 42, {"b": 3}], "annotations")


# ---------------------------------------------------------------------------
# _first_present (unchanged, but no standalone home until now)
# ---------------------------------------------------------------------------


def test_first_present_returns_first_candidate_in_columns():
    assert _first_present(["row ID", "id"], ["id", "row ID"]) == "id"
    assert _first_present(["row ID"], ["id", "row ID"]) == "row ID"
    assert _first_present(["x", "y"], ["id", "row ID"]) is None


def test_first_present_accepts_a_numpy_array_of_columns():
    # pandas hands back an Index / array of column labels; membership still works.
    assert _first_present(np.array(["row ID", "a"]), ["id", "row ID"]) == "row ID"


# ---------------------------------------------------------------------------
# _to_text — numpy scalars (the types pandas actually hands back)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.float64(1.0), "1"),      # np.float64 IS a float subclass: integer -> "1"
        (np.float64(1.5), "1.5"),
        (np.float64("inf"), ""),     # non-finite -> ""
        (np.float64("nan"), ""),
        (np.float32(1.0), "1"),      # np.float32 is NOT a float subclass: still "1"
        (np.float32(1.5), "1.5"),
        (np.float32("inf"), ""),     # the case the plain float check used to miss
        (np.float32("-inf"), ""),
        (np.int64(5), "5"),          # numpy int renders via str(), no ".0"
    ],
)
def test_to_text_handles_numpy_scalars(value, expected):
    # pandas yields numpy scalars (float64 / float32 / int64), not Python ints/floats.
    # np.float64 subclasses float so the plain isinstance(float) checks caught it, but
    # np.float32 does not — so an np.float32 integer value or infinity must still render
    # like its Python counterpart ("1" / ""), via the (float, np.floating) checks.
    assert _to_text(value) == expected


def test_to_text_does_not_widen_numpy_float32():
    # The rendering is str(value), not str(float(value)): widening np.float32(0.1) to a
    # Python float first would print "0.10000000149011612", whereas numpy's own str
    # gives the short "0.1". A non-integer np.float32 must keep the short form.
    assert _to_text(np.float32(0.1)) == "0.1"
