"""Tests for AbundanceProcessor — per-feature × per-sample-type abundances."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mf_engine import Processor
from mf_engine.processors import annotation as _annotation_module
from mf_engine.processors._ids import _FEATURE_TABLE_ID_CANDIDATES
from mf_engine.processors.abundance import (
    _FEATURE_ID_CANDIDATES,
    AbundanceInput,
    AbundanceProcessor,
    AbundanceResult,
    _as_label,
    _sample_of_column,
)
from mf_engine.processors.annotation import AnnotationInput, AnnotationProcessor


def _simple_input(statistic: str = "mean") -> AbundanceInput:
    # Two features; three samples in two groups (G: A,B ; H: C). Group G has a
    # replicate so the statistic is exercised; group H is a single sample.
    return AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 100.0, "B.mzXML Peak area": 300.0,
             "C.mzXML Peak area": 50.0},
            {"row ID": 2, "A.mzXML Peak area": 0.0, "B.mzXML Peak area": 0.0,
             "C.mzXML Peak area": 10.0},
        ],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "H"},
        ],
        statistic=statistic,
    )


def test_abundance_processor_is_a_processor():
    assert issubclass(AbundanceProcessor, Processor)


def test_abundance_processor_inherits_name_from_base():
    # No __init__, so it inherits the base Processor's optional name (defaulting to
    # the class name). Lock the public behavior in.
    assert AbundanceProcessor().name == "AbundanceProcessor"
    assert AbundanceProcessor(name="quant-step").name == "quant-step"


def test_process_returns_abundance_result():
    result = AbundanceProcessor().process(_simple_input())
    assert isinstance(result, AbundanceResult)
    assert isinstance(result.abundances, list)
    assert all(isinstance(r, dict) for r in result.abundances)
    assert result.sample_types == ["G", "H"]


def test_every_row_is_feature_id_plus_the_sample_types():
    # Each record is exactly {Feature ID, <each sample type>} — in sample_types order.
    result = AbundanceProcessor().process(_simple_input())
    for row in result.abundances:
        assert list(row.keys()) == ["Feature ID", "G", "H"]


def test_mean_is_the_default_statistic():
    # G = mean(100, 300) = 200; H = the single value 50.
    by_id = AbundanceProcessor().process(_simple_input()).by_id
    assert by_id[1]["G"] == pytest.approx(200.0)
    assert by_id[1]["H"] == pytest.approx(50.0)


def test_zero_is_a_real_value_in_the_statistic():
    # Feature 2's group G is [0.0, 0.0] -> mean 0.0 (zeros count, not dropped), and
    # group H is [10.0]. A zero is a measurement, not a blank.
    by_id = AbundanceProcessor().process(_simple_input()).by_id
    assert by_id[2]["G"] == pytest.approx(0.0)
    assert by_id[2]["H"] == pytest.approx(10.0)


@pytest.mark.parametrize(
    "statistic, expected_g",
    [
        ("mean", 200.0),
        ("sum", 400.0),
        ("max", 300.0),
        ("median", 200.0),
        ("count", 2.0),
    ],
)
def test_each_statistic(statistic, expected_g):
    # Group G of feature 1 is [100, 300]; check every supported reducer.
    by_id = AbundanceProcessor().process(_simple_input(statistic)).by_id
    assert by_id[1]["G"] == pytest.approx(expected_g)


def test_unknown_statistic_raises():
    with pytest.raises(ValueError, match="unknown statistic"):
        AbundanceProcessor().process(_simple_input(statistic="average"))


def test_unknown_sample_type_field_raises_listing_available_columns():
    # sample_type_field is matched exactly, so a typo (or a field this batch simply
    # doesn't carry) would otherwise map nothing and return a silently empty result,
    # indistinguishable from genuinely empty inputs. It must instead raise, naming the
    # bad field and listing the columns that ARE present so the caller can fix it.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G",
                   "ATTRIBUTE_Batch": "b1"}],
        sample_type_field="ATTRIBUTE_SampleTyp",  # typo
    )
    with pytest.raises(ValueError, match="sample_type_field 'ATTRIBUTE_SampleTyp'"):
        AbundanceProcessor().process(inp)
    # The message lists the available columns (so the fix is obvious from the error).
    with pytest.raises(ValueError, match="ATTRIBUTE_Sample_Type"):
        AbundanceProcessor().process(inp)


def test_sample_type_field_absent_from_a_ragged_metadata_still_raises():
    # The "present?" check unions keys across all metadata rows, so a field carried by
    # no row raises even when the rows are ragged (different columns each). Here no row
    # has the requested field, though between them they carry several others.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Group": "H"},
        ],
        sample_type_field="ATTRIBUTE_Genus",  # in neither row
    )
    with pytest.raises(ValueError, match="sample_type_field 'ATTRIBUTE_Genus'"):
        AbundanceProcessor().process(inp)


def test_empty_metadata_does_not_trigger_the_unknown_field_error():
    # The field check fires only when metadata HAS columns. Genuinely empty inputs
    # (no metadata rows, or only empty rows) are the legitimate empty-result case and
    # must stay a quiet empty result — not be turned into a spurious "field not found"
    # error just because the default field happens to be absent from zero columns.
    empty_cases: list[list[dict[str, Any]]] = [[], [{}]]
    for metadata in empty_cases:
        result = AbundanceProcessor().process(
            AbundanceInput(
                feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
                metadata=metadata,
            )
        )
        assert result.abundances == []
        assert result.sample_types == []


def test_sample_type_field_present_but_matching_nothing_is_not_an_error():
    # The error is specifically about the field being ABSENT. A field that is present
    # but whose values never line up with an intensity column (so no group forms) is a
    # legitimate empty result, not a misconfiguration — here the one sample type has no
    # matching "<sample> Peak area" column. This keeps the error narrow: it flags a
    # wrong field name, not an ordinary no-overlap outcome.
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
            metadata=[{"filename": "ORPHAN.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        )
    )
    assert result.abundances == []
    assert result.sample_types == []


def test_blank_cells_are_excluded_but_zero_is_not():
    # Within a group, a blank/non-numeric cell is "not measured" and excluded; a zero
    # is kept. Group G = [blank, 0.0, 600.0] -> mean over the measured [0, 600] = 300.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": None,
                        "B.mzXML Peak area": 0.0, "C.mzXML Peak area": 600.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(300.0)


def test_all_blank_group_is_none_but_count_is_zero():
    # A group in which every value for a feature is blank yields None for mean/sum/...
    # but 0.0 for count (zero things measured, not "a missing count").
    ft = [{"row ID": 1, "A.mzXML Peak area": None, "B.mzXML Peak area": None}]
    meta = [
        {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
    ]
    assert AbundanceProcessor().process(
        AbundanceInput(feature_table=ft, metadata=meta)
    ).by_id[1]["G"] is None
    assert AbundanceProcessor().process(
        AbundanceInput(feature_table=ft, metadata=meta, statistic="count")
    ).by_id[1]["G"] == pytest.approx(0.0)


def test_values_are_float_or_none():
    # Every non-id cell is a plain float or None — never a numpy scalar, int or NaN.
    row = AbundanceProcessor().process(_simple_input()).abundances[0]
    for key, value in row.items():
        if key == "Feature ID":
            continue
        assert value is None or isinstance(value, float)


def test_full_mzmine_export_column_format_is_recognised():
    # The full MZmine export names intensities "datafile:<sample>:area" instead of
    # "<sample> Peak area"; both must be recognised.
    inp = AbundanceInput(
        feature_table=[{"id": 5, "datafile:X.mzXML:area": 10.0,
                        "datafile:Y.mzXML:area": 30.0}],
        metadata=[
            {"filename": "X.mzXML", "ATTRIBUTE_Sample_Type": "Q"},
            {"filename": "Y.mzXML", "ATTRIBUTE_Sample_Type": "Q"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["Q"]
    assert result.by_id[5]["Q"] == pytest.approx(20.0)


def test_sample_of_column_recognises_both_formats_and_rejects_others():
    assert _sample_of_column("C1.mzXML Peak area") == "C1.mzXML"
    assert _sample_of_column("datafile:C1.mzXML:area") == "C1.mzXML"
    # Non-intensity columns return None and are ignored by the processor.
    assert _sample_of_column("row m/z") is None
    assert _sample_of_column("row ID") is None
    # Degenerate forms with an empty sample name are not intensity columns.
    assert _sample_of_column(" Peak area") is None
    assert _sample_of_column("datafile::area") is None


def test_non_intensity_columns_are_ignored():
    # m/z, RT, taxonomy etc. carry no sample and must never become a group, even if
    # a stray metadata row shares their text.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "row m/z": 300.0, "row retention time": 5.0,
                        "A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)


def test_sample_column_without_metadata_is_skipped():
    # A sample intensity column whose sample has no metadata row contributes to no
    # group (it is not an error, and it does not create a blank group).
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "ORPHAN.mzXML Peak area": 999.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)  # ORPHAN excluded


def test_metadata_row_without_a_column_simply_does_not_appear():
    # A metadata file that has no intensity column yields no group (nothing to
    # aggregate), without error.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "GHOST.mzXML", "ATTRIBUTE_Sample_Type": "Z"},  # no column
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]  # Z never appears
    assert "Z" not in result.by_id[1]


def test_metadata_is_deduplicated_first_row_wins():
    # Metadata carries occasional duplicate filenames; the first row's sample type
    # wins, matching how the sources are deduped elsewhere.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "FIRST"},
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "SECOND"},  # ignored
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["FIRST"]


def test_many_samples_map_to_one_sample_type():
    # Several files sharing a sample type are pooled into one group and aggregated
    # together (mean of all their per-sample values).
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 20.0, "C.mzXML Peak area": 60.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(30.0)


def test_blank_filename_or_sample_type_metadata_rows_are_dropped():
    # A metadata row with a blank/missing filename or blank sample type is not a
    # usable mapping and is skipped.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 20.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "", "ATTRIBUTE_Sample_Type": "X"},          # blank filename
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "   "},  # blank type
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]  # only A mapped


def test_sample_type_field_is_configurable():
    # Grouping can be driven by any ATTRIBUTE_* column, not just Sample_Type.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "sa",
             "ATTRIBUTE_Batch": "b1"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "sb",
             "ATTRIBUTE_Batch": "b1"},
        ],
        sample_type_field="ATTRIBUTE_Batch",
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["b1"]               # grouped by batch, not type
    assert result.by_id[1]["b1"] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("G", "G"),
        ("  G  ", "  G  "),   # non-blank text kept verbatim (incl. surrounding space)
        (1, "1"),             # int label -> its text form
        (1.0, "1"),           # integer-valued float drops the ".0"
        (1.5, "1.5"),         # non-integer float
        (np.int64(3), "3"),   # numpy scalar (what pandas hands back)
        ("", None),           # blank / whitespace / missing -> not a usable label
        ("   ", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_as_label_normalises_metadata_cells(value, expected):
    # _as_label renders any metadata cell as a non-blank text label (or None),
    # so a numeric group key / filename groups as text instead of being dropped.
    assert _as_label(value) == expected


def test_numeric_sample_type_is_grouped_not_dropped():
    # Regression: a grouping column whose cells are numbers (e.g. ATTRIBUTE_Batch
    # stored as ints, exactly what pd.read_csv(...).to_dict("records") yields) must
    # group as the text label "1" — NOT be silently dropped into an empty result.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Batch": 1},
            {"filename": "B.mzXML", "ATTRIBUTE_Batch": 1},
        ],
        sample_type_field="ATTRIBUTE_Batch",
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["1"]                     # numeric label -> "1"
    assert result.by_id[1]["1"] == pytest.approx(20.0)


def test_numeric_filename_is_matched_not_dropped():
    # Symmetric with the sample-type case: a numeric filename cell (and the matching
    # numeric sample name embedded in the intensity column) still maps its sample.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "100 Peak area": 10.0}],
        metadata=[{"filename": 100, "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(10.0)


@pytest.mark.parametrize("filename_key", ["filename", "Filename", "FileName"])
def test_filename_metadata_column_is_matched_case_insensitively(filename_key):
    # Real exports spell the filename column "filename" or "Filename"; the column is
    # matched ignoring case so a dataset using either (or "FileName") still maps its
    # samples. The sample_type_field is matched exactly, so it is unaffected.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {filename_key: "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {filename_key: "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]
    assert result.by_id[1]["G"] == pytest.approx(20.0)


def test_metadata_row_without_a_filename_column_is_dropped():
    # A metadata row that carries no filename column at all (any case) is not a
    # usable mapping and is skipped, not an error. The filename key is also found
    # when it is not the first column in the row.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "B.mzXML Peak area": 30.0}],
        metadata=[
            {"ATTRIBUTE_Sample_Type": "ORPHAN"},  # no filename column -> dropped
            {"ATTRIBUTE_Sample_Type": "G", "filename": "A.mzXML"},  # not first key
            {"ATTRIBUTE_Sample_Type": "G", "filename": "B.mzXML"},
        ],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G"]  # ORPHAN never appears
    assert result.by_id[1]["G"] == pytest.approx(20.0)  # filename found, not first


def test_sample_types_are_sorted():
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 1.0,
                        "B.mzXML Peak area": 1.0, "C.mzXML Peak area": 1.0}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "zeta"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "alpha"},
            {"filename": "C.mzXML", "ATTRIBUTE_Sample_Type": "mu"},
        ],
    )
    assert AbundanceProcessor().process(inp).sample_types == ["alpha", "mu", "zeta"]


def test_feature_ids_sorted_numerically_and_blank_ids_dropped():
    # Ids sort as numbers (not lexically), and a blank/missing id row is dropped.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 10, "A.mzXML Peak area": 1.0},
            {"row ID": 2, "A.mzXML Peak area": 1.0},
            {"row ID": None, "A.mzXML Peak area": 1.0},  # dropped
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    ids = [r["Feature ID"] for r in AbundanceProcessor().process(inp).abundances]
    assert ids == [2, 10]


def test_feature_id_canonicalisation_matches_annotation_side():
    # The whole point of sharing _canonical_id: the same feature supplied as str,
    # int and float collapses to ONE row with an int Feature ID, so abundances key
    # identically to an annotation table and join 1:1. First row per id wins.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": "1", "A.mzXML Peak area": 10.0},
            {"row ID": 1.0, "A.mzXML Peak area": 999.0},  # same feature, loses
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    rows = AbundanceProcessor().process(inp).abundances
    assert len(rows) == 1
    assert rows[0]["Feature ID"] == 1
    assert isinstance(rows[0]["Feature ID"], int)
    assert rows[0]["G"] == pytest.approx(10.0)  # first row kept


def test_non_integer_shared_id_joins_one_to_one_across_both_processors():
    # The fixtures only carry integer ids, so this is the one join scenario they
    # don't reach: a genuinely non-integer id (1.5). Run BOTH processors over the
    # same feature and assert the emitted Feature ID matches by value AND type
    # (float, not coerced to int or str), so an annotation↔abundance join needs no
    # coercion. Shared _canonical_id is what guarantees this.
    fid = 1.5
    ann = AnnotationProcessor().process(
        AnnotationInput(
            annotations=[{"id": fid, "compound_name": "half", "score": 0.5}],
            feature_table=[
                {"row ID": fid, "row m/z": 100.0, "row retention time": 2.0}
            ],
            library=[],
        )
    ).annotations
    abund = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=[{"row ID": fid, "A.mzXML Peak area": 10.0}],
            metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        )
    ).abundances
    assert len(ann) == 1
    assert len(abund) == 1
    ann_id = ann[0]["Feature ID"]
    abund_id = abund[0]["Feature ID"]
    assert ann_id == abund_id == pytest.approx(1.5)
    assert isinstance(ann_id, float)
    assert isinstance(abund_id, float)
    # A dict keyed by the annotation id finds the abundance row with no coercion.
    assert {ann_id: ann[0]}[abund_id] is ann[0]


def test_large_integer_feature_id_keeps_full_precision():
    big = 9007199254740993  # 2**53 + 1
    inp = AbundanceInput(
        feature_table=[{"row ID": big, "A.mzXML Peak area": 5.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).abundances[0]["Feature ID"] == big


def test_feature_id_candidates_match_the_annotation_feature_table():
    # The headline cross-processor contract (abundance and annotation results join
    # one-to-one on Feature ID) requires both to recognise the SAME id columns. Both
    # processors import the list from the neutral _ids.py rather than keeping their
    # own copy (and neither depends on the other), so they can't drift; pin that all
    # three references are literally the same list object. If this ever fails, the
    # two processors could key features differently and the join breaks.
    annotation_feat_ids = _annotation_module._FEATURE_TABLE_ID_CANDIDATES
    assert _FEATURE_ID_CANDIDATES is _FEATURE_TABLE_ID_CANDIDATES
    assert annotation_feat_ids is _FEATURE_TABLE_ID_CANDIDATES


def test_each_feature_id_candidate_column_is_recognised():
    # row ID / id / featureID are all accepted, matching the annotation feature
    # table. Iterate the actual constant (not a hand-copied tuple) so this tracks
    # the candidate list if it ever changes.
    for col in _FEATURE_ID_CANDIDATES:
        inp = AbundanceInput(
            feature_table=[{col: 5, "A.mzXML Peak area": 10.0}],
            metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        )
        rows = AbundanceProcessor().process(inp).abundances
        assert [r["Feature ID"] for r in rows] == [5], col


def test_duplicate_feature_id_keeps_first_row():
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 100.0},
            {"row ID": 1, "A.mzXML Peak area": 999.0},  # loses
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    result = AbundanceProcessor().process(inp)
    assert len(result.abundances) == 1
    assert result.by_id[1]["G"] == pytest.approx(100.0)


def test_numeric_string_intensities_coerce():
    # A plain csv.DictReader yields every cell as a string; intensities must still
    # aggregate as numbers.
    inp = AbundanceInput(
        feature_table=[{"row ID": "1", "A.mzXML Peak area": "100.0",
                        "B.mzXML Peak area": "300.0"}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(200.0)


def test_non_finite_intensity_becomes_none_not_inf():
    # An inf intensity is not a usable value: the group reduces to None, never inf.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": float("inf")}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] is None


@pytest.mark.parametrize("statistic", ["sum", "mean"])
def test_finite_inputs_overflowing_the_reduction_yield_none(statistic):
    # The inf tests above all feed inf as an *input*, which _aggregate masks before
    # the reducer runs. This is the other path: every input is finite, but the
    # reduction itself overflows float64 to +inf (sum — and mean, whose internal sum
    # overflows too). _aggregate's input mask can't catch that; only the scalar
    # np.isfinite guard in _build.value() does. The cell must be None, never inf —
    # so deleting that guard fails here (coverage wouldn't flag it otherwise, since
    # it is the short-circuited half of an `and`).
    big = 1e308  # two of these sum to 2e308 > float64 max -> inf
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": big,
                        "B.mzXML Peak area": big}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        statistic=statistic,
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] is None


@pytest.mark.parametrize("statistic", ["sum", "mean"])
def test_overflowing_reduction_does_not_emit_a_runtime_warning(statistic):
    # The overflow above is expected and handled (-> None), so it must not leak
    # numpy's "overflow encountered in reduce" RuntimeWarning to a caller — _aggregate
    # silences it with np.errstate. Promote warnings to errors to pin that the normal
    # contract (a clean, warning-free call) holds even on the overflow path.
    big = 1e308
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": big,
                        "B.mzXML Peak area": big}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        statistic=statistic,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = AbundanceProcessor().process(inp)
    assert result.by_id[1]["G"] is None


def _inf_mixed_input(statistic: str, inf_value: float = float("inf")) -> AbundanceInput:
    # One garbage inf alongside two real measurements [5, 10] in one group.
    return AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": inf_value,
                        "B.mzXML Peak area": 5.0, "C.mzXML Peak area": 10.0}],
        metadata=[{"filename": f"{c}.mzXML", "ATTRIBUTE_Sample_Type": "G"}
                  for c in "ABC"],
        statistic=statistic,
    )


@pytest.mark.parametrize(
    "statistic, expected",
    [
        ("mean", 7.5),     # mean of the two real values, inf excluded
        ("sum", 15.0),
        ("max", 10.0),
        ("median", 7.5),
        ("count", 2.0),    # two real values measured, the inf is not counted
    ],
)
def test_inf_mixed_with_real_values_is_excluded_like_a_blank(statistic, expected):
    # Regression for the bug where a single inf beside real measurements was handled
    # inconsistently per statistic: mean/sum/max collapsed to None (losing the real
    # values), median silently returned a wrong finite number, and count counted the
    # garbage. An inf must be excluded exactly like a blank/non-numeric cell —
    # masked before the reducer runs, not just on the final scalar — so every
    # statistic agrees and matches the documented "only a blank is 'not measured'"
    # contract. The sole-inf case (above) can't distinguish the two behaviours;
    # mixing inf with real data is what exposes it.
    by_id = AbundanceProcessor().process(_inf_mixed_input(statistic)).by_id
    assert by_id[1]["G"] == pytest.approx(expected)


@pytest.mark.parametrize("statistic", ["mean", "sum", "max", "median", "count"])
def test_negative_inf_mixed_with_real_values_is_also_excluded(statistic):
    # -inf is masked the same as +inf (both are non-finite), so the result is
    # identical to the +inf case for every statistic.
    pos = AbundanceProcessor().process(_inf_mixed_input(statistic)).by_id[1]["G"]
    neg = AbundanceProcessor().process(
        _inf_mixed_input(statistic, inf_value=float("-inf"))
    ).by_id[1]["G"]
    assert pos == pytest.approx(neg)


def test_same_sample_under_both_conventions_is_counted_once():
    # A feature table out of spec carries the SAME sample under both column
    # conventions ("A Peak area" and "datafile:A:area"). The sample must feed its
    # group once, not twice — otherwise one physical sample is averaged/counted
    # double. count == 1 (one sample), not 2.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "datafile:A.mzXML:area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
        statistic="count",
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(1.0)


def test_same_sample_both_conventions_first_column_in_table_order_wins():
    # When the duplicate columns disagree, the first in table order is the one kept
    # (consistent with how duplicate ids / metadata rows resolve elsewhere). Here the
    # reformatted column (10.0) precedes the full-export one (999.0), so the group is
    # just [10.0] — not [10, 999] averaged to 504.5, and not 999.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "datafile:A.mzXML:area": 999.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(10.0)


def test_distinct_samples_under_different_conventions_both_contribute():
    # The dedup is per *sample*, not per convention: two different samples, one under
    # each convention, both feed the group (mean of [10, 30] = 20). Guards that the
    # dedup doesn't over-collapse distinct samples that merely use different formats.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                        "datafile:B.mzXML:area": 30.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).by_id[1]["G"] == pytest.approx(20.0)


def test_wide_feature_table_is_projected_and_values_are_correct():
    # A wide export (one id + two intensity columns + many unmapped columns) must
    # produce exactly the same result as the narrow equivalent — the processor
    # projects to the columns it reads before aggregating, so the hundreds of
    # unmapped columns neither leak into the output nor change the numbers.
    wide_row: dict[str, Any] = {
        "row ID": 1, "A.mzXML Peak area": 10.0, "B.mzXML Peak area": 30.0
    }
    for i in range(300):
        wide_row[f"unmapped_{i}"] = "junk"
    meta = [{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"}]
    wide = AbundanceProcessor().process(
        AbundanceInput(feature_table=[wide_row], metadata=meta)
    )
    narrow = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0,
                            "B.mzXML Peak area": 30.0}],
            metadata=meta,
        )
    )
    assert wide.abundances == narrow.abundances
    assert wide.by_id[1]["G"] == pytest.approx(20.0)
    # The output row carries only Feature ID + sample types — no unmapped column.
    assert list(wide.abundances[0].keys()) == ["Feature ID", "G"]


def test_ragged_feature_table_still_finds_id_and_intensity_columns():
    # Column discovery unions keys across all records (not just the first), so a
    # table where the first row happens to omit a sample column still groups it.
    inp = AbundanceInput(
        feature_table=[
            {"row ID": 1, "A.mzXML Peak area": 10.0},
            {"row ID": 2, "A.mzXML Peak area": 20.0, "B.mzXML Peak area": 40.0},
        ],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
                  {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "H"}],
    )
    result = AbundanceProcessor().process(inp)
    assert result.sample_types == ["G", "H"]  # B discovered from the 2nd row
    assert result.by_id[1]["H"] is None        # feature 1 had no B value
    assert result.by_id[2]["H"] == pytest.approx(40.0)


@pytest.mark.parametrize(
    "bad, label",
    [
        (pd.DataFrame([{"row ID": 1}]), "a DataFrame"),
        ("not a list", "a string"),
        ([1, 2, 3], "a list of non-dicts"),
    ],
)
def test_process_rejects_non_records_feature_table(bad, label):
    # The records-in contract is guarded: passing a DataFrame (the thing records come
    # from) or any non-list-of-dicts raises a clear TypeError at the boundary, not an
    # opaque failure deep inside pandas.
    with pytest.raises(TypeError):
        AbundanceProcessor().process(AbundanceInput(feature_table=bad, metadata=[]))


def test_process_rejects_non_records_metadata():
    with pytest.raises(TypeError, match="metadata must be a list"):
        AbundanceProcessor().process(
            AbundanceInput(
                feature_table=[{"row ID": 1, "A.mzXML Peak area": 1.0}],
                metadata="nope",  # type: ignore[arg-type]
            )
        )


def test_empty_feature_table_yields_no_abundances():
    result = AbundanceProcessor().process(
        AbundanceInput(metadata=[{"filename": "A.mzXML",
                                  "ATTRIBUTE_Sample_Type": "G"}])
    )
    assert result.abundances == []
    assert result.sample_types == []


def test_empty_metadata_yields_no_abundances():
    # With no sample-type mapping there are no groups, so nothing to emit — even
    # though the feature table has intensity columns.
    result = AbundanceProcessor().process(
        AbundanceInput(feature_table=[{"row ID": 1, "A.mzXML Peak area": 10.0}])
    )
    assert result.abundances == []
    assert result.sample_types == []


def test_feature_table_without_id_column_yields_no_abundances():
    # No recognisable feature-id column -> nothing to key on -> empty (not a crash).
    inp = AbundanceInput(
        feature_table=[{"A.mzXML Peak area": 10.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).abundances == []


def test_feature_table_without_any_intensity_columns_yields_no_abundances():
    # A feature table with an id but no recognised intensity columns has no groups.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "row m/z": 300.0}],
        metadata=[{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}],
    )
    assert AbundanceProcessor().process(inp).abundances == []


def test_process_is_idempotent_and_does_not_mutate_input():
    original = {"row ID": 1, "A.mzXML Peak area": 10.0}
    meta = [{"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"}]
    inp = AbundanceInput(feature_table=[dict(original)], metadata=meta)
    proc = AbundanceProcessor()
    first = proc.process(inp).abundances
    second = proc.process(inp).abundances
    assert first == second
    assert inp.feature_table == [original]  # input untouched


def test_io_container_defaults_are_empty_and_independent():
    a, b = AbundanceInput(), AbundanceInput()
    assert a.feature_table == a.metadata == []
    assert a.feature_table is not b.feature_table
    assert a.sample_type_field == "ATTRIBUTE_Sample_Type"
    assert a.statistic == "mean"
    assert AbundanceResult().abundances == []
    assert AbundanceResult().sample_types == []


def test_by_id_keys_records_by_feature_id():
    result = AbundanceProcessor().process(_simple_input())
    by_id = result.by_id
    assert set(by_id) == {1, 2}
    assert by_id[1] is result.abundances[0]  # same objects, not copies


def test_by_id_is_empty_for_empty_result():
    assert AbundanceResult().by_id == {}


def test_by_id_collapses_duplicate_feature_ids_keeping_last():
    # process() never emits duplicate ids, but a caller can edit `abundances` into a
    # list that does. As documented, by_id then keeps the last record for an id, one
    # entry per distinct id — not a crash.
    result = AbundanceResult(
        abundances=[
            {"Feature ID": 1, "G": 1.0},
            {"Feature ID": 1, "G": 2.0},
        ],
        sample_types=["G"],
    )
    assert set(result.by_id) == {1}
    assert result.by_id[1]["G"] == pytest.approx(2.0)


def test_abundance_result_equality_is_by_fields():
    # Dataclass value-equality over both fields.
    a = AbundanceResult(abundances=[{"Feature ID": 1, "G": 1.0}], sample_types=["G"])
    b = AbundanceResult(abundances=[{"Feature ID": 1, "G": 1.0}], sample_types=["G"])
    assert a == b
    assert a != AbundanceResult(
        abundances=[{"Feature ID": 2, "G": 1.0}], sample_types=["G"]
    )


def test_numpy_scalar_intensities_aggregate():
    # pandas hands back numpy scalars; they must aggregate to plain Python floats.
    inp = AbundanceInput(
        feature_table=[{"row ID": 1, "A.mzXML Peak area": np.float64(100.0),
                        "B.mzXML Peak area": np.int64(300)}],
        metadata=[
            {"filename": "A.mzXML", "ATTRIBUTE_Sample_Type": "G"},
            {"filename": "B.mzXML", "ATTRIBUTE_Sample_Type": "G"},
        ],
    )
    value = AbundanceProcessor().process(inp).by_id[1]["G"]
    assert value == pytest.approx(200.0)
    assert isinstance(value, float)
