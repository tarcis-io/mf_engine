"""Integration tests for AnnotationProcessor against real MZmine + GNPS exports.

These run the processor end-to-end over actual data files, complementing the
hand-built cases in ``test_annotation.py``.

The tests are **dataset-generic**: every test is parametrized over the
``DATASETS`` registry below, and every expectation is *derived from each
dataset's own inputs* rather than hard-coded. This matters because real exports
differ wildly in which optional columns they carry — e.g. one GNPS TSV ships the
ClassyFire taxonomy and adduct, another ships the ion-identity-network block
instead — so a test that pins "column X is populated" for one export is simply
wrong for another. Deriving the expectation from the input keeps a single test
body honest across every dataset.

Adding a new dataset is just a new ``Dataset`` entry; the whole suite then runs
against it. Fixtures are committed to the repo, so a missing file is a broken
checkout and fails (rather than skips).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from conftest import BATCH_IDS, TESTS_DIR
from conftest import load_records as _records
from mf_engine.processors._records import _to_text
from mf_engine.processors.annotation import (
    _ANNOTATION_FIELDS,
    _FEATURE_TABLE_FIELDS,
    _LIBRARY_FIELDS,
    _NUMERIC_COLUMNS,
    ANNOTATION_COLUMNS,
    AnnotationInput,
    AnnotationProcessor,
)


@dataclass(frozen=True)
class Dataset:
    """One committed set of real exports, with per-file load parameters.

    ``annotations`` / ``feature_table`` / ``library`` name the three input files
    (relative to ``tests/``); ``library_sep`` is the library file's delimiter.
    ``full_feature_table`` is the optional raw, full-width MZmine export used by
    the schema-containment test. Everything else about a dataset — row counts,
    which columns are populated — is discovered at runtime, never declared here.
    """

    id: str
    annotations: str
    feature_table: str
    library: str
    library_sep: str = "\t"
    full_feature_table: str | None = None


DATASETS = [
    Dataset(
        id=batch_id,
        annotations=f"fixtures/{batch_id}/mzmine_annotations.csv",
        feature_table=f"fixtures/{batch_id}/gnps_feature_table_reformated.csv",
        library=f"fixtures/{batch_id}/gnps_merged_results.tsv",
        full_feature_table=f"fixtures/{batch_id}/mzmine_full_feature_table.csv",
    )
    for batch_id in BATCH_IDS
]

# Source id columns, per table, matching the processor's own candidate lists.
# Used only to *derive expectations* from the raw inputs (not to drive the
# processor). These are the spellings the committed fixtures actually use.
_ANN_ID = "id"
_FEAT_ID = "row ID"
_LIB_ID = "#Scan#"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
# The CSV/TSV loader (``_records``), ``TESTS_DIR`` and ``BATCH_IDS`` are shared
# across the fixture suites and imported from ``conftest`` at the top of the file.


def _int_ids(records: list[dict], key: str) -> set[int]:
    """Feature ids in ``records[key]`` coerced to int the way the processor does."""
    col = pd.to_numeric(pd.Series([r.get(key) for r in records]), errors="coerce")
    return {int(v) for v in col.dropna()}


def _num(value: Any) -> float:
    """Coerce one scalar cell to float, non-numeric/blank -> NaN.

    ``Any`` sidesteps a stub gap: raw ``dict.get`` values are ``Any | None``,
    which to_numeric's stubs reject as a scalar though it coerces them fine.
    """
    return cast(float, pd.to_numeric(value, errors="coerce"))


# ---------------------------------------------------------------------------
# Per-dataset cached inputs/outputs
#
# Build each dataset's records + processor output once and memoize, so the many
# parametrized tests don't re-read multi-MB files for every assertion.
# ---------------------------------------------------------------------------

_CACHE: dict[str, tuple[AnnotationInput, list[dict]]] = {}


def _load(ds: Dataset) -> tuple[AnnotationInput, list[dict]]:
    if ds.id not in _CACHE:
        inp = AnnotationInput(
            annotations=_records(TESTS_DIR / ds.annotations),
            feature_table=_records(TESTS_DIR / ds.feature_table),
            library=_records(TESTS_DIR / ds.library, sep=ds.library_sep),
        )
        rows = AnnotationProcessor().process(inp).annotations
        _CACHE[ds.id] = (inp, rows)
    return _CACHE[ds.id]


# Parametrize every test over the registry, labelled by dataset id.
pytestmark = pytest.mark.parametrize("ds", DATASETS, ids=[d.id for d in DATASETS])


# ---------------------------------------------------------------------------
# Tests — each derives its expectation from the dataset's own inputs
# ---------------------------------------------------------------------------


def test_fixtures_are_consumable_and_nonempty(ds: Dataset) -> None:
    # Smoke test: the real exports round-trip through the records boundary and
    # produce a non-empty annotation table of dicts.
    _inp, rows = _load(ds)
    assert rows
    assert all(isinstance(r, dict) for r in rows)


def test_every_row_has_exactly_the_schema_columns(ds: Dataset) -> None:
    # No matter which optional columns a given export carries, every output row
    # has exactly ANNOTATION_COLUMNS in order — absent inputs become blanks, they
    # never add or drop a key.
    _inp, rows = _load(ds)
    for row in rows:
        assert list(row.keys()) == ANNOTATION_COLUMNS


def test_row_count_is_the_union_of_annotated_features(ds: Dataset) -> None:
    # The output is the union of features annotated by MZmine OR GNPS. Derive the
    # expected id set straight from the inputs and compare — no hard-coded count.
    inp, rows = _load(ds)
    expected = _int_ids(inp.annotations, _ANN_ID) | _int_ids(inp.library, _LIB_ID)
    got = {r["Feature ID"] for r in rows}
    assert got == expected


def test_feature_ids_are_ints_sorted_ascending(ds: Dataset) -> None:
    _inp, rows = _load(ds)
    ids = [r["Feature ID"] for r in rows]
    assert all(isinstance(i, int) for i in ids)
    assert ids == sorted(ids)


def test_feature_table_only_features_are_excluded(ds: Dataset) -> None:
    # Features present only in the feature table (annotated by neither source)
    # must not appear. Assert the exclusion only if the dataset has such features.
    inp, rows = _load(ds)
    annotated = _int_ids(inp.annotations, _ANN_ID) | _int_ids(inp.library, _LIB_ID)
    feature_only = _int_ids(inp.feature_table, _FEAT_ID) - annotated
    got = {r["Feature ID"] for r in rows}
    if feature_only:
        assert not (feature_only & got)


def test_mz_and_rt_populated_for_features_in_the_feature_table(ds: Dataset) -> None:
    # Any annotated feature that also appears in the feature table (with the
    # mapped 'row m/z' / 'row retention time' columns) must have numeric m/z & RT.
    inp, rows = _load(ds)
    ft_cols: set[str] = set()
    for rec in inp.feature_table:
        ft_cols |= rec.keys()
    if "row m/z" not in ft_cols or "row retention time" not in ft_cols:
        pytest.skip("this feature table does not carry the mapped m/z / RT columns")
    ft_ids = _int_ids(inp.feature_table, _FEAT_ID)
    checked = 0
    for row in rows:
        if row["Feature ID"] in ft_ids:
            assert isinstance(row["m/z"], float)
            assert isinstance(row["RT (min)"], float)
            checked += 1
    assert checked  # the datasets do share features with the feature table


def test_best_scoring_row_kept_per_feature(ds: Dataset) -> None:
    # The processor keeps the highest-scoring row per feature, per source. Check
    # both the MZmine ('score') and GNPS ('MQScore') outputs against the raw
    # maxima recomputed here independently.
    inp, rows = _load(ds)

    def raw_max(records: list[dict], id_key: str, score_key: str) -> dict[int, float]:
        best: dict[int, float] = {}
        for rec in records:
            score = _num(rec.get(score_key))
            fid = _num(rec.get(id_key))
            if pd.isna(score) or pd.isna(fid):
                continue
            fid_i = int(fid)
            best[fid_i] = max(best.get(fid_i, float("-inf")), float(score))
        return best

    best_mz = raw_max(inp.annotations, _ANN_ID, "score")
    best_gn = raw_max(inp.library, _LIB_ID, "MQScore")
    for row in rows:
        if row["Score MZmine"] is not None:
            assert row["Score MZmine"] == pytest.approx(best_mz[row["Feature ID"]])
        if row["Score GNPS"] is not None:
            assert row["Score GNPS"] == pytest.approx(best_gn[row["Feature ID"]])


def test_both_source_populations_are_present(ds: Dataset) -> None:
    # A real merged dataset should contain features annotated by MZmine only, by
    # GNPS only, and by both — otherwise the union/merge isn't being exercised.
    _inp, rows = _load(ds)
    only_mz = sum(1 for r in rows if r["Compound MZmine"] and not r["Compound GNPS"])
    only_gn = sum(1 for r in rows if r["Compound GNPS"] and not r["Compound MZmine"])
    both = sum(1 for r in rows if r["Compound MZmine"] and r["Compound GNPS"])
    assert only_mz > 0
    assert only_gn > 0
    assert both > 0


def test_numeric_columns_are_float_or_none(ds: Dataset) -> None:
    # Every numeric output column must be float (or None where the source cell was
    # blank/absent) — never the raw string/int the file carried.
    _inp, rows = _load(ds)
    for col in _NUMERIC_COLUMNS:
        for row in rows:
            val = row[col]
            assert val is None or isinstance(val, float), (ds.id, col, val)


def test_text_columns_are_str(ds: Dataset) -> None:
    # Every non-numeric output column (except the Feature ID key) is a plain str,
    # blank where absent — never None and never a stray float/NaN.
    _inp, rows = _load(ds)
    text_cols = [
        c for c in ANNOTATION_COLUMNS if c not in _NUMERIC_COLUMNS and c != "Feature ID"
    ]
    for col in text_cols:
        for row in rows:
            assert isinstance(row[col], str), (ds.id, col, row[col])


def test_gnps_columns_only_populated_where_gnps_matched(ds: Dataset) -> None:
    # Any GNPS-sourced field can only carry a value where GNPS actually matched
    # the feature. "Matched" is defined by the input — the feature id is present
    # in the library table — derived here from the raw file, NOT proxied by a
    # non-blank "Compound GNPS" output: a real library row can carry an adduct or
    # taxonomy with a blank compound name, so the compound proxy would spuriously
    # flag it. A populated GNPS field on a feature absent from the library would
    # mean the column leaked onto the wrong row.
    inp, rows = _load(ds)
    gnps_ids = _int_ids(inp.library, _LIB_ID)
    gnps_text_cols = [
        "Adduct GNPS", "Formula GNPS", "SMILES GNPS", "InChI GNPS", "InChIKey GNPS",
        "Library Name (GNPS)", "Library Entry (GNPS)", "Ion Mode (GNPS)",
        "Library Quality (GNPS)", "NPClassifier Pathway", "NPClassifier Superclass",
        "NPClassifier Class", "Superclass (GNPS)", "Class (GNPS)", "Subclass (GNPS)",
    ]
    for row in rows:
        for col in gnps_text_cols:
            if row[col]:
                assert row["Feature ID"] in gnps_ids, (ds.id, col, row["Feature ID"])


def test_mzmine_columns_only_populated_where_mzmine_matched(ds: Dataset) -> None:
    # Mirror of the GNPS check for the MZmine-sourced identity/structure fields:
    # populated only where MZmine annotated the feature — its id present in the
    # annotations input — again derived from the raw file, not proxied by a
    # non-blank "Compound MZmine".
    inp, rows = _load(ds)
    mzmine_ids = _int_ids(inp.annotations, _ANN_ID)
    mzmine_text_cols = [
        "Adduct MZmine", "Formula MZmine", "SMILES MZmine", "InChI MZmine",
        "InChIKey MZmine", "Library Entry (MZmine)",
    ]
    for row in rows:
        for col in mzmine_text_cols:
            if row[col]:
                assert row["Feature ID"] in mzmine_ids, (ds.id, col, row["Feature ID"])


def test_mapped_columns_match_the_best_row_values(ds: Dataset) -> None:
    # End-to-end passthrough check, derived from the raw files: for a sample of
    # features, every mapped output value must equal the corresponding cell of the
    # best-scoring source row (the row whose score the processor kept). This pins
    # that the processor carries values from the *same* row it selected, for
    # whichever columns the dataset populates — not just that something non-blank
    # appears. Covers the feature table (unscored: first row per id) too.
    inp, rows = _load(ds)

    def best_row_by_id(
        records: list[dict], id_key: str, score_key: str | None
    ) -> dict[int, dict]:
        # Mirror the processor: stable-sort by score desc (non-finite last), keep
        # first row per id. score_key=None -> first row per id (feature table).
        indexed = list(enumerate(records))
        if score_key is not None:
            def key(pair: tuple[int, dict]) -> tuple[int, float, int]:
                s = _num(pair[1].get(score_key))
                finite = pd.notna(s) and math.isfinite(s)
                # sort: finite-first, then score desc, then original order (stable)
                return (0 if finite else 1, -float(s) if finite else 0.0, pair[0])
            indexed.sort(key=key)
        best: dict[int, dict] = {}
        for _pos, rec in indexed:
            fid = _num(rec.get(id_key))
            if pd.isna(fid):
                continue
            best.setdefault(int(fid), rec)
        return best

    best_ann = best_row_by_id(inp.annotations, _ANN_ID, "score")
    best_lib = best_row_by_id(inp.library, _LIB_ID, "MQScore")
    best_feat = best_row_by_id(inp.feature_table, _FEAT_ID, None)

    sources = [
        (best_feat, _FEATURE_TABLE_FIELDS),
        (best_ann, _ANNOTATION_FIELDS),
        (best_lib, _LIBRARY_FIELDS),
    ]
    # Sample across the whole output to keep the test quick on big datasets.
    sample = rows[:: max(1, len(rows) // 40)]
    for row in sample:
        fid = row["Feature ID"]
        for best, mapping in sources:
            src = best.get(fid)
            if src is None:
                continue
            for out_col, src_col in mapping.items():
                expected_raw = src.get(src_col)
                got = row[out_col]
                if out_col in _NUMERIC_COLUMNS:
                    exp = _num(expected_raw)
                    if pd.isna(exp) or not math.isfinite(exp):
                        assert got is None, (ds.id, out_col, fid, got)
                    else:
                        assert got == pytest.approx(float(exp)), (ds.id, out_col, fid)
                else:
                    assert got == _to_text(expected_raw), (ds.id, out_col, fid)


def test_full_width_feature_table_is_narrowed_to_the_schema(ds: Dataset) -> None:
    # Feed the raw, full-width MZmine export (hundreds of columns) as the
    # feature_table input, alongside the real annotations and library. Two
    # contracts at integration scale: the output carries *exactly*
    # ANNOTATION_COLUMNS (none of the hundreds of unmapped columns leak through),
    # and the processor doesn't choke on a very wide frame. These exports name
    # their m/z / RT columns 'mz' / 'rt' (not the mapped 'row m/z' / 'row
    # retention time'), so those outputs are blank here — exercising
    # "present-but-differently-named column yields blanks, not an error".
    if ds.full_feature_table is None:
        pytest.skip("no full-width feature table for this dataset")
    inp = AnnotationInput(
        annotations=_records(TESTS_DIR / ds.annotations),
        feature_table=_records(TESTS_DIR / ds.full_feature_table),
        library=_records(TESTS_DIR / ds.library, sep=ds.library_sep),
    )
    rows = AnnotationProcessor().process(inp).annotations
    assert rows
    for row in rows:
        assert list(row.keys()) == ANNOTATION_COLUMNS
        assert row["m/z"] is None       # 'row m/z' absent from this export -> blank
        assert row["RT (min)"] is None  # 'row retention time' absent -> blank


def test_comma_delimited_library_loads_via_library_sep(
    ds: Dataset, tmp_path: Path
) -> None:
    # Real GNPS library exports arrive as TSV or CSV; Dataset.library_sep exists so a
    # dataset can declare which. The committed fixtures are all TSV, so this is the
    # one place the non-default delimiter is exercised: re-emit this dataset's TSV
    # library as comma-delimited, load it back with library_sep=",", and assert the
    # processor output is byte-for-byte identical to the TSV path. Proves library_sep
    # is honoured (not dead config) and that the delimiter is purely a load-time
    # concern invisible at the records boundary.
    tsv_library = _records(TESTS_DIR / ds.library, sep=ds.library_sep)
    csv_path = tmp_path / "library.csv"
    pd.DataFrame(tsv_library).to_csv(csv_path, sep=",", index=False)

    annotations = _records(TESTS_DIR / ds.annotations)
    feature_table = _records(TESTS_DIR / ds.feature_table)
    out_tsv = AnnotationProcessor().process(
        AnnotationInput(
            annotations=annotations, feature_table=feature_table, library=tsv_library
        )
    ).annotations
    out_csv = AnnotationProcessor().process(
        AnnotationInput(
            annotations=annotations,
            feature_table=feature_table,
            library=_records(csv_path, sep=","),
        )
    ).annotations
    assert out_csv == out_tsv
