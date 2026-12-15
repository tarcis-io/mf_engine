"""Integration tests for AbundanceProcessor against real MZmine + GNPS exports.

Run the processor end-to-end over the committed fixtures, deriving every
expectation from each dataset's own inputs (never hard-coding counts), mirroring
``test_annotation_fixtures.py``. The headline contract checked here is that an
:class:`AbundanceResult` keys on the *same* Feature IDs as the annotation table, so
the two join one-to-one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from conftest import TESTS_DIR
from conftest import load_records as _records
from mf_engine.processors.abundance import (
    AbundanceInput,
    AbundanceProcessor,
    _sample_of_column,
)
from mf_engine.processors.annotation import AnnotationInput, AnnotationProcessor


@dataclass(frozen=True)
class Dataset:
    """One committed export set: the feature table + metadata + annotation inputs.

    ``feature_table`` is the reformatted GNPS export (``"<sample> Peak area"``
    columns); ``full_feature_table`` is the raw MZmine export
    (``"datafile:<sample>:area"``). ``annotations`` / ``library`` are only used to
    build the annotation table for the join test.

    ``sample_type_field`` is the metadata column to group by — real exports differ
    (batch_0 has no ``ATTRIBUTE_Sample_Type``, so it groups by ``ATTRIBUTE_Specie``),
    so the test registry declares it per batch rather than relying on one default.
    ``filename_field`` is the metadata filename column (case varies: ``filename`` vs
    ``Filename``); the tests derive expectations from the raw file, so they need the
    exact spelling even though the processor itself matches it case-insensitively.
    """

    id: str
    feature_table: str
    metadata: str
    annotations: str
    library: str
    full_feature_table: str
    sample_type_field: str = "ATTRIBUTE_Sample_Type"
    filename_field: str = "filename"
    library_sep: str = "\t"


DATASETS = [
    Dataset(
        id="batch_0",
        feature_table="fixtures/batch_0/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_0/metadata.csv",
        annotations="fixtures/batch_0/annotations.csv",
        library="fixtures/batch_0/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_0/mzmine_full_feature_table.csv",
        sample_type_field="ATTRIBUTE_Specie",  # no ATTRIBUTE_Sample_Type in this batch
        filename_field="Filename",             # capital F in this batch
    ),
    Dataset(
        id="batch_1",
        feature_table="fixtures/batch_1/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_1/metadata.csv",
        annotations="fixtures/batch_1/annotations.csv",
        library="fixtures/batch_1/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_1/mzmine_full_feature_table.csv",
    ),
    Dataset(
        id="batch_2",
        feature_table="fixtures/batch_2/gnps_feature_table_reformated.csv",
        metadata="fixtures/batch_2/metadata.csv",
        annotations="fixtures/batch_2/annotations.csv",
        library="fixtures/batch_2/gnps_merged_results.tsv",
        full_feature_table="fixtures/batch_2/mzmine_full_feature_table.csv",
    ),
]

_FEAT_ID = "row ID"

# ``_records`` (the CSV/TSV loader) and ``TESTS_DIR`` are shared across the
# fixture suites and imported from ``conftest`` at the top of the file.

_CACHE: dict[str, tuple[AbundanceInput, Any]] = {}


def _load(ds: Dataset):
    if ds.id not in _CACHE:
        inp = AbundanceInput(
            feature_table=_records(TESTS_DIR / ds.feature_table),
            metadata=_records(TESTS_DIR / ds.metadata),
            sample_type_field=ds.sample_type_field,
        )
        result = AbundanceProcessor().process(inp)
        _CACHE[ds.id] = (inp, result)
    return _CACHE[ds.id]


def _meta_map(ds: Dataset) -> dict[str, str]:
    """``{filename: sample_type}`` from the raw metadata, per this dataset's columns.

    Mirrors the processor independently (first non-blank row per filename wins), so
    the expectation is derived from the files, not from the processor.
    """
    mapping: dict[str, str] = {}
    for row in _records(TESTS_DIR / ds.metadata):
        fn, st = row.get(ds.filename_field), row.get(ds.sample_type_field)
        if isinstance(fn, str) and fn.strip() and isinstance(st, str) and st.strip():
            mapping.setdefault(fn, st)
    return mapping


def _expected_sample_types(ds: Dataset) -> set[str]:
    """Sample types that have at least one matching intensity column, from raw files."""
    mapping = _meta_map(ds)
    ft_cols = pd.read_csv(TESTS_DIR / ds.feature_table, nrows=0).columns
    present = set()
    for col in ft_cols:
        sample = _sample_of_column(col)
        if sample in mapping:
            present.add(mapping[sample])
    return present


pytestmark = pytest.mark.parametrize("ds", DATASETS, ids=[d.id for d in DATASETS])


def test_fixtures_are_consumable_and_nonempty(ds: Dataset) -> None:
    _inp, result = _load(ds)
    assert result.abundances
    assert all(isinstance(r, dict) for r in result.abundances)
    assert result.sample_types


def test_every_row_is_feature_id_plus_the_sample_types(ds: Dataset) -> None:
    # No matter which samples a dataset carries, every row has exactly
    # ["Feature ID", *sample_types] in order.
    _inp, result = _load(ds)
    expected_keys = ["Feature ID", *result.sample_types]
    for row in result.abundances:
        assert list(row.keys()) == expected_keys


def test_sample_types_match_the_metadata(ds: Dataset) -> None:
    # The output columns are exactly the metadata sample types that have a matching
    # intensity column — derived independently from the raw files.
    _inp, result = _load(ds)
    assert set(result.sample_types) == _expected_sample_types(ds)
    assert result.sample_types == sorted(result.sample_types)


def test_row_count_is_the_feature_table_feature_count(ds: Dataset) -> None:
    # One abundance row per (canonical, non-blank) feature id in the feature table.
    inp, result = _load(ds)
    col = pd.to_numeric(
        pd.Series([r.get(_FEAT_ID) for r in inp.feature_table]), errors="coerce"
    )
    expected = {int(v) for v in col.dropna()}
    got = {r["Feature ID"] for r in result.abundances}
    assert got == expected


def test_feature_ids_are_ints_sorted_ascending(ds: Dataset) -> None:
    _inp, result = _load(ds)
    ids = [r["Feature ID"] for r in result.abundances]
    assert all(isinstance(i, int) for i in ids)
    assert ids == sorted(ids)


def test_values_are_float_or_none(ds: Dataset) -> None:
    # Every sample-type cell is a plain float or None — never a numpy scalar or NaN.
    _inp, result = _load(ds)
    for row in result.abundances:
        for st in result.sample_types:
            val = row[st]
            assert val is None or (isinstance(val, float) and np.isfinite(val)), (
                ds.id, st, val
            )


def test_mean_matches_independently_recomputed_values(ds: Dataset) -> None:
    # The headline passthrough check: for a sample of features and sample types,
    # recompute the mean straight from the raw feature table + metadata and compare.
    inp, result = _load(ds)
    meta_map = _meta_map(ds)
    ft = pd.DataFrame(inp.feature_table)
    # group feature-table columns by sample type
    groups: dict[str, list[str]] = {}
    for col in ft.columns:
        sample = _sample_of_column(col)
        if sample in meta_map:
            groups.setdefault(meta_map[sample], []).append(col)
    ids = pd.to_numeric(ft[_FEAT_ID], errors="coerce")

    sample_rows = result.abundances[:: max(1, len(result.abundances) // 30)]
    for row in sample_rows:
        fid = row["Feature ID"]
        pos = ids[ids == fid].index[0]  # first feature-table row for this id
        for st in result.sample_types:
            vals = pd.to_numeric(ft.loc[pos, groups[st]], errors="coerce")
            vals = vals[np.isfinite(vals)]
            got = row[st]
            if len(vals) == 0:
                assert got is None, (ds.id, st, fid)
            else:
                assert got == pytest.approx(float(vals.mean())), (ds.id, st, fid)


def test_count_matches_the_number_of_finite_cells_per_group(ds: Dataset) -> None:
    # The fixture suite otherwise only recomputes `mean`; this covers a second
    # statistic on real data. `count` must equal the number of finite (non-blank,
    # non-±inf) cells in the group — derived independently from the raw files — and
    # a group with no finite cell yields 0.0 (not None, unlike the other statistics).
    inp, _mean_result = _load(ds)
    result = AbundanceProcessor().process(
        AbundanceInput(
            feature_table=inp.feature_table,
            metadata=inp.metadata,
            sample_type_field=ds.sample_type_field,
            statistic="count",
        )
    )
    meta_map = _meta_map(ds)
    ft = pd.DataFrame(inp.feature_table)
    groups: dict[str, list[str]] = {}
    for col in ft.columns:
        sample = _sample_of_column(col)
        if sample in meta_map:
            groups.setdefault(meta_map[sample], []).append(col)
    ids = pd.to_numeric(ft[_FEAT_ID], errors="coerce")

    sample_rows = result.abundances[:: max(1, len(result.abundances) // 30)]
    for row in sample_rows:
        fid = row["Feature ID"]
        pos = ids[ids == fid].index[0]  # first feature-table row for this id
        for st in result.sample_types:
            vals = pd.to_numeric(ft.loc[pos, groups[st]], errors="coerce")
            expected = float(np.isfinite(vals).sum())
            got = row[st]
            assert got == pytest.approx(expected), (ds.id, st, fid)
            assert isinstance(got, float)  # count is a float too, for a uniform column


def test_full_width_export_is_processed_with_the_same_grouping(ds: Dataset) -> None:
    # The full MZmine export names intensities "datafile:<sample>:area" instead of
    # "<sample> Peak area". Feeding it must be *structurally* equivalent: the same
    # sample-type columns are discovered (both conventions resolve to the same
    # sample filenames and thus the same metadata groups), each row is
    # Feature ID + those types, and every value is a float/None. The *numbers* are
    # NOT asserted equal — the two exports are different renderings of the same run
    # (the full export rounds areas and writes NaN where the reformatted writes 0),
    # so they are genuinely different inputs, not two encodings of identical data.
    inp_reformatted, result_reformatted = _load(ds)
    full_inp = AbundanceInput(
        feature_table=_records(TESTS_DIR / ds.full_feature_table),
        metadata=inp_reformatted.metadata,
        sample_type_field=ds.sample_type_field,
    )
    result_full = AbundanceProcessor().process(full_inp)
    # The two exports may carry different sample *sets* (the full export can omit
    # samples the reformatted one keeps), so the full export's sample types are a
    # non-empty subset of the reformatted one's — not necessarily equal.
    assert set(result_full.sample_types)
    assert set(result_full.sample_types) <= set(result_reformatted.sample_types)
    assert result_full.abundances
    expected_keys = ["Feature ID", *result_full.sample_types]
    for row in result_full.abundances:
        assert list(row.keys()) == expected_keys
        for st in result_full.sample_types:
            val = row[st]
            assert val is None or (isinstance(val, float) and np.isfinite(val))
    # The two tables describe the same run, so they share the bulk of their features.
    assert set(result_full.by_id) & set(result_reformatted.by_id)


def test_abundances_join_cleanly_with_annotations(ds: Dataset) -> None:
    # The whole reason the two processors share _canonical_id: where an annotated
    # feature also has abundances, the Feature IDs match *exactly* (same int value
    # and type), so a dict join needs no coercion. The abundance table is the
    # feature table's features, which is a superset of the annotated ones EXCEPT for
    # GNPS-only features (annotated via the library but absent from the feature
    # table) — those legitimately have no abundance row. So the join is a clean
    # left-join from annotations, with the only misses being GNPS-only features.
    _inp, abundance = _load(ds)
    ann_inp = AnnotationInput(
        annotations=_records(TESTS_DIR / ds.annotations),
        feature_table=_records(TESTS_DIR / ds.feature_table),
        library=_records(TESTS_DIR / ds.library, sep=ds.library_sep),
    )
    ann_rows = AnnotationProcessor().process(ann_inp).annotations
    ann_ids = {r["Feature ID"] for r in ann_rows}
    abundance_ids = set(abundance.by_id)

    # Feature-table ids (what the abundance table is built from), derived from raw.
    ft_col = pd.to_numeric(
        pd.Series([r.get(_FEAT_ID) for r in _inp.feature_table]), errors="coerce"
    )
    ft_ids = {int(v) for v in ft_col.dropna()}

    # Every matched id is an int and lines up by value — no type coercion needed.
    matched = ann_ids & abundance_ids
    assert matched
    assert all(isinstance(fid, int) for fid in matched)
    # An annotated feature has an abundance row iff it is in the feature table; the
    # only annotated features without one are exactly those absent from it.
    assert (ann_ids & ft_ids) == matched
    assert (ann_ids - abundance_ids) == (ann_ids - ft_ids)
