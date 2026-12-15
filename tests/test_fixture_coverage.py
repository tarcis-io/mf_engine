"""Guards that the fixture suites' skip-able paths are actually exercised.

Two tests in ``test_annotation_fixtures.py`` call ``pytest.skip`` when a dataset
lacks an optional input: the mapped ``row m/z`` / ``row retention time`` columns,
and a full-width MZmine export. That is the right behaviour for a dataset-generic
suite — but if *every* committed dataset lost the column (or the registry stopped
declaring the full-width export), those tests would turn green by skipping on all
datasets, silently covering nothing.

These module-level checks assert that **at least one** dataset still exercises each
skip-guarded path, so a regression in the fixtures can't hide behind universal
skips. They carry no ``pytestmark``, so (unlike the per-dataset suites) they run
once over the whole registry rather than per dataset.
"""

from __future__ import annotations

from conftest import TESTS_DIR
from conftest import load_records as _records
from test_annotation_fixtures import DATASETS as ANNOTATION_DATASETS


def _feature_table_columns(feature_table: str) -> set[str]:
    cols: set[str] = set()
    for rec in _records(TESTS_DIR / feature_table):
        cols |= rec.keys()
    return cols


def test_some_dataset_carries_the_mapped_mz_and_rt_columns() -> None:
    # Pairs with test_mz_and_rt_populated_for_features_in_the_feature_table, which
    # skips a dataset whose feature table lacks 'row m/z' / 'row retention time'. If
    # no dataset carried them, that test would skip everywhere and assert nothing.
    exercised = [
        ds.id
        for ds in ANNOTATION_DATASETS
        if {"row m/z", "row retention time"} <= _feature_table_columns(ds.feature_table)
    ]
    assert exercised, (
        "no committed dataset carries the mapped 'row m/z' / 'row retention time' "
        "columns, so test_mz_and_rt_populated_... would skip on every dataset"
    )


def test_some_dataset_declares_a_full_width_feature_table() -> None:
    # Pairs with test_full_width_feature_table_is_narrowed_to_the_schema, which skips
    # a dataset whose full_feature_table is None. If none declared one, that test
    # would skip everywhere and the schema-narrowing contract would go unchecked.
    exercised = [
        ds.id for ds in ANNOTATION_DATASETS if ds.full_feature_table is not None
    ]
    assert exercised, (
        "no committed dataset declares a full-width feature table, so "
        "test_full_width_feature_table_is_narrowed_to_the_schema would skip on every "
        "dataset"
    )
