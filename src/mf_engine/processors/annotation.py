"""AnnotationProcessor — build a per-feature annotation table from MZmine + GNPS data.

This processor merges three input tables (annotations, the GNPS feature
table, and the GNPS library matches) into a single *annotations* table: one
record per feature annotated by either source, carrying the feature's measured
values alongside each source's identity, structure, library-match, and taxonomy
fields. :data:`ANNOTATION_COLUMNS` (built from the field maps below) is the exact,
ordered output schema.

Every output field is a **direct passthrough** of an input column — nothing is
interpreted, scored against a threshold, picked between sources, or otherwise
derived. Any downstream decisions (choosing a best-of name, confidence levels,
compound-class flags, group comparisons, summaries, ...) are left to the caller.

Unlike a file-based pipeline, this processor is **I/O-free**: it accepts and
returns plain Python records (``list[dict]``), one dict per row. That maps
directly onto loaded CSV rows, database result sets, JSON arrays, or
``DataFrame.to_dict("records")``. pandas is used internally for the merge, but
never appears at the boundary.

Feature matching
----------------
Features are joined across the three tables by the **value** of their shared
feature id (``id`` / ``row ID`` / ``#Scan#`` — the first recognised column in
each table), canonicalised so the same feature matches even when sources disagree
on type (``1``, ``1.0`` and ``"1"`` are one feature).
:func:`~mf_engine.processors._ids._canonical_id` is the exact specification of that
normalisation and its edge cases (numeric-looking strings, blanks, booleans,
large-integer precision).

A feature annotated by only one source is still emitted, with the other source's
columns left blank — the output row set is the **union of features annotated by
either source**. A feature present only in the feature table (annotated by neither
MZmine nor GNPS) is omitted.

The processor tolerates the mess real tables carry: a blank id drops its row (not
merged with every other blank), the per-source "best match" is the highest
numeric ``score`` / ``MQScore`` with a deterministic first-in-order tie-break, and
an empty table or missing mapped column contributes blanks rather than raising.

See the README for a usage example and the loading-from-CSV pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from mf_engine.processors._ids import (
    _ANNOTATION_ID_CANDIDATES,
    _FEATURE_TABLE_ID_CANDIDATES,
    _LIBRARY_ID_CANDIDATES,
    _sort_key,
    _unique_by_canonical_id,
)
from mf_engine.processors._records import (
    Record,
    Records,
    _check_records,
    _first_present,
    _to_finite_numeric,
    _to_text,
)
from mf_engine.processors.base import Processor

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

# Output schema, single source of truth: output column -> source input column,
# per table. ANNOTATION_COLUMNS and the column order both derive from these, so
# they can't drift.
_FEATURE_TABLE_FIELDS = {
    "m/z": "row m/z",
    "RT (min)": "row retention time",
    "Neutral Mass": "neutral M mass",
    "Best Ion": "best ion",
}
_ANNOTATION_FIELDS = {
    "Score MZmine": "score",
    "Precursor m/z (MZmine)": "precursor_mz",
    "Compound MZmine": "compound_name",
    "Adduct MZmine": "adduct",
    "Formula MZmine": "mol_formula",
    "SMILES MZmine": "smiles",
    "InChI MZmine": "inchi",
    "InChIKey MZmine": "inchi_key",
    "Library Entry (MZmine)": "entry_id",
}
_LIBRARY_FIELDS = {
    "Score GNPS": "MQScore",
    "Precursor m/z (GNPS)": "Precursor_MZ",
    "Exact Mass (GNPS)": "ExactMass",
    "Compound GNPS": "Compound_Name",
    "Adduct GNPS": "Adduct",
    "Formula GNPS": "molecular_formula",
    "SMILES GNPS": "Smiles",
    "InChI GNPS": "INCHI",
    "InChIKey GNPS": "InChIKey",
    "Library Name (GNPS)": "LibraryName",
    "Library Entry (GNPS)": "SpectrumID",
    "Ion Mode (GNPS)": "IonMode",
    "Library Quality (GNPS)": "LibraryQualityString",
    "MZ Error ppm (GNPS)": "MZErrorPPM",
    "Shared Peaks (GNPS)": "SharedPeaks",
    "NPClassifier Pathway": "npclassifier_pathway",
    "NPClassifier Superclass": "npclassifier_superclass",
    "NPClassifier Class": "npclassifier_class",
    "Superclass (GNPS)": "superclass",
    "Class (GNPS)": "class",
    "Subclass (GNPS)": "subclass",
}

# Public output schema: the exact keys, in order, of every AnnotationResult record
# (feature id, then each mapped field). Re-exported from mf_engine.processors.
ANNOTATION_COLUMNS = [
    "Feature ID",
    *_FEATURE_TABLE_FIELDS,
    *_ANNOTATION_FIELDS,
    *_LIBRARY_FIELDS,
]

# Numeric output columns (coerced to float / None); everything else is text.
_NUMERIC_COLUMNS = {
    "m/z",
    "RT (min)",
    "Neutral Mass",
    "Score MZmine",
    "Precursor m/z (MZmine)",
    "Score GNPS",
    "Precursor m/z (GNPS)",
    "Exact Mass (GNPS)",
    "MZ Error ppm (GNPS)",
    "Shared Peaks (GNPS)",
}

# The only *input* columns each table is ever read for: its id candidates plus
# the source columns its field map pulls. Derived from the lists above (never
# hand-maintained) so they can't drift. _records_to_frame projects to these, so
# a wide export (hundreds of unmapped columns) never materialises the columns the
# merge ignores. The id candidates come first so a table carrying several keeps
# all of them and id precedence is still decided by _first_present.
_ANNOTATION_INPUT_COLUMNS = [*_ANNOTATION_ID_CANDIDATES, *_ANNOTATION_FIELDS.values()]
_FEATURE_TABLE_INPUT_COLUMNS = [
    *_FEATURE_TABLE_ID_CANDIDATES,
    *_FEATURE_TABLE_FIELDS.values(),
]
_LIBRARY_INPUT_COLUMNS = [*_LIBRARY_ID_CANDIDATES, *_LIBRARY_FIELDS.values()]


# ---------------------------------------------------------------------------
# I/O containers
# ---------------------------------------------------------------------------


@dataclass
class AnnotationInput:
    """The three input tables, each a list of records (one dict per row).

    Column names follow the MZmine / GNPS conventions — ``id`` / ``compound_name`` /
    ``score`` / ... for annotations, ``row ID`` / ``row m/z`` / ... for the feature
    table, ``#Scan#`` / ``Compound_Name`` / ``MQScore`` / ... for the library. The
    full set of columns each is read for is the ``_*_FIELDS`` maps below; unmapped
    columns are ignored.
    """

    annotations: Records = field(default_factory=list)
    feature_table: Records = field(default_factory=list)
    library: Records = field(default_factory=list)


@dataclass
class AnnotationResult:
    """Output of AnnotationProcessor: the per-feature annotation records."""

    annotations: Records = field(default_factory=list)

    @property
    def by_id(self) -> dict[object, Record]:
        """The annotations keyed by ``Feature ID`` — ``{feature_id: record}``.

        Sugar for the common ``{r["Feature ID"]: r for r in ...}`` lookup. One record
        per feature, so ids are unique. Built fresh on each access, so it reflects the
        current ``annotations`` even if that list has been edited; if that edit left
        two records with the same ``Feature ID``, this keeps the last (the usual
        dict-comprehension behaviour), one entry per distinct id.
        """
        return {record["Feature ID"]: record for record in self.annotations}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _records_to_frame(records: Records, keep: list[str]) -> pd.DataFrame:
    """Build an ``object``-dtype DataFrame of just the columns the merge reads.

    ``keep`` is the table's id candidates plus its mapped source columns (one of
    the ``_*_INPUT_COLUMNS`` lists); only those that a record actually carries are
    kept, in ``keep`` order. Projecting here means a wide export (the full MZmine
    feature table is hundreds of columns) never materialises the columns the merge
    ignores — only the handful it reads. An empty ``records``, or one carrying none
    of ``keep``, yields a frame with no usable id column, which
    :func:`_index_by_feature` already handles.

    Object dtype keeps every cell as its original Python value, so
    :func:`_canonical_id` sees exact ids instead of a column pandas has already
    coerced to ``float64`` (which would round large integer ids through float at
    construction time). The numeric output paths coerce with ``pd.to_numeric``
    themselves and are unaffected.
    """
    if not records:
        return pd.DataFrame()
    present = set().union(*(record.keys() for record in records))
    columns = [col for col in keep if col in present]
    return pd.DataFrame(records, columns=columns, dtype=object)


def _index_by_feature(
    df: pd.DataFrame, id_candidates: list[str], score_col: str | None = None
) -> pd.DataFrame | None:
    """Index ``df`` by feature id, keeping the highest-``score_col`` row per id.

    The sort is stable, so when several rows for a feature share the same score
    the first one in input order is kept — making the result deterministic. With
    ``score_col=None`` (or a column the table lacks) no scoring is applied and
    the first row per id wins — the behaviour wanted for the unscored feature
    table. Returns ``None`` when the table has no recognisable id column (e.g.
    empty).
    """
    id_col = _first_present(df.columns, id_candidates)
    if id_col is None:
        return None
    if score_col is not None and score_col in df.columns:
        # Rank numerically, not lexically ("low" > "high"). Non-numeric, blank,
        # and non-finite (±inf) scores all coerce to NaN and sort last, so a real
        # finite winner always beats them (_to_finite_numeric does the coerce).
        score = _to_finite_numeric(df[score_col])
        ordered = df.iloc[
            score.reset_index(drop=True)
            .sort_values(ascending=False, na_position="last", kind="stable")
            .index
        ]
    else:
        ordered = df
    # Deduplicate on the *canonical* id (not the raw one), keeping the first per
    # id — which the score sort above has made the best-scoring. Canonicalising
    # first is what lets 1 and "1" collapse into one feature.
    indexed = ordered.set_index(id_col)
    return _unique_by_canonical_id(indexed)


def _aligned_column(
    source: pd.DataFrame | None, feature_ids: pd.Index, src_col: str
) -> pd.Series:
    """Align ``source[src_col]`` to ``feature_ids`` (missing rows/table -> NA)."""
    if source is not None and src_col in source.columns:
        return source[src_col].reindex(feature_ids)
    return pd.Series(pd.NA, index=feature_ids)


# ---------------------------------------------------------------------------
# The processor
# ---------------------------------------------------------------------------


class AnnotationProcessor(Processor[AnnotationInput, AnnotationResult]):
    """Merge MZmine + GNPS tables into a per-feature annotation table.

    Input and output are plain records (``list[dict]``) via :class:`AnnotationInput`
    and :class:`AnnotationResult`, so the processor is independent of any storage
    format (CSV, database, JSON, ...).
    """

    def process(self, data: AnnotationInput) -> AnnotationResult:
        """Build the annotations table from the three input tables."""
        _check_records(data.annotations, "annotations")
        _check_records(data.feature_table, "feature_table")
        _check_records(data.library, "library")

        annotations = _records_to_frame(data.annotations, _ANNOTATION_INPUT_COLUMNS)
        feature_table = _records_to_frame(
            data.feature_table, _FEATURE_TABLE_INPUT_COLUMNS
        )
        library = _records_to_frame(data.library, _LIBRARY_INPUT_COLUMNS)

        records = self._build_annotations(annotations, feature_table, library)
        return AnnotationResult(annotations=records)

    # -- internal -----------------------------------------------------------

    def _build_annotations(
        self,
        annotations: pd.DataFrame,
        feature_table: pd.DataFrame,
        library: pd.DataFrame,
    ) -> Records:
        # Scored tables keep the highest-scoring row per feature; the feature
        # table is unscored (score_col=None -> first row per id wins).
        ann = _index_by_feature(annotations, _ANNOTATION_ID_CANDIDATES, "score")
        lib = _index_by_feature(library, _LIBRARY_ID_CANDIDATES, "MQScore")
        feat = _index_by_feature(feature_table, _FEATURE_TABLE_ID_CANDIDATES)

        # Output row set = union of features annotated by either source.
        ids: set[Any] = set()
        if ann is not None:
            ids |= set(ann.index)
        if lib is not None:
            ids |= set(lib.index)
        if not ids:
            return []
        # ordered_ids is the source of truth for the emitted Feature ID values
        # and their exact types; the object-dtype index below is only for
        # aligning the source columns and never re-coerces them.
        ordered_ids = sorted(ids, key=_sort_key)
        feature_ids = pd.Index(ordered_ids, name="Feature ID", dtype=object)

        out = pd.DataFrame(index=feature_ids)
        for source, mapping in (
            (feat, _FEATURE_TABLE_FIELDS),
            (ann, _ANNOTATION_FIELDS),
            (lib, _LIBRARY_FIELDS),
        ):
            for out_col, src_col in mapping.items():
                out[out_col] = _aligned_column(source, feature_ids, src_col)

        return self._to_records(ordered_ids, out)

    @staticmethod
    def _to_records(feature_ids: list[Any], out: pd.DataFrame) -> Records:
        """Convert the assembled frame to records with tidy value types.

        ``feature_ids`` (same order as ``out``'s rows) supplies the ``Feature ID``
        column directly, so each id keeps its exact Python type. Numeric columns
        become ``float``/``None``, text columns ``str``/``""``, per column.
        """
        # Row-position index so columns line up with feature_ids by position,
        # independent of the object-dtype feature id index.
        tidy = pd.DataFrame(index=range(len(feature_ids)))
        for col in out.columns:
            series = out[col].reset_index(drop=True)
            if col in _NUMERIC_COLUMNS:
                # A numeric column is strictly float | None: blank, non-numeric
                # and non-finite (±inf) values all become None, and finite values
                # are built as plain Python floats (never, say, a bool that
                # happened to pass to_numeric). _to_finite_numeric masks non-finite
                # to NaN; pd.notna then maps every NaN to None. Object dtype so None
                # survives to_dict.
                nums = _to_finite_numeric(series)
                values = [float(n) if pd.notna(n) else None for n in nums]
                tidy[col] = pd.Series(values, index=tidy.index, dtype=object)
            else:
                tidy[col] = [_to_text(v) for v in series]

        # Prepend the Feature ID (from the id list, exact type) and rebuild rows
        # with str keys so the result matches the declared Records type.
        raw = tidy.to_dict("records")
        return [
            {"Feature ID": fid, **{str(k): v for k, v in row.items()}}
            for fid, row in zip(feature_ids, raw, strict=True)
        ]
