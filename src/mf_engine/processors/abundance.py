"""AbundanceProcessor — per-feature × per-sample-type abundances from a feature table.

The :class:`AnnotationProcessor` answers *what* each feature is. This processor
answers *how much* of it there is, per sample group: it reads the MZmine/GNPS
**feature table** — which carries one intensity (peak area) column per sample — and
collapses those sample columns into one value per **sample type**, using the
sample-type mapping in ``metadata.csv``.

Like the annotation side it is **I/O-free**: it accepts and returns plain records
(``list[dict]``), one dict per row, and uses pandas only internally. Feature ids
are canonicalised with the *same* :func:`~mf_engine.processors._ids._canonical_id`
the annotation processor uses, so an :class:`AbundanceResult` keyed by ``Feature ID``
joins one-to-one onto an annotation table on the same key.

Grain
-----
One output record per feature **in the feature table** (keyed by its ``row ID`` /
``id`` / ``featureID``). This is the quantitative counterpart of the annotation
table and is typically a *superset* of it — a feature table usually holds far more
features than either source annotated. Callers join the two on ``Feature ID``; a
feature with no abundance row simply had no row in the feature table.

Sample → sample-type mapping
----------------------------
The feature table encodes each sample as an intensity **column**. Two export
conventions are recognised automatically:

* reformatted GNPS export — ``"<sample> Peak area"`` (e.g. ``"C1.mzXML Peak area"``);
* full MZmine export — ``"datafile:<sample>:area"`` (e.g. ``"datafile:C1.mzXML:area"``).

A table is normally all one convention. Should it carry the *same* sample under
both, that sample still feeds its group once (the first column in table order
wins), so one physical sample is never counted or averaged twice.

``metadata`` (the sample-grain ``metadata.csv``) maps each sample's filename
to its group; see :class:`AbundanceInput` for the column conventions. Metadata is
de-duplicated on filename (first wins); a blank filename or group is dropped. A
sample column with no metadata row, and a metadata row whose file has no column,
each simply drop out. ``sample_type_field`` naming a column that no metadata row
carries is a misconfiguration, not a drop-out: it raises ``ValueError``.

Aggregation
-----------
For each feature and each sample type, the per-sample peak areas in that group are
combined with ``statistic`` (``"mean"`` by default; also ``"sum"``, ``"max"``,
``"median"``, ``"count"``). **A zero area is a real measurement** and counts in the
statistic (mean of ``[0, 0, 600]`` is ``200``); a blank, non-numeric, or non-finite
(``±inf``) cell is treated as "not measured" and excluded — the same rule for every
statistic, so an ``inf`` beside real values is dropped, not left to skew one
statistic while poisoning another. A group in which *every* value for a feature is
missing this way yields ``None`` for that cell (``count`` yields ``0``). Output
values are plain Python ``float`` (or ``None``); ``count`` is a ``float`` too, for a
uniform numeric column.

The output columns are the sorted sample types present in the metadata (restricted
to those with at least one matching sample column); their order is
:attr:`AbundanceResult.sample_types`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd

from mf_engine.processors._ids import (
    _FEATURE_TABLE_ID_CANDIDATES,
    _MISSING_ID,
    _canonical_id,
    _sort_key,
)
from mf_engine.processors._records import (
    Record,
    Records,
    _check_records,
    _first_present,
    _ordered_columns,
    _to_finite_numeric,
    _to_text,
)
from mf_engine.processors.base import Processor

# ---------------------------------------------------------------------------
# Schema / configuration
# ---------------------------------------------------------------------------

# Feature-id column candidates: aliased (not redeclared) from the shared list in the
# neutral _ids.py, so this and the annotation processor key features identically (see
# the _ids.py module docstring for why that guarantees the one-to-one join).
_FEATURE_ID_CANDIDATES = _FEATURE_TABLE_ID_CANDIDATES

# Metadata columns. The filename column is matched case-insensitively (real exports
# spell it "filename" or "Filename"); the sample-type field is matched exactly, as
# it is caller-chosen (a case-insensitive guess there could pick the wrong column).
_METADATA_FILENAME = "filename"
_DEFAULT_SAMPLE_TYPE_FIELD = "ATTRIBUTE_Sample_Type"

# The two intensity-column conventions, as (prefix, suffix) around the sample name.
# A column is a sample intensity column iff it starts with prefix and ends with
# suffix (and is longer than the two combined, so the sample name is non-empty).
_REFORMATTED_SUFFIX = " Peak area"
_FULL_PREFIX = "datafile:"
_FULL_SUFFIX = ":area"

# Supported aggregation statistics -> the pandas Series reducer each maps to. Each
# reducer runs on the non-missing values of a group (``skipna`` is irrelevant as
# missing values are dropped first); ``count`` is the number of such values.
_STATISTICS = ("mean", "sum", "max", "median", "count")


def _sample_of_column(column: str) -> str | None:
    """Return the sample name encoded in an intensity column, or ``None``.

    Recognises ``"<sample> Peak area"`` and ``"datafile:<sample>:area"``; any other
    column (m/z, RT, a taxonomy field, ...) returns ``None`` and is ignored.
    """
    if column.endswith(_REFORMATTED_SUFFIX) and len(column) > len(_REFORMATTED_SUFFIX):
        return column[: -len(_REFORMATTED_SUFFIX)]
    if (
        column.startswith(_FULL_PREFIX)
        and column.endswith(_FULL_SUFFIX)
        and len(column) > len(_FULL_PREFIX) + len(_FULL_SUFFIX)
    ):
        return column[len(_FULL_PREFIX) : -len(_FULL_SUFFIX)]
    return None


# ---------------------------------------------------------------------------
# I/O containers
# ---------------------------------------------------------------------------


@dataclass
class AbundanceInput:
    """Inputs for :class:`AbundanceProcessor`.

    ``feature_table`` is the per-feature table (records) whose per-sample intensity
    columns follow one of the two recognised conventions. ``metadata`` is the
    sample-grain ``metadata.csv`` (records), mapping a filename (a ``filename``
    / ``Filename`` column, matched case-insensitively) to a sample type.
    ``sample_type_field`` selects which metadata column names the group (default
    ``ATTRIBUTE_Sample_Type``, matched exactly — real exports vary, e.g. a dataset may
    instead carry ``ATTRIBUTE_Specie`` / ``ATTRIBUTE_Genus``); naming a column no
    metadata row carries raises ``ValueError`` rather than silently mapping nothing.
    ``statistic`` is how replicate samples in a group are combined (default
    ``"mean"``; see :data:`_STATISTICS`).
    """

    feature_table: Records = field(default_factory=list)
    metadata: Records = field(default_factory=list)
    sample_type_field: str = _DEFAULT_SAMPLE_TYPE_FIELD
    statistic: str = "mean"


@dataclass
class AbundanceResult:
    """Output of :class:`AbundanceProcessor`: the per-feature abundance records.

    ``abundances`` is one record per feature: ``{"Feature ID": fid, "<type>": value,
    ...}`` with one key per entry of ``sample_types``. ``sample_types`` is the
    ordered list of sample-type columns present in every record.
    """

    abundances: Records = field(default_factory=list)
    sample_types: list[str] = field(default_factory=list)

    @property
    def by_id(self) -> dict[object, Record]:
        """The abundances keyed by ``Feature ID`` — ``{feature_id: record}``.

        One record per feature, so ids are unique. Built fresh on each access, so it
        reflects the current ``abundances`` even if that list has been edited. If it
        has been edited to hold two records with the same ``Feature ID``, this keeps
        the last (the usual dict-comprehension behaviour), so the result has one entry
        per distinct id.
        """
        return {record["Feature ID"]: record for record in self.abundances}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _filename(row: Record) -> object:
    """Return a record's filename cell, matching the key case-insensitively.

    Real exports spell the column ``filename`` or ``Filename``; the first key equal
    to ``filename`` ignoring case wins (keys are compared in iteration order, which
    for a record from one CSV is the header order).
    """
    for key, value in row.items():
        if isinstance(key, str) and key.lower() == _METADATA_FILENAME:
            return value
    return None


def _as_label(value: object) -> str | None:
    """Normalise a metadata cell to a non-blank text label, or ``None``.

    Both the filename and the sample-type group key are used as text, so any cell
    is rendered with the shared :func:`_to_text` (a blank / NaN / NA / non-finite
    cell becomes ``""``) and then rejected if it is empty or whitespace-only. This
    is what lets a **numeric** group label — an ``ATTRIBUTE_Batch`` of ``1``, a
    concentration, a dilution, any column whose cells a CSV reader hands back as
    ``int``/``float`` — group as the text ``"1"`` rather than being silently
    dropped. It mirrors the intensity path, which already coerces numbers written
    as strings; neither side should be fussy about the other's types.
    """
    text = _to_text(value)
    return text if text.strip() else None


def _require_sample_type_field(metadata: Records, sample_type_field: str) -> None:
    """Raise ``ValueError`` if ``sample_type_field`` names no column in ``metadata``.

    ``sample_type_field`` is matched exactly (unlike the filename column), so a typo
    or a field absent from this batch — ``ATTRIBUTE_SampleTyp``, or asking for
    ``ATTRIBUTE_Sample_Type`` in a batch that only carries ``ATTRIBUTE_Specie`` —
    would otherwise map nothing and yield a silently empty result, indistinguishable
    from genuinely empty inputs. This turns that into an error naming the available
    columns. Metadata with no columns at all (an empty list, or empty rows) is left
    alone: that is the legitimate empty-input case, which still returns an empty
    result rather than raising.
    """
    columns = _ordered_columns(metadata)
    if columns and sample_type_field not in columns:
        available = ", ".join(str(col) for col in columns)
        raise ValueError(
            f"sample_type_field {sample_type_field!r} not found in metadata; "
            f"available columns: {available}. Pass one of these as sample_type_field."
        )


def _sample_type_map(metadata: Records, sample_type_field: str) -> dict[str, str]:
    """Build ``{filename: sample_type}`` from the metadata records.

    First row per ``filename`` wins (metadata carries occasional duplicate rows);
    a row with a blank/missing filename or a blank/missing sample type is skipped.
    The filename column is matched case-insensitively (``filename`` / ``Filename``);
    ``sample_type_field`` is matched exactly. Both values are taken as text (see
    :func:`_as_label`), so a numeric filename or group label is used as its string
    form rather than discarded.
    """
    mapping: dict[str, str] = {}
    for row in metadata:
        filename = _as_label(_filename(row))
        sample_type = _as_label(row.get(sample_type_field))
        if filename is None or sample_type is None:
            continue
        mapping.setdefault(filename, sample_type)
    return mapping


def _column_groups(
    columns: list[str], sample_type: dict[str, str]
) -> dict[str, list[str]]:
    """Map each sample type to the feature-table columns that feed it.

    A column is kept only if it is a recognised intensity column *and* its sample has
    a metadata sample type. Preserves column order within each group (irrelevant to
    the order-independent statistics, but keeps results stable).

    Each physical **sample** feeds its group once. If a table carries the same sample
    under both column conventions (``"A Peak area"`` *and* ``"datafile:A:area"``) —
    out of spec, but it mustn't double-count — the first column in table order wins
    and the duplicate is dropped, so one sample is never averaged or counted twice.
    """
    groups: dict[str, list[str]] = {}
    seen_samples: set[str] = set()
    for column in columns:
        sample = _sample_of_column(column)
        if sample is None:
            continue
        if sample in seen_samples:
            continue
        stype = sample_type.get(sample)
        if stype is None:
            continue
        seen_samples.add(sample)
        groups.setdefault(stype, []).append(column)
    return groups


def _aggregate(frame: pd.DataFrame, columns: list[str], statistic: str) -> pd.Series:
    """Combine ``columns`` of ``frame`` row-wise with ``statistic``.

    Values are coerced to numeric; blanks, non-numeric, and non-finite (``±inf``)
    cells all become NaN and are excluded (a zero is kept — it is a real
    measurement). Masking ``inf`` here, not just on the final scalar, is what keeps
    every statistic consistent: a stray ``inf`` beside real values is dropped like a
    blank rather than poisoning ``mean``/``sum``/``max`` to NaN while ``median``
    silently returns a wrong finite value and ``count`` counts the garbage. This is
    the same coerce-and-mask rule the annotation score ranking uses
    (:func:`_to_finite_numeric`). A row with no usable value in the group yields NaN
    (``count`` yields 0). Returns a float Series aligned to ``frame``.
    """
    numeric = frame[columns].apply(_to_finite_numeric)
    # A reduction of finite inputs can itself overflow to ±inf (e.g. a sum or mean
    # of areas near the float64 ceiling). That is handled downstream — the scalar is
    # masked to None when built into the record — so silence numpy's overflow
    # RuntimeWarning here rather than let it reach a caller running under -W error.
    with np.errstate(over="ignore"):
        if statistic == "count":
            result = numeric.count(axis=1).astype(float)
        elif statistic == "sum":
            # min_count=1 so an all-NaN row yields NaN ("nothing measured"), not 0.
            result = numeric.sum(axis=1, min_count=1)
        else:
            # mean / max / median — all skip NaN; an all-NaN row yields NaN.
            result = getattr(numeric, statistic)(axis=1)
    # pandas' reducers are stubbed as returning Any; the shape is a row-aligned
    # Series here, so pin it (cast, not ignore, matching the package style).
    return cast(pd.Series, result)


# ---------------------------------------------------------------------------
# The processor
# ---------------------------------------------------------------------------


class AbundanceProcessor(Processor[AbundanceInput, AbundanceResult]):
    """Collapse a feature table's per-sample intensities into per-sample-type values.

    Input and output are plain records (``list[dict]``) via :class:`AbundanceInput`
    and :class:`AbundanceResult`, so the processor is independent of any storage
    format. See the module docstring for the mapping, aggregation and grain.
    """

    def process(self, data: AbundanceInput) -> AbundanceResult:
        """Build the per-feature × per-sample-type abundance table."""
        if data.statistic not in _STATISTICS:
            raise ValueError(
                f"unknown statistic {data.statistic!r}; "
                f"expected one of {', '.join(_STATISTICS)}"
            )
        _check_records(data.feature_table, "feature_table")
        _check_records(data.metadata, "metadata")
        _require_sample_type_field(data.metadata, data.sample_type_field)

        sample_type = _sample_type_map(data.metadata, data.sample_type_field)

        # Resolve the id column and sample-type groups from the records' own column
        # names *before* building any frame, so a wide export (the full MZmine table is
        # >1000 columns, only a handful intensities) never materialises the columns the
        # aggregation ignores. _ordered_columns preserves first-seen order, so id
        # precedence and within-group column order are unchanged.
        columns = _ordered_columns(data.feature_table)
        id_col = _first_present(columns, _FEATURE_ID_CANDIDATES)
        groups = _column_groups(columns, sample_type)
        if id_col is None or not groups:
            # No way to key features, or no sample column maps to a type: nothing to
            # emit (an empty result rather than a frame of blank-keyed rows). Also
            # covers an empty feature table (no columns at all).
            return AbundanceResult()

        # Keep only the id column and the intensity columns that feed a group.
        keep = [id_col, *(col for cols in groups.values() for col in cols)]
        frame = pd.DataFrame(data.feature_table, columns=keep, dtype=object)

        sample_types = sorted(groups)
        records = self._build(frame, id_col, groups, sample_types, data.statistic)
        return AbundanceResult(abundances=records, sample_types=sample_types)

    # -- internal -----------------------------------------------------------

    @staticmethod
    def _build(
        frame: pd.DataFrame,
        id_col: str,
        groups: dict[str, list[str]],
        sample_types: list[str],
        statistic: str,
    ) -> Records:
        # Canonicalise ids, drop missing ones, keep the first row per id (below).
        canonical = [_canonical_id(v) for v in frame[id_col]]
        aggregated = {
            stype: _aggregate(frame, cols, statistic).reset_index(drop=True)
            for stype, cols in groups.items()
        }

        first_pos: dict[object, int] = {}
        for pos, fid in enumerate(canonical):
            if fid is _MISSING_ID:
                continue
            first_pos.setdefault(fid, pos)

        def value(series: pd.Series, pos: int) -> float | None:
            v = series.iloc[pos]
            return float(v) if pd.notna(v) and np.isfinite(v) else None

        ordered_ids = sorted(first_pos, key=_sort_key)
        return [
            {
                "Feature ID": fid,
                **{st: value(aggregated[st], first_pos[fid]) for st in sample_types},
            }
            for fid in ordered_ids
        ]
