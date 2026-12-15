# mf_engine

The **MassFlow engine** — a reusable, importable Python package of *processors*
for MZmine + GNPS metabolomics batches.

## Install

Requires **Python 3.12 or newer**.

From the package directory (editable install for development):

```bash
pip install -e .
```

This installs the runtime dependencies (pandas and numpy) as well. For callers
that read or write Excel files via pandas, install the optional `excel` extra
(adds openpyxl):

```bash
pip install -e ".[excel]"
```

## Usage

```python
from mf_engine import Processor


class UppercaseProcessor(Processor):
    def process(self, data: str) -> str:
        return data.upper()


proc = UppercaseProcessor()
proc.process("hello")  # -> "HELLO"
```

`Processor` is abstract: it cannot be instantiated directly, and every subclass
must implement `process`. It is also generic in its input and output types, so a
subclass may bind them — `class UppercaseProcessor(Processor[str, str])` — for a
precise, type-checked signature, or leave them unbound (as above) for an `Any`
contract.

### AnnotationProcessor

`AnnotationProcessor` merges MZmine + GNPS tables into a per-feature **annotation
table**. It is I/O-free: inputs and outputs are plain records (`list[dict]`),
so it works with loaded CSV rows, database result sets, or JSON — anything that
round-trips through `DataFrame.to_dict("records")`. Each input must be that
`list[dict]`; passing a `DataFrame` directly (instead of `df.to_dict("records")`)
raises a `TypeError` that names the field. It returns only the annotations; any
summaries or interpretation are left to the caller.

```python
from mf_engine.processors.annotation import AnnotationProcessor, AnnotationInput

result = AnnotationProcessor().process(
    AnnotationInput(
        annotations=annotations_records,      # annotations rows
        feature_table=feature_table_records,  # GNPS feature table rows
        library=library_records,              # GNPS library match rows
    )
)
result.annotations  # list[dict], one per annotated feature
result.by_id        # {feature_id: record}, the same records keyed by Feature ID
```

The records boundary means loading real exports is just reading each file and
calling `to_dict("records")`:

```python
import pandas as pd
from mf_engine.processors.annotation import AnnotationProcessor, AnnotationInput

result = AnnotationProcessor().process(
    AnnotationInput(
        annotations=pd.read_csv("annotations.csv").to_dict("records"),
        feature_table=pd.read_csv("gnps_feature_table.csv").to_dict("records"),
        library=pd.read_csv("gnps_merged_results.tsv", sep="\t").to_dict("records"),
    )
)
```

The output schema — the exact keys, in order, of every result record — is
available as `mf_engine.processors.ANNOTATION_COLUMNS`, handy for building a
header row or validating output.

For the precise rules — id matching, the deterministic best-per-feature pick, and
the handling of blank ids and non-numeric scores — see the `AnnotationProcessor`
module docstring.

### AbundanceProcessor

Where `AnnotationProcessor` answers *what* each feature is, `AbundanceProcessor`
answers *how much* of it there is, per sample group. It reads the same feature
table — which carries one peak-area column per sample — and collapses those sample
columns into one value per **sample type**, using the `filename → sample type`
mapping in `metadata.csv`. It is I/O-free in the same way (records in,
records out), and it canonicalises feature ids with the *same* rule as
`AnnotationProcessor`, so the two results join one-to-one on `Feature ID`.

```python
import pandas as pd
from mf_engine.processors.abundance import AbundanceProcessor, AbundanceInput

result = AbundanceProcessor().process(
    AbundanceInput(
        feature_table=pd.read_csv("gnps_feature_table.csv").to_dict("records"),
        metadata=pd.read_csv("metadata.csv").to_dict("records"),
        statistic="mean",                           # default; also "sum", "max", "median", "count"
        sample_type_field="ATTRIBUTE_Sample_Type",  # default; any ATTRIBUTE_* works
    )
)
result.abundances    # list[dict]: {"Feature ID": fid, "<sample type>": value, ...}
result.sample_types  # the ordered sample-type columns in every record
result.by_id         # {feature_id: record}
```

Replicate samples in a group are combined with `statistic` (mean by default; also
`sum`, `max`, `median`, `count`). The output has one row per feature in the feature
table — a superset of the annotated features — so joining to an annotation table is a
left-join on `Feature ID`.

For the precise rules — the two feature-table column conventions, how a zero counts
but a blank/`±inf` cell doesn't, the `None`-vs-`0.0` empty-group result, and the
`ValueError` raised on an unknown `sample_type_field` — see the `AbundanceProcessor`
module docstring.

## Version

`mf_engine.__version__` is read from the installed package metadata (the single
source of truth is `pyproject.toml`). A source tree that was never installed has
no metadata, so it falls back to `"0.0.0"`; install the package
(`pip install -e .`) to get the real version.

## Development

Install the dev tooling and run the checks:

```bash
pip install -e ".[dev]"
pytest        # tests
ruff check .  # lint
mypy          # type-check (config in pyproject.toml drives what's checked)
```

Or run all three at once with the bundled `Makefile`:

```bash
make check  # lint + type-check + tests
```

## Layout

The package lives under `src/mf_engine/` (the **src layout**, so tests always run
against the installed package, not a stray copy on the path): `processors/base.py`
holds the `Processor` ABC, `processors/annotation.py` the `AnnotationProcessor`, and
`processors/abundance.py` the `AbundanceProcessor`. Two internal modules hold the
primitives both processors share — `processors/_ids.py` (feature-id canonicalisation
and the per-table id-column candidate lists, so the two results key on identical ids
and join one-to-one) and `processors/_records.py` (the record type aliases, the
input-shape guard, and small column/numeric/text helpers) — so neither processor
depends on the other's internals; each depends only on these shared modules.

Each `tests/fixtures/batch_N/` directory is one real MZmine + GNPS export set. The
integration tests run every check against every batch via a `DATASETS` registry (in
`test_annotation_fixtures.py` and `test_abundance_fixtures.py`), so adding a batch is
just a new directory plus a registry entry. `AnnotationProcessor` takes the three
annotation tables; `AbundanceProcessor` takes the feature table plus each batch's
`metadata.csv` (the `filename → sample type` mapping).
