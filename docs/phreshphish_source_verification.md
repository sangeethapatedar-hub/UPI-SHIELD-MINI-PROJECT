# PhreshPhish Official Label-Semantics Verification

## Verdict

**VERIFIED for the label values documented by the official dataset repository.**
The upstream `label` field is documented as the text values **`phish`** and
**`benign`**, not numeric 0/1. The importer maps `phish` to project label
`0 = Phishing` and `benign` to project label `1 = Legitimate`; that mapping
matches the official meanings.

There is no official numeric upstream label `0` or `1` to interpret. The
importer's additional numeric-string branches (`"1"` and `"0"`) are not
documented by the official card, so those branches cannot be independently
verified as source conventions.

## Official repository evidence

The importer points to the Hugging Face dataset repository
[`phreshphish/phreshphish`](https://huggingface.co/datasets/phreshphish/phreshphish)
and calls `load_dataset()` for the `train` and `test` splits with
`streaming=True` ([import_phreshphish.py, lines 16–22](../scripts/import_phreshphish.py#L16-L22)).

The official dataset card's `Getting Started` / field-description table says:

> `label` — `'phish'` or `'benign'`

The card describes the dataset as phishing and benign HTML-URL pairs and
reports train/test counts broken down by those same two categories. The
repository API identifies the dataset as `phreshphish/phreshphish`; the
revision observed for this audit is
`eca603e0ecd4f698f8d4d226c088659e72681239` (API `lastModified`:
`2026-10-24T03:07:41Z`).

## Mapping check

| Official upstream string | Meaning in official card | Importer output | Project convention | Result |
|---|---|---:|---|---|
| `phish` | Phishing | 0 | 0 = Phishing | Correct |
| `benign` | Benign / legitimate | 1 | 1 = Legitimate | Correct |

The mapping is implemented in the importer at
[lines 36–42](../scripts/import_phreshphish.py#L36-L42); the importer also
prints its project convention at [line 81](../scripts/import_phreshphish.py#L81).
The downstream preparation script defines `LABELS = {0: "Phishing", 1:
"Legitimate"}` at [line 25](../scripts/prepare_url_training_data.py#L25) and
parses numeric labels at [lines 220–226](../scripts/prepare_url_training_data.py#L220-L226).
It does not reverse the importer's mapped values.

## Integer-zero handling

The importer converts labels with
`str(row.get("label") or "").strip().lower()` at
[line 29](../scripts/import_phreshphish.py#L29). Its behavior depends on the
Python value type:

| Value returned by loader | Value after `or ""` and `str()` | Importer behavior |
|---|---|---|
| `"phish"` | `"phish"` | Written as project label 0 |
| `"benign"` | `"benign"` | Written as project label 1 |
| integer `0` | `""` | Skipped as an unrecognized label |
| integer `1` | `"1"` | Written as project label 0 |
| string `"0"` | `"0"` | Written as project label 1 |

Therefore, **if** the official stream returned integer labels, integer zero
would be skipped. However, the official card documents textual `phish` and
`benign` values, so this audit found no official evidence that integer zero is
part of the source schema or that this bug affected the intended source data.
The loader was not run and the local imported CSV does not preserve upstream
value types, so actual runtime types for the prior export were not verified.

## Local documentation and metadata check

- The local [`phreshphish_urls.csv`](../datasets/urls/phreshphish_urls.csv)
  contains only `url`, mapped numeric `label`, and generated split `source`;
  it does not retain the original upstream label text or type.
- The project [`README.md`](../README.md) is a ScamShield SMS/smishing corpus
  card, not documentation for PhreshPhish.
- [`dataset_report.json`](../datasets/urls/dataset_report.json) describes
  PhiUSIIL cleaning and its label mapping, not PhreshPhish.
- The local PhreshPhish audit and URL quality reports document project-side
  labels and preprocessing, not independent upstream label semantics.
- No local PhreshPhish dataset card or schema file was present under
  `datasets/urls`.

## Source references

1. **Official, revision-pinned dataset card:** [PhreshPhish README at revision
   `eca603e0ecd4f698f8d4d226c088659e72681239`](https://huggingface.co/datasets/phreshphish/phreshphish/blob/eca603e0ecd4f698f8d4d226c088659e72681239/README.md) —
   `Getting Started`, sample-field table (`label: 'phish' or 'benign'`), and
   dataset train/test label counts.
2. **Official repository metadata API:** [Hugging Face dataset metadata](https://huggingface.co/api/datasets/phreshphish/phreshphish) —
   repository ID, resolved revision, and last-modified timestamp.
3. **Local importer:** [`scripts/import_phreshphish.py`](../scripts/import_phreshphish.py#L16-L49) —
   repository ID, streaming split loading, value conversion, and output
   columns.
4. **Local project label convention:** [`scripts/prepare_url_training_data.py`](../scripts/prepare_url_training_data.py#L25) —
   `0 = Phishing`, `1 = Legitimate`.

Only the official Hugging Face dataset repository and its metadata API were
consulted online. No URLs from dataset rows were visited, no dataset files
were downloaded, no import/preparation code was run, and no code, dataset, or
model was modified. Only this report was created.
