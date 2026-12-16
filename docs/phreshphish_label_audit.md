# PhreshPhish Label and Data-Quality Audit

## Scope and method

Read-only inspection of [`phreshphish_urls.csv`](../datasets/urls/phreshphish_urls.csv),
the PhreshPhish-attributed rows in
[`url_dataset_train.csv`](../datasets/urls/url_dataset_train.csv),
[`import_phreshphish.py`](../scripts/import_phreshphish.py), and
[`prepare_url_training_data.py`](../scripts/prepare_url_training_data.py).
The CSVs were read locally. URL normalization checks used the preparation
script's normalization function without calling its `main()` function. No URLs
were visited and no network requests were made; the importer and preprocessing
script were not run. In particular, the preprocessing script's network-backed
Public Suffix List fetch and output-writing code were not invoked.

The imported CSV contains the importer's mapped project labels, not the
upstream dataset's original label values or Python types. Accordingly, the
audit can verify the local mapping code and resulting data, but cannot verify
the upstream label semantics without source documentation or preserved raw
labels.

## Verified findings

### Label origin and mapping

The importer names the upstream dataset as `phreshphish/phreshphish`, streams
its `train` and `test` splits, and reads each row's `url` and `label` fields.
It maps the following values to the project convention:

| Upstream label value recognized by importer | Written project label |
|---|---|
| `phish`, `phishing`, `malicious`, or string `"1"` | `0` (Phishing) |
| `benign`, `legitimate`, `safe`, or string `"0"` | `1` (Legitimate) |
| Anything else | Skipped |

The preprocessing script defines the same project mapping, `0 = Phishing`,
`1 = Legitimate`. Its `parse_label()` accepts only numeric 0 or 1, and its
`load_source()` preserves that numeric value; it does not reverse or otherwise
remap the PhreshPhish label. It filters unknown source names and invalid URLs,
collapses same-label normalized URL duplicates, and excludes normalized URL
keys with conflicting labels. Domain-based split filtering can remove rows
from the training output, but does not relabel them.

### Local CSV counts and consistency

The imported [`phreshphish_urls.csv`](../datasets/urls/phreshphish_urls.csv)
has columns `url`, `label`, and `source`; it contains 30,000 rows:

| Source partition | Rows | Label 0 (Phishing) | Label 1 (Legitimate) |
|---|---:|---:|---:|
| `phreshphish_train` | 20,000 | 8,985 | 11,015 |
| `phreshphish_test` | 10,000 | 4,568 | 5,432 |
| Total stored rows | 30,000 | 13,553 | 16,447 |

All stored labels are `0` or `1`, and all source values are one of the two
expected partition names. There are no exact duplicate URL keys, no
preprocessor-normalized duplicate URL keys, and no duplicate URL keys with
conflicting labels within either partition. There are also zero normalized
URL overlaps between the two PhreshPhish partitions.

The preprocessing CSV contains 14,506 rows attributed to
`phreshphish_train`: 14,465 with that source alone and 41 also attributed to
`phiusiil_clean`. Their labels total 7,517 phishing and 6,989 legitimate.
All 14,506 normalize successfully and have unique normalized URLs; their
normalized labels agree with the corresponding raw imported training rows.
This is a post-processing subset, not the original 20,000-row partition:
the preparation code deduplicates combined sources and removes training
domain groups that overlap its designated test partition.

Among the 14,506 PhreshPhish-attributed training rows, seven stored
registrable domains contain both labels (41 rows total): `dropbox.com` (16),
`crazydomains.com` (7), `office.com` (7), `wix.com` (4), `zoom.us` (3),
`cloud.microsoft` (2), and `xfinity.com` (2). These are domain-level label
mixtures, not conflicting duplicate URLs; they do not establish that either
URL-level label is wrong.

### Source metadata and label documentation

The imported CSV's `source` column records only `phreshphish_train` or
`phreshphish_test`; it does not retain the upstream row ID, original label
token/type, collection timestamp, annotation rationale, or dataset revision.
The importer hardcodes the upstream dataset identifier and the mapping shown
above, but the four audited files contain no upstream schema, annotation
guide, or citation that independently confirms the numeric label convention.
The prepared training CSV adds source-record count and
registrable-domain fields, but still does not preserve the original source
label or row-level label evidence.

### Malformed URL

One imported row fails the preprocessing script's URL normalization because
its path contains spaces:

| CSV line | Source | Stored label | URL |
|---:|---|---:|---|
| 23,074 | `phreshphish_test` | 1 (Legitimate) | `https://www.shoppinginformer.com/stores/bath and body works/87` |

It passes the importer's case-sensitive `http://` / `https://` prefix check,
so that check is not sufficient URL validation. The preprocessing
normalizer rejects whitespace and does not include this row in valid prepared
records. The presence of this malformed row is verified; whether its upstream
annotation was correct is not established.

### Legitimate labels with unusual-looking URL structure

The percentages below describe stored label groups, not verified safety.
“Keyword” is a local descriptive scan of path/query text for
`login`, `signin`, `verify`, `account`, `secure`, `update`, `bank`, or
`payment`; it is not an authoritative phishing test.

| Partition | Label | Rows | HTTPS | `www` | Nested path | Query parameters | IP host | Host has digits | Host has hyphen | Keyword in path/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 0 (Phishing) | 8,985 | 87.257% | 3.751% | 54.190% | 7.290% | 0.167% | 26.900% | 40.512% | 3.862% |
| Train | 1 (Legitimate) | 11,015 | 99.401% | 58.901% | 92.547% | 0.000% | 0.000% | 4.376% | 5.202% | 3.568% |
| Test | 0 (Phishing) | 4,568 | 85.968% | 15.412% | 37.653% | 24.453% | 0.328% | 27.299% | 31.852% | 2.518% |
| Test | 1 (Legitimate) | 5,432 | 99.503% | 56.775% | 90.869% | 0.018% | 0.000% | 4.345% | 4.639% | 3.461% |

Thus, label-1 rows do include long/nested paths, some numeric or hyphenated
hostnames, and ordinary path/query terms that can look security-related.
Examples in the stored legitimate group include Microsoft documentation paths
containing `secure-score`, an account/sign-in path, tax account/payment
documentation, and a login-page article. These observations show that such
features occur among URLs labelled legitimate; they do not show that the
labels are wrong.

## Potential code and provenance risks

The following are verified code behaviors; their impact on this particular
CSV is not fully determined:

1. **Falsey numeric zero can be dropped.** The importer obtains a label with
   `str(row.get("label") or "").strip().lower()`. If the upstream dataset
   supplies integer `0`, Python's `or` replaces it with `""` before mapping,
   and that row is skipped as an unknown label. A string `"0"` is truthy and
   maps to project label 1. The local CSV contains both project labels, but it
   does not preserve upstream value types, so this audit cannot determine
   whether integer-zero rows were dropped during the actual export.
2. **Numeric mapping depends on the upstream convention.** The importer
   assumes source `"1"` means phishing and source `"0"` means benign. Its text
   mappings are explicit, but no local source documentation confirms the
   numeric convention. If upstream numeric meanings are reversed, numeric
   labels would be inverted. The current mapped CSV cannot resolve this
   because the original labels were overwritten.
3. **Import URL validation is only a prefix test.** It trims whitespace at
   the ends, then accepts only lowercase `http://` or `https://` prefixes; it
   does not parse the URL. The malformed row above demonstrates that a
   prefixed URL can pass import validation and later fail preprocessing.
   Uppercase schemes would be skipped by the importer; none occur in this CSV.
4. **The imported sample is capped by stream order.** The importer stops after
   up to 20,000 accepted training rows and 10,000 accepted test rows. It does
   not shuffle or stratify. The code therefore selects a prefix of each
   streamed split after filtering; whether this creates meaningful selection
   bias cannot be established from the local files alone.
5. **The CSV does not retain label provenance.** The importer writes only
   `url`, mapped `label`, and generated split `source`. It does not preserve
   the original label token/type, source row ID, label rationale, dataset
   revision, or retrieval date. The prepared training CSV adds
   `source_record_count` and `registrable_domain`, but not the original label
   evidence.

The preprocessing code itself does not appear to silently flip valid
PhreshPhish labels: it parses 0/1, checks the expected source names, normalizes
URLs, and filters or collapses rows as described above. Its `main()` also
fetches the Public Suffix List and writes generated datasets and a report; it
was not executed in this audit.

## Suspicion versus conclusion

**Verified:** the importer contains a numeric-zero truthiness hazard; its
numeric label mapping assumes a particular upstream convention; one
label-1 row is malformed and is rejected by preprocessing; and some
label-1 URLs have ordinary security/account terms or unusual-looking
hostname/path structure. The raw imported partitions contain no duplicate
normalized URLs or same-URL label conflicts.

**Not verified:** that any legitimate label is wrong, that the upstream
numeric convention is actually reversed, or that the integer-zero code path
was used when this CSV was generated. The local files lack the original
labels and authoritative source documentation needed to establish those
claims. Domain-level label mixtures are not by themselves evidence of
incorrect labels because different URLs on one domain can have different
content or behavior.

## Conclusion

The preprocessing stage preserves mapped 0/1 labels and rejects the one
malformed URL; no same-URL conflicts or duplicate normalized URLs were found
in the imported PhreshPhish CSV. The largest unresolved risk lies at import
time: the numeric-label semantics and runtime types are not documented in
these local files, and integer `0` is mishandled by the importer's fallback
expression. The dataset's `source` field records only the imported split,
not the provenance or rationale for individual labels. These gaps warrant
checking the upstream dataset's official schema and retaining original label
values before drawing conclusions about label correctness.
