# URL Dataset Quality and Leakage Audit

## Scope and method

Audited the existing `datasets/urls/url_dataset_train.csv` and
`datasets/urls/url_dataset_test.csv`, and inspected
`scripts/prepare_url_training_data.py`. The audit was read-only: it used local
CSV contents, URL parsing, and the stored `registrable_domain` values. It did
not invoke the preparation script's PSL download or dataset-writing path, visit
URLs, generate datasets, or train/evaluate a model.

Labels are `0 = Phishing` and `1 = Legitimate`. Exact URL duplicates were
checked by the stored URL string; normalized duplicates were checked with the
preparation script's `normalize_url()` function. Structural fields were parsed
locally: HTTPS from scheme, `www` from hostname prefix, root path when the path
is empty or slash-only, nested path otherwise, query parameters when
`parse_qsl(..., keep_blank_values=True)` returns at least one pair, IP via
`ipaddress`, and subdomains as hostname labels beyond the stored registrable
domain.

## Row and label counts

| Split | Rows | Phishing (0) | Legitimate (1) |
|---|---:|---:|---:|
| Train | 240,665 | 100,493 (41.76%) | 140,172 (58.24%) |
| Test | 9,998 | 4,567 (45.68%) | 5,431 (54.32%) |

## Duplicates and split leakage

| Check | Train | Test | Across splits |
|---|---:|---:|---:|
| Exact duplicate URL keys / extra rows | 0 / 0 | 0 / 0 | 0 |
| Preparation-normalized duplicate keys / extra rows | 0 / 0 | 0 / 0 | 0 |
| Distinct nonblank registrable domains | 207,753 | 6,838 | 0 shared |
| Domain groups, including exact-host/IP fallback | 207,942 | 6,855 | 0 shared |

The registrable-domain check excludes blank values: 1,410 train rows and 21
test rows have no stored registrable domain. They were included in the
domain-group comparison using the preparation script's exact-host or IP
fallback; that comparison also found zero overlap. No URL normalized to an
invalid/empty key during this audit.

## Label distribution by source attribution

Semicolon-separated source values are retained as a single attribution
category.

| Split | Source attribution | Phishing (0) | Legitimate (1) | Total |
|---|---|---:|---:|---:|
| Train | `phiusiil_clean` | 92,976 | 133,183 | 226,159 |
| Train | `phiusiil_clean;phreshphish_train` | 6 | 35 | 41 |
| Train | `phreshphish_train` | 7,511 | 6,954 | 14,465 |
| Test | `phreshphish_test` | 4,566 | 5,398 | 9,964 |
| Test | `phiusiil_clean;phreshphish_test` | 1 | 33 | 34 |

The test set is almost entirely from the PhreshPhish test partition, while
training is dominated by PhiUSIIL and also includes PhreshPhish training rows.
The inspected preparation code assigns the designated PhreshPhish test
partition to test and removes training records whose domain group occurs in
test. This prevents domain overlap, but it does not make the source or URL
structure distributions identical.

## Registrable domains with conflicting labels

| Scope | Conflicting domains | Rows in those domains |
|---|---:|---:|
| Train | 138 | 810 |
| Test | 13 | 122 |
| Combined | 151 | 932 |

Examples with the total number of rows for that domain include train
`pinata.cloud` (276), `cutt.ly` (51), `crazydomains.com` (47),
`wpengine.com` (30), and `dropbox.com` (17); test `imdb.com` (36),
`google.com` (17), `ca.gov` (14), `zendesk.com` (13), and `github.com` (5).
These are within-split conflicts, not train/test leakage. A shared
registrable domain can host both legitimate and phishing URLs, so this is not
by itself proof of a mislabeled row; it does mean domain identity alone cannot
determine the row label.

## URL structure by class

Percentages are within each split and label. Subdomain percentages use only
rows with a nonblank registrable domain; other columns use all rows.

| Split | Class | Rows | HTTPS | `www` | Root path | Nested path | Query params | IP host | Has subdomain* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | Phishing (0) | 100,493 | 48.310% | 41.631% | 71.756% | 28.244% | 5.668% | 0.618% | 61.579% |
| Train | Legitimate (1) | 140,172 | 99.956% | 97.866% | 95.578% | 4.422% | 0.000% | 0.000% | 98.795% |
| Test | Phishing (0) | 4,567 | 85.965% | 15.393% | 62.339% | 37.661% | 24.458% | 0.328% | 56.489% |
| Test | Legitimate (1) | 5,431 | 99.503% | 56.767% | 9.133% | 90.867% | 0.018% | 0.000% | 80.795% |

*Among rows with a registrable-domain assignment.

Train and test are not structurally comparable within either class:

- For phishing URLs, test has 37.655 percentage points more HTTPS, 26.238
  points less `www`, and 18.790 points more query-bearing URLs than train.
- For legitimate URLs, test has 86.445 points fewer root paths (and
  correspondingly more nested paths), 41.099 points less `www`, and 18.000
  points fewer URLs with subdomains than train.

The legitimate-class root-path difference is especially large. The source
attributions above are consistent with substantial source/structure shift,
though these aggregate counts do not establish which feature a particular
model used.

## Potential structural shortcuts and the known false positives

All six previously tested legitimate examples (Google, Wikipedia, World Bank,
GitHub, Microsoft, and Python documentation) use HTTPS, a root path, and no
query parameters. Three are bare-apex URLs (Google, Wikipedia, and GitHub);
World Bank and Python documentation use named subdomains, and Microsoft uses
`www`. For the bare-apex subset, the explicit composite profile is HTTPS, no
`www` or other subdomain, root path, and no query parameters. The current
datasets contain:

| Split | Class | Homepage-like rows | Share of class |
|---|---|---:|---:|
| Train | Phishing (0) | 18,764 | 18.67% |
| Train | Legitimate (1) | 236 | 0.168% |
| Test | Phishing (0) | 855 | 18.72% |
| Test | Legitimate (1) | 129 | 2.38% |

This profile is therefore strongly associated with phishing in the training
data, despite being a normal pattern for legitimate websites. Training
legitimate URLs are also almost always `www`-prefixed and root-only, while
test legitimate URLs are mostly non-`www` and nested. These imbalances are
plausible structural shortcuts that could contribute to false positives on
bare-apex homepages, and show why high aggregate validation accuracy need not
mean good performance on this subgroup. They are evidence of dataset
association, not proof of model causality; this audit did not inspect model
feature importance or per-URL explanations.

For context, the test split contains 17 `google.com` rows (5 phishing, 12
legitimate), 264 `wikipedia.org` rows (all legitimate), and 5 `github.com`
rows (3 phishing, 2 legitimate). None of these registrable domains occurs in
training, consistent with the domain-separated split. These domain-level
counts do not establish that the exact bare-root URLs were present in either
split.

## Conclusions and limitations

- No exact or preparation-normalized URL duplicates occur within or across the
  current splits.
- There is no registrable-domain or fallback domain-group overlap between
  train and test.
- 151 registrable domains have both labels within their respective split(s);
  those conflicts may reflect different URL-level behavior and warrant
  inspection before treating domain as a label proxy.
- URL structures differ substantially between train and test, especially for
  legitimate root versus nested paths and `www` prevalence.
- The homepage-like profile is rare among training legitimate rows and much
  more frequent among phishing rows. This is a credible dataset-level
  explanation for false positives, but model attribution requires separate
  analysis.
- This audit verifies stored labels and structural distributions only; it
  does not establish label correctness, source representativeness, or
  real-world detection performance.
