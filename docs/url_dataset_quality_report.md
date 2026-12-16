# URL Dataset Quality and Preparation

Generated: 2026-12-12T15:36:47.942891+00:00

No model was trained. Both source datasets were left unchanged.

Labels: `0 = phishing`, `1 = legitimate`.

## Source audit

| Source | Rows | Valid rows | Valid label 0 | Valid label 1 | Invalid URLs | Invalid labels |
|---|---:|---:|---:|---:|---:|---:|
| phiusiil_clean | 235370 | 235370 | 100520 | 134850 | 0 | 0 |
| phreshphish | 30000 | 29999 | 13553 | 16446 | 1 | 0 |

PhreshPhish imported partitions: `phreshphish_test=10000 (label 0=4568, label 1=5432)`, `phreshphish_train=20000 (label 0=8985, label 1=11015)`.
Raw PhreshPhish label counts include the one invalid-URL row; the valid label counts above exclude it.

## URL structure by source and label

| Source | Label | Rows | HTTPS | `www` | Non-root path | Query | Mean length | Median | P90 | Mean subdomains |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| phiusiil_clean | 0 (Phishing) | 100520 | 48.63% | 41.5% | 27.14% | 6.04% | 46.62 | 34.0 | 80.0 | 0.84 |
| phiusiil_clean | 1 (Legitimate) | 134850 | 100.0% | 100.0% | 0.0% | 0.0% | 28.23 | 28.0 | 35.0 | 1.03 |
| phreshphish | 0 (Phishing) | 13553 | 86.82% | 7.68% | 48.62% | 13.07% | 58.23 | 39 | 89.0 | 0.5 |
| phreshphish | 1 (Legitimate) | 16446 | 99.43% | 58.2% | 91.99% | 0.01% | 60.53 | 55.0 | 96.0 | 0.85 |

URL structure uses normalized URLs. Subdomains are counted relative to the registrable domain; rows without one use exact-host grouping and are counted in the split summary.

## Duplicate and domain overlap audit

- PhiUSIIL normalized duplicate URL rows: 463 across 463 keys; 1 key has conflicting labels.
- PhreshPhish normalized duplicate URL rows: 0 across 0 keys; 0 keys have conflicting labels.
- Cross-source normalized URL keys shared: 78 (77 same-label, 1 conflicting-label).
- Registrable domains shared across source datasets: 1910 (PhiUSIIL unique: 197131; PhreshPhish unique: 19372).
- Normalized URL keys with conflicting labels were excluded: 2.
- Same-label duplicate rows collapsed in the combined sources: 539.
- `dataset_report.json` records 425 exact duplicate URLs removed during its earlier PhiUSIIL cleaning; this audit detects additional canonical duplicates after host/scheme/default-port/root-path normalization.

## Prepared domain-independent split

The PhreshPhish source-designated `test` partition is retained as the independent test set. Any training URL whose registrable domain (or exact host when no registrable domain exists) occurs in test was removed from training.

- Training rows: 240665; labels `{"0": 100493, "1": 140172}`; domain groups: 207942.
- Independent test rows: 9998; labels `{"0": 4567, "1": 5431}`; domain groups: 6855.
- Training rows removed to prevent test-domain overlap: 14163 across 1,277 domain groups.
- Remaining train/test domain-group overlap: 0.
- Train rows using exact-host fallback (no PSL registrable domain): 1410; test rows: 21.

## Preparation and limitations

- URL normalization lowercases scheme and host, converts hostnames to IDNA ASCII, removes trailing host dots and default ports, and treats an empty path as `/`. Paths, queries, fragments, and `www` are otherwise preserved.
- Same-label duplicate URLs were collapsed and their source names and source-record count retained. Conflicting-label URL keys and invalid URLs were excluded; no labels were inferred.
- Registrable domains use the official Public Suffix List, including its private-domain section, fetched from `https://publicsuffix.org/list/public_suffix_list.dat` at 2026-12-12T15:36:32.838132+00:00. The list was not copied into the repository.
- PhiUSIIL and PhreshPhish have materially different URL structures. In particular, PhiUSIIL legitimate URLs are uniformly HTTPS, `www`-prefixed, and root-path-only, while PhreshPhish legitimate URLs include pathful and non-`www` examples. Source effects remain a training/evaluation limitation.
- This preparation does not establish that either source is representative of current real-world traffic or that labels are independently verified.

## Output files

- Training dataset: `datasets\urls\url_dataset_train.csv`
- Independent test dataset: `datasets\urls\url_dataset_test.csv`
- Preparation script: `scripts\prepare_url_training_data.py`
