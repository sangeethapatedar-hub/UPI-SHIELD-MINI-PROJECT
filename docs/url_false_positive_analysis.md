# False-Positive Analysis: URL Feature Ablation

## Scope and reproduction

This analysis uses only [`url_dataset_train.csv`](../datasets/urls/url_dataset_train.csv),
the experiment implementation in
[`experiment_url_feature_ablation.py`](../scripts/experiment_url_feature_ablation.py),
and the saved all-features and reduced-structural models under
[`run_20261212T165631_250228Z`](../models/feature_ablation/run_20261212T165631_250228Z).
The independent test CSV was not loaded. No URLs were visited, no model was
trained, and no files other than this report were changed.

The split was reproduced with `GroupShuffleSplit(test_size=0.20,
random_state=42)`, using the stored registrable domain as the group and the
experiment's exact-host/IP fallback where it is blank. It matches the saved
experiment metadata:

| Partition | Rows | Domain groups | Phishing (0) | Legitimate (1) |
|---|---:|---:|---:|---:|
| Train portion | 193,074 | 166,353 | 80,887 | 112,187 |
| Validation portion | 47,591 | 41,589 | 19,606 | 27,985 |

Domain-group overlap is zero. The two saved models were loaded as-is. The
extractor's `predict` output was used for the class decision, and the reported
phishing probability is `predict_proba` for class 0. For these binary models,
false positives are legitimate rows (`label=1`) predicted as class 0. The
observed decision boundary is 0.5.

Source groups below use the exact `source` value. The combined
`phiusiil_clean;phreshphish_train` attribution is kept separate rather than
double-counted in either source.

## False positives and phishing-probability distributions

Probability summaries use `min / median / p90 / p95 / max`. “All legitimate”
includes both false positives and correctly classified legitimate URLs;
“correct” means predicted class 1. FPR is false positives divided by all
legitimate validation rows for that source.

| Source attribution | Model | Legitimate rows | False positives | FPR | All legitimate P0 | False-positive P0 | Correct P0 |
|---|---|---:|---:|---:|---|---|---|
| `phiusiil_clean` | All | 26,627 | 11 | 0.0413% | .00052 / .00542 / .01508 / .02323 / .79254 | .55460 / .65497 / .78812 / .79033 / .79254 | .00052 / .00542 / .01506 / .02312 / .49172 |
| `phiusiil_clean` | Reduced | 26,627 | 5 | 0.0188% | .00143 / .00591 / .01431 / .02278 / .75157 | .60263 / .61547 / .70744 / .72950 / .75157 | .00143 / .00591 / .01417 / .02278 / .48810 |
| `phreshphish_train` | All | 1,348 | 449 | 33.3086% | .00063 / .21872 / .90327 / .96205 / .99983 | .50027 / .79970 / .97901 / .98859 / .99983 | .00063 / .08273 / .39549 / .44501 / .49865 |
| `phreshphish_train` | Reduced | 1,348 | 455 | 33.7537% | .00161 / .26633 / .90805 / .96834 / .99992 | .50154 / .81507 / .97677 / .99281 / .99992 | .00161 / .09565 / .41515 / .45166 / .49739 |
| `phiusiil_clean;phreshphish_train` | All | 10 | 0 | 0% | .00385 / .00523 / .01081 / .01299 / .01516 | — | .00385 / .00523 / .01081 / .01299 / .01516 |
| `phiusiil_clean;phreshphish_train` | Reduced | 10 | 0 | 0% | .00349 / .00586 / .01101 / .01173 / .01245 | — | .00349 / .00586 / .01101 / .01173 / .01245 |

Source-level confusion matrices, in actual rows `[0, 1]` and predicted columns
`[0, 1]`:

| Source attribution | All-features matrix | Reduced-structural matrix |
|---|---|---|
| `phiusiil_clean` | `[[17825, 263], [11, 26616]]` | `[[17832, 256], [5, 26622]]` |
| `phreshphish_train` | `[[1461, 56], [449, 899]]` | `[[1456, 61], [455, 893]]` |
| Combined attribution | `[[1, 0], [0, 10]]` | `[[1, 0], [0, 10]]` |

The source difference is pronounced: both models produce very few PhiUSIIL
false positives, but classify about one third of the PhreshPhish-train
legitimate validation rows as phishing. The combined-source group is small
(10 legitimate rows) and should not be treated as a stable rate.

## False positives compared with correctly classified legitimate URLs

The following are descriptive feature comparisons within each exact source.
Means are shown as `false positives / correctly classified legitimate`; small
PhiUSIIL false-positive counts (11 and 5) make those estimates especially
unstable.

| Source / model | Largest observed contrasts |
|---|---|
| PhiUSIIL / All | `num_digits` 2.73 / 0.05; `domain_label_count` and `num_dots` 3.09 / 2.15; `num_subdomains` 1.09 / 0.15; `domain_letter_ratio` 0.700 / 0.908; `url_length` 34.45 / 28.27 |
| PhiUSIIL / Reduced | `num_dots`, `domain_label_count` 3.80 / 2.15; `num_subdomains` 1.80 / 0.15; `url_length` 38.20 / 28.27; `domain_length` 25.20 / 15.27; `domain_entropy` 3.74 / 3.31 |
| PhreshPhish train / All | `num_hyphens` 0.67 / 3.55; `path_character_count` 19.62 / 40.81; `url_length` 47.18 / 66.55; `num_subdomains` 0.54 / 0.20; `domain_length` 18.40 / 15.00 |
| PhreshPhish train / Reduced | `num_hyphens` 0.70 / 3.55; `path_character_count` 19.87 / 40.82; `url_length` 47.45 / 66.54; `num_subdomains` 0.52 / 0.21; `domain_length` 18.30 / 15.02 |

Saved-model global PredictionValuesChange importance also ranks `has_https`
highest for both models (60.81 for all-features; 58.82 for reduced), followed
by hostname/URL complexity signals such as `num_dots`, `domain_label_count`,
and `num_subdomains`. These are global, non-directional importances: they do
not prove that a feature caused any particular false positive. Most listed
false positives are HTTPS, so HTTPS importance alone does not explain their
individual scores.

The strongest source-specific pattern is that PhreshPhish-train false
positives tend to have shorter URLs and paths, fewer hyphens, and somewhat
more hostname labels/subdomains than correctly classified legitimate URLs.
The few PhiUSIIL false positives tend to have more digits and more hostname
labels/subdomains. Some are long legitimate paths with ordinary terms such as
`update` or `login`; the existing suspicious-word flag is based on path/query
substrings and is not sufficient to explain the overall pattern. These are
associations in this validation split, not causal findings or verified
real-world labels.

Across the two models, 11 distinct PhiUSIIL legitimate URLs are false
positives under at least one model (all 11 under All; 5 under Reduced).
Therefore 30 unique PhiUSIIL false-positive URLs do not exist in this
validation set; all 11 are shown below rather than padding the sample.
PhreshPhish train has 504 distinct false positives across the two models
(449 All, 455 Reduced, 400 shared); 30 are shown, selected evenly across the
union's maximum phishing-probability range.

## Representative false-positive URLs and extracted values

Every listed row has actual label `1` (Legitimate). Predictions and P0 values
are shown for both models; `FP under` indicates which model(s) predicted
phishing. The `features` object contains these 15 extracted features:
`url_length`, `domain_length`, `path_segment_count`,
`path_character_count`, `num_dots`, `num_hyphens`, `num_digits`,
`num_subdomains`, `domain_label_count`, `domain_digit_ratio`,
`domain_letter_ratio`, `domain_entropy`, `has_https`,
`has_suspicious_word`, and `has_query`. Feature values were extracted from
the existing extractor; no URL was visited.

### `phiusiil_clean` (all 11 unique false positives)

| URL | Actual | All prediction / P0 | Reduced prediction / P0 | FP under | Extracted feature values |
|---|---:|---|---|---|---|
| `https://www.3kids2dogsand1oldhouse.co.za/` | 1 | 0 / .554599 | 1 / .488100 | All | `{"url_length":41,"domain_length":28,"path_segment_count":0,"path_character_count":1,"num_dots":3,"num_hyphens":0,"num_digits":3,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0.1071,"domain_letter_ratio":0.8214,"domain_entropy":3.9233,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.88844ferry.com/` | 1 | 0 / .587726 | 1 / .351510 | All | `{"url_length":27,"domain_length":14,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":5,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0.3571,"domain_letter_ratio":0.5714,"domain_entropy":3.1820,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.st-marys-catholic.bromley.sch.uk/` | 1 | 0 / .590091 | 1 / .484343 | All | `{"url_length":45,"domain_length":32,"path_segment_count":0,"path_character_count":1,"num_dots":4,"num_hyphens":2,"num_digits":0,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0,"domain_letter_ratio":0.8438,"domain_entropy":3.9917,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.10000birds.com/` | 1 | 0 / .595250 | 1 / .351510 | All | `{"url_length":27,"domain_length":14,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":5,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0.3571,"domain_letter_ratio":0.5714,"domain_entropy":3.2359,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.sizerpro.cherry-design.com/` | 1 | 0 / .569846 | 0 / .615468 | All, Reduced | `{"url_length":39,"domain_length":26,"path_segment_count":0,"path_character_count":1,"num_dots":3,"num_hyphens":1,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.8846,"domain_entropy":3.8253,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.19thcircuitcourt.state.il.us/` | 1 | 0 / .654971 | 0 / .612841 | All, Reduced | `{"url_length":41,"domain_length":28,"path_segment_count":0,"path_character_count":1,"num_dots":4,"num_hyphens":0,"num_digits":2,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0.0714,"domain_letter_ratio":0.8214,"domain_entropy":3.5706,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.dami.army.pentagon.mil/` | 1 | 0 / .688213 | 0 / .641261 | All, Reduced | `{"url_length":35,"domain_length":22,"path_segment_count":0,"path_character_count":1,"num_dots":4,"num_hyphens":0,"num_digits":0,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0,"domain_letter_ratio":0.8636,"domain_entropy":3.6292,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.stnicholas610.herts.sch.uk/` | 1 | 0 / .732249 | 0 / .602632 | All, Reduced | `{"url_length":39,"domain_length":26,"path_segment_count":0,"path_character_count":1,"num_dots":4,"num_hyphens":0,"num_digits":3,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0.1154,"domain_letter_ratio":0.7692,"domain_entropy":3.8731,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.takingcharge.csh.umn.edu/` | 1 | 0 / .742850 | 0 / .751566 | All, Reduced | `{"url_length":37,"domain_length":24,"path_segment_count":0,"path_character_count":1,"num_dots":4,"num_hyphens":0,"num_digits":0,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0,"domain_letter_ratio":0.875,"domain_entropy":3.8035,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.5858-7979.xyz/` | 1 | 0 / .788117 | 1 / .486426 | All | `{"url_length":26,"domain_length":13,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":1,"num_digits":8,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0.6154,"domain_letter_ratio":0.2308,"domain_entropy":3.0851,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.nh1816.nl/` | 1 | 0 / .792541 | 1 / .305565 | All | `{"url_length":22,"domain_length":9,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":4,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0.4444,"domain_letter_ratio":0.4444,"domain_entropy":2.7255,"has_https":1,"has_suspicious_word":0,"has_query":0}` |

### `phreshphish_train` (30 representative false positives)

| URL | Actual | All prediction / P0 | Reduced prediction / P0 | FP under | Extracted feature values |
|---|---:|---|---|---|---|
| `https://dealerconnect.chrysler.com/sales/cscweb/cscsales/dealersales/menuaction.do` | 1 | 0 / .500269 | 1 / .425040 | All | `{"url_length":82,"domain_length":26,"path_segment_count":5,"path_character_count":48,"num_dots":3,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.9231,"domain_entropy":3.5945,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.italam.org/lms/course/newview.php` | 1 | 1 / .443371 | 0 / .518547 | Reduced | `{"url_length":45,"domain_length":10,"path_segment_count":3,"path_character_count":23,"num_dots":3,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9,"domain_entropy":3.1219,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.israelnationalnews.com/news/400958` | 1 | 0 / .531419 | 1 / .431635 | All | `{"url_length":46,"domain_length":22,"path_segment_count":2,"path_character_count":12,"num_dots":2,"num_hyphens":0,"num_digits":6,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9545,"domain_entropy":3.5726,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.daily-journal.com/news/crime/update-kankakee-police-make-2-arrests-in-wednesdays-homicide/article_62056560-8188-11ef-a4df-7b0fb0ef1fab.html` | 1 | 0 / .553539 | 1 / .098056 | All | `{"url_length":151,"domain_length":17,"path_segment_count":4,"path_character_count":122,"num_dots":3,"num_hyphens":13,"num_digits":20,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.8824,"domain_entropy":3.7345,"has_https":1,"has_suspicious_word":1,"has_query":0}` |
| `https://ova.patientbillhelp.com/paybill/paybill` | 1 | 0 / .564394 | 0 / .571673 | All, Reduced | `{"url_length":47,"domain_length":23,"path_segment_count":2,"path_character_count":16,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.913,"domain_entropy":3.7081,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.partsdistributing.com/pdc/ccrz__products` | 1 | 1 / .433614 | 0 / .580783 | Reduced | `{"url_length":52,"domain_length":21,"path_segment_count":2,"path_character_count":19,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9524,"domain_entropy":3.749,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://aguacalientecasinos.com/properties/palm-springs/` | 1 | 0 / .602301 | 0 / .548477 | All, Reduced | `{"url_length":56,"domain_length":23,"path_segment_count":2,"path_character_count":25,"num_dots":1,"num_hyphens":1,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9565,"domain_entropy":3.5342,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://filezilla-project.org/download.php` | 1 | 0 / .626677 | 0 / .567719 | All, Reduced | `{"url_length":42,"domain_length":21,"path_segment_count":1,"path_character_count":13,"num_dots":2,"num_hyphens":1,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9048,"domain_entropy":3.7849,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.comcourts.gov.au/dashboard` | 1 | 0 / .649404 | 0 / .640471 | All, Reduced | `{"url_length":38,"domain_length":16,"path_segment_count":1,"path_character_count":10,"num_dots":3,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.875,"domain_entropy":3.3278,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://lifeloopapp.com/bridgeseniorliving/home` | 1 | 0 / .626007 | 0 / .672036 | All, Reduced | `{"url_length":47,"domain_length":15,"path_segment_count":2,"path_character_count":24,"num_dots":1,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9333,"domain_entropy":3.1396,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://access.si.edu/national-zoo` | 1 | 0 / .576026 | 0 / .702276 | All, Reduced | `{"url_length":34,"domain_length":13,"path_segment_count":1,"path_character_count":13,"num_dots":2,"num_hyphens":1,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.8462,"domain_entropy":2.8731,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.2ndswing.com/checkout/` | 1 | 0 / .724661 | 0 / .631467 | All, Reduced | `{"url_length":34,"domain_length":12,"path_segment_count":1,"path_character_count":10,"num_dots":2,"num_hyphens":0,"num_digits":1,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0.0833,"domain_letter_ratio":0.8333,"domain_entropy":3.4183,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.mygov.scot/court-fees` | 1 | 0 / .703716 | 0 / .742645 | All, Reduced | `{"url_length":33,"domain_length":10,"path_segment_count":1,"path_character_count":11,"num_dots":2,"num_hyphens":1,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9,"domain_entropy":3.1219,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://smallbusiness.chron.com/transfer-adobe-acrobat-new-computer-dont-cd-66009.html` | 1 | 0 / .736767 | 0 / .778546 | All, Reduced | `{"url_length":86,"domain_length":23,"path_segment_count":1,"path_character_count":55,"num_dots":3,"num_hyphens":7,"num_digits":5,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.913,"domain_entropy":3.654,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://services.osakagas.co.jp/portalc/contents-1/pc/crossword/result.html` | 1 | 0 / .807047 | 0 / .779888 | All, Reduced | `{"url_length":75,"domain_length":23,"path_segment_count":5,"path_character_count":44,"num_dots":4,"num_hyphens":1,"num_digits":1,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0,"domain_letter_ratio":0.8696,"domain_entropy":3.5014,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://docs.posit.co/ide/user/ide/guide/data/data-viewer.html` | 1 | 0 / .780005 | 0 / .832804 | All, Reduced | `{"url_length":62,"domain_length":13,"path_segment_count":6,"path_character_count":41,"num_dots":3,"num_hyphens":1,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.8462,"domain_entropy":2.8731,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://concurrenthro.com/` | 1 | 0 / .842138 | 0 / .851969 | All, Reduced | `{"url_length":26,"domain_length":17,"path_segment_count":0,"path_character_count":1,"num_dots":1,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9412,"domain_entropy":3.1307,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://vsa121.kaseya.net/authenticate/` | 1 | 0 / .863146 | 0 / .806440 | All, Reduced | `{"url_length":39,"domain_length":17,"path_segment_count":1,"path_character_count":14,"num_dots":2,"num_hyphens":0,"num_digits":3,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0.1765,"domain_letter_ratio":0.7059,"domain_entropy":3.3372,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://kentoncountykyclerk.com/` | 1 | 0 / .851512 | 0 / .878131 | All, Reduced | `{"url_length":32,"domain_length":23,"path_segment_count":0,"path_character_count":1,"num_dots":1,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9565,"domain_entropy":3.4358,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://smashboards.com/` | 1 | 0 / .896525 | 0 / .895186 | All, Reduced | `{"url_length":24,"domain_length":15,"path_segment_count":0,"path_character_count":1,"num_dots":1,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9333,"domain_entropy":3.1899,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://login.webtemp.no/` | 1 | 0 / .901843 | 0 / .909620 | All, Reduced | `{"url_length":25,"domain_length":16,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.875,"domain_entropy":3.5,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.studyinholland.co.uk/studielink.html` | 1 | 0 / .860604 | 0 / .921883 | All, Reduced | `{"url_length":48,"domain_length":20,"path_segment_count":1,"path_character_count":16,"num_dots":4,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.9,"domain_entropy":3.7219,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://setip.incentive-pro.com/asm_pulls` | 1 | 0 / .927443 | 0 / .933261 | All, Reduced | `{"url_length":41,"domain_length":23,"path_segment_count":1,"path_character_count":10,"num_dots":2,"num_hyphens":1,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.8696,"domain_entropy":3.5884,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://webbook.nist.gov/` | 1 | 0 / .945459 | 0 / .951576 | All, Reduced | `{"url_length":25,"domain_length":16,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.875,"domain_entropy":3.4528,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://www.volksbanking.de/services_cloud/portal/login` | 1 | 0 / .960628 | 0 / .814356 | All, Reduced | `{"url_length":55,"domain_length":15,"path_segment_count":3,"path_character_count":28,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9333,"domain_entropy":3.6402,"has_https":1,"has_suspicious_word":1,"has_query":0}` |
| `https://bsu.vitalsource.com/` | 1 | 0 / .964528 | 0 / .971539 | All, Reduced | `{"url_length":28,"domain_length":19,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.8947,"domain_entropy":3.7216,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://dexscreener.com/solana/2yhxxfhiwjwxmizmstprghiktwsuyffx2us2kh8p7kpq` | 1 | 0 / .969343 | 0 / .978545 | All, Reduced | `{"url_length":75,"domain_length":15,"path_segment_count":2,"path_character_count":52,"num_dots":1,"num_hyphens":0,"num_digits":5,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9333,"domain_entropy":3.1069,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://101032.click.validclick.net/cad.php` | 1 | 0 / .986261 | 0 / .987317 | All, Reduced | `{"url_length":43,"domain_length":27,"path_segment_count":1,"path_character_count":8,"num_dots":4,"num_hyphens":0,"num_digits":6,"num_subdomains":2,"domain_label_count":4,"domain_digit_ratio":0.2222,"domain_letter_ratio":0.6667,"domain_entropy":3.708,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `https://tutors-network-together.circle.so/home` | 1 | 0 / .993211 | 0 / .994706 | All, Reduced | `{"url_length":46,"domain_length":33,"path_segment_count":1,"path_character_count":5,"num_dots":2,"num_hyphens":2,"num_digits":0,"num_subdomains":1,"domain_label_count":3,"domain_digit_ratio":0,"domain_letter_ratio":0.8788,"domain_entropy":3.7229,"has_https":1,"has_suspicious_word":0,"has_query":0}` |
| `http://www.paclii.org/` | 1 | 0 / .999612 | 0 / .999917 | All, Reduced | `{"url_length":22,"domain_length":10,"path_segment_count":0,"path_character_count":1,"num_dots":2,"num_hyphens":0,"num_digits":0,"num_subdomains":0,"domain_label_count":2,"domain_digit_ratio":0,"domain_letter_ratio":0.9,"domain_entropy":3.1219,"has_https":0,"has_suspicious_word":0,"has_query":0}` |

## Limitations

These are source-labelled rows from one domain-separated validation split.
The labels are not independently verified, and the sample is not a real-world
accuracy estimate. Global feature importance and subgroup feature differences
are descriptive; neither establishes causality. No thresholds were changed.
