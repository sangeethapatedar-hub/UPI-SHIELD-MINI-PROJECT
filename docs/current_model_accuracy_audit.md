# Current URL Detector Accuracy Audit

**Audit date:** 2026-12-18  
**Mode:** Read-only. No model was trained, no dataset or threshold was changed, and the independent test CSV was not used for new scoring or tuning.

## Training follow-up (2026-12-18)

The training paths now share a PhreshPhish-only, 25% domain holdout selected
from the full training CSV. The holdout has 3,636 valid rows across 3,139
domains; it contains both labels and has zero overlap with training domains.
CatBoost and URLNet use the same held-out domain set, and the autoencoder pool
is restricted to CatBoost's training partition. CatBoost now monitors
validation accuracy, and URLNet selects checkpoints by validation accuracy
with ROC-AUC as a tie-breaker.

The retrained candidate reached 89.16% CatBoost and 91.97% URLNet accuracy on
the clean validation fold. Its final independent-test hybrid accuracy was
90.65% without the autoencoder override and 90.58% with it. These are below
the previously stored 93.52% and 93.59% results, respectively. The test set
was used only for this final acceptance evaluation, not for tuning. The
candidate was not promoted; the prior active model artifacts were restored
from the checked-in backup. Full candidate results are in
`../evaluation/results_accuracy_selected.json`.

## Executive findings

1. **The reported ~87% is not the measured accuracy of the current three-model runtime.** The stored 87.6026% is CatBoost's independent-test accuracy. The stored 87.5625% is an older CatBoost+Autoencoder (CB+AE) test result. Neither metric includes URLNet. The complete current runtime was evaluated here only on the training-derived validation fold: 97.8997%; that figure is not a trustworthy independent estimate because the validation fold overlaps the reconstructed URLNet and autoencoder training pools.
2. **The independent test has a markedly different source and URL-structure mix.** It is almost entirely PhreshPhish test data, while only 6.48% of this v2 validation fold is PhreshPhish-attributed. The existing dataset audit also reports substantial within-class structure shifts between train and test.
3. **There is no URLNet class inversion.** Project labels are `0 = Phishing`, `1 = Legitimate`; URLNet maps these to model classes `1 = Phishing`, `0 = Legitimate`. Training, validation, and inference all use output index 1 as phishing.
4. **There is a verified training/evaluation contamination risk and a smaller runtime decision inconsistency.** Reconstructing the checked-in split recipes shows 5,739 validation URLs / 8,526 validation rows on URLNet training URLs / domains, and 2,383 legitimate validation URLs across 2,255 domains in the autoencoder training pool. On the common validation cohort, the AE override added 8 false positives while correcting 7 false negatives; the final classification differs from its displayed probability threshold in 15 cases.

These are measured observations and recipe-level findings, not proof that any one factor alone causes the test-set decline.

## Scope and method

Inspected the URLNet dataset, training, inference, model and preprocessing code; the v2 runtime classifier and feature extractor; the v2 training script; model metadata; thresholds; and existing dataset-quality audits.

To compare the three saved models on one cohort, reconstructed the v2 script's 15% `GroupShuffleSplit` validation fold from `url_dataset_train.csv` using its seed, URL feature validity filtering, PhiUSIIL `www` modification, and registrable-domain groups. Evaluated the saved CatBoost, URLNet and autoencoder artifacts on exactly those 35,281 rows. The model outputs and runtime decision logic were evaluated in batches using the same feature extractor, scaler, URLNet preprocessor, model thresholds, and hybrid logic as the serving implementation.

The CatBoost results exactly reproduce the stored v2 validation metrics in `url_catboost_v2_features.json`, providing a check that this validation fold reconstruction matches the v2 training recipe. Three rows were rejected by feature extraction before the validation split. All metrics treat **phishing as the positive class**. Confusion matrices are `[[TN, FP], [FN, TP]]`; rates are proportions of the corresponding actual class. Autoencoder ROC-AUC uses reconstruction error as an anomaly score, not a calibrated probability. Hybrid ROC-AUC uses the runtime's mean CatBoost/URLNet probability.

The independent test set was not re-scored. Its previously stored metrics are referenced only to identify the origin of the 87% figure and the existing CB+AE result. No threshold was changed or chosen using those results.

## URLNet label mapping

| Stage | Mapping / probability used | Finding |
|---|---|---|
| Prepared CSV | `0 = Phishing`, `1 = Legitimate` | Same project convention documented by the data preparation script. |
| `backend/urlnet/dataset.py` | `label == 0` becomes model target `1`; `label == 1` becomes target `0` | Correctly converts project labels to URLNet's class order. |
| `backend/urlnet/train.py` | `CrossEntropyLoss` targets are those converted labels; validation uses `softmax(outputs, dim=1)[:, 1]` | Class 1 is treated as phishing during training evaluation. |
| `backend/urlnet/predict.py` | `predict_proba()` returns `softmax(logits, dim=1)[0][1]` | Class 1 is treated as phishing at inference. |
| `backend/qr_analysis/url_classifier.py` | Calls `URLNetPredictor.predict_proba()` and compares it with the URLNet threshold | Same phishing probability is used by the hybrid. |

**Conclusion: no class inversion found.** Output class index **1** is phishing; index 0 is legitimate. The training code computes `class_weights` but instantiates plain `nn.CrossEntropyLoss()` without passing them, so the weights have no effect. This is a training configuration issue, not a label inversion.

## Validation results: all rows

Validation cohort: **35,281 rows** — 14,153 phishing and 21,128 legitimate. Thresholds were CatBoost 0.50, URLNet 0.50, ensemble 0.50, and autoencoder error 0.4489858150.

| Model / decision | Accuracy | Precision | Recall | F1 | Confusion matrix `[[TN,FP],[FN,TP]]` | FPR | FNR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 96.47% | 97.57% | 93.53% | 95.51% | `[[20799,329],[916,13237]]` | 1.56% | 6.47% | 0.9846 |
| URLNet | 96.86% | 96.45% | 95.70% | 96.07% | `[[20629,499],[608,13545]]` | 2.36% | 4.30% | 0.9893 |
| Autoencoder anomaly-only | 72.03% | 99.35% | 30.47% | 46.64% | `[[21100,28],[9840,4313]]` | 0.13% | 69.53% | 0.9576 |
| Complete hybrid runtime classification | 97.90% | 98.87% | 95.86% | 97.34% | `[[20973,155],[586,13567]]` | 0.73% | 4.14% | 0.9932 |

The hybrid's classification rule is not merely its probability threshold. It labels phishing when either the mean CatBoost/URLNet probability is at least 0.50 **or** the autoencoder flags an anomaly and either individual model crosses its own threshold.

| Comparison | Accuracy | Precision | Recall | F1 | Confusion matrix | FPR | FNR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean CatBoost/URLNet probability >= 0.50, without AE override | 97.90% | 98.93% | 95.81% | 97.34% | `[[20981,147],[593,13560]]` | 0.70% | 4.19% | 0.9932 |

On this fold, the AE override flips 15 probability-negative rows to phishing: 8 are legitimate and 7 are phishing. Thus it adds 8 false positives and removes 7 false negatives, reducing total accuracy by one row versus the probability-only decision. The standalone anomaly detector has high precision but misses 69.53% of phishing rows at its configured threshold.

## Validation results by source

Source assignment follows the v2 training convention: the 4 rows attributed to both sources are included with PhreshPhish because the script uses `source.str.contains("phreshphish_train")`. They are not double-counted. The PhiUSIIL-only group contains 32,995 rows; the PhreshPhish-attributed group contains 2,286.

### PhiUSIIL-only — 32,995 rows (12,946 phishing, 20,049 legitimate)

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix `[[TN,FP],[FN,TP]]` | FPR | FNR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 96.93% | 98.14% | 93.96% | 96.01% | `[[19819,230],[782,12164]]` | 1.15% | 6.04% | 0.9864 |
| URLNet | 96.79% | 96.23% | 95.55% | 95.89% | `[[19565,484],[576,12370]]` | 2.41% | 4.45% | 0.9884 |
| Autoencoder anomaly-only | 72.94% | 99.70% | 31.13% | 47.45% | `[[20037,12],[8916,4030]]` | 0.06% | 68.87% | 0.9656 |
| Complete hybrid runtime | 97.97% | 99.01% | 95.79% | 97.37% | `[[19925,124],[545,12401]]` | 0.62% | 4.21% | 0.9930 |

### PhreshPhish-attributed, including 4 dual-attributed rows — 2,286 rows (1,207 phishing, 1,079 legitimate)

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix `[[TN,FP],[FN,TP]]` | FPR | FNR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 89.81% | 91.55% | 88.90% | 90.21% | `[[980,99],[134,1073]]` | 9.18% | 11.10% | 0.9590 |
| URLNet | 97.94% | 98.74% | 97.35% | 98.04% | `[[1064,15],[32,1175]]` | 1.39% | 2.65% | 0.9981 |
| Autoencoder anomaly-only | 58.88% | 94.65% | 23.45% | 37.58% | `[[1063,16],[924,283]]` | 1.48% | 76.55% | 0.7757 |
| Complete hybrid runtime | 96.85% | 97.41% | 96.60% | 97.00% | `[[1048,31],[41,1166]]` | 2.87% | 3.40% | 0.9936 |

These source-level validation scores are descriptive, not clean generalization estimates for every model: the validation cohort overlaps the reconstructed URLNet and autoencoder training pools as detailed below.

## Examples from the validation fold

These are examples of **stored dataset labels**, not independent judgments about current website contents. URLs are defanged to prevent accidental navigation. Probabilities shown are phishing scores from 0 to 1.

### Legitimate labels classified as phishing by the complete hybrid

| Defanged URL | CatBoost | URLNet | AE anomaly flag | Hybrid |
|---|---:|---:|---|---|
| `hxxps://plainfeld[.]salzburg[.]at/` | 0.963 | 0.199 | No | Phishing |
| `hxxps://twenty3[.]media/` | 0.786 | 0.354 | No | Phishing |
| `hxxps://kiriazi-egypt[.]one/` | 0.157 | 0.995 | No | Phishing |
| `hxxps://htfine-chem[.]com/` | 0.337 | 0.876 | No | Phishing |

### Phishing labels classified as legitimate by the complete hybrid

| Defanged URL | CatBoost | URLNet | AE anomaly flag | Hybrid |
|---|---:|---:|---|---|
| `hxxps://jnlklknlknlk[.]agilecrm[.]com/landing/5390662233292800` | 0.580 | 0.368 | No | Legitimate |
| `hxxps://dmbelectricinc[.]com/` | 0.034 | 0.553 | No | Legitimate |
| `hxxps://calstatela[.]proofkeeping[.]com/user@calstatela[.]edu` | 0.287 | 0.001 | No | Legitimate |
| `hxxps://www[.]apple-us[.]info/` | 0.440 | 0.384 | No | Legitimate |

## Causes and integrity checks

### 1. Source and URL-structure shift — verified

The existing [dataset audit](url_dataset_audit.md) reports 240,665 training rows (41.76% phishing) and 9,998 independent test rows (45.68% phishing). The test contains 9,964 PhreshPhish-test-attributed rows, while this validation fold contains 2,286 PhreshPhish-attributed rows out of 35,281 (6.48%). Training is dominated by PhiUSIIL.

The same audit finds substantial structural differences between train and test within each class: test phishing URLs are 37.66 percentage points more often HTTPS and 18.79 points more often query-bearing; test legitimate URLs are 86.45 points less often root-path URLs and 41.10 points less often `www`-prefixed. This is consistent with the large source-specific CatBoost validation gap (96.93% on PhiUSIIL-only versus 89.81% on PhreshPhish-attributed), although the particular test-set loss cannot be causally assigned from aggregate metrics alone.

### 2. Validation overlap across model-specific split recipes — verified in the checked-in recipes

- The v2 CatBoost fold uses all feature-valid training rows and a domain-group split. It has zero domain overlap between its own train and validation portions, and its saved validation metrics reproduce exactly.
- URLNet constructs a different 48,506-row candidate pool (all PhreshPhish training rows plus sampled PhiUSIIL classes), then makes a separate 85/15 domain split. Reconstructing both recipes from current data finds **5,739 exact URL matches** and **8,526 v2-validation rows on URLNet-training domains**. Its own URLNet train/validation split has no domain overlap, but that does not make the separately reconstructed v2 validation fold independent of URLNet training. The saved checkpoint does not contain row IDs, so exact artifact provenance cannot be proven from the checkpoint alone.
- The v2 autoencoder pool is made from the full feature-valid training CSV before its separate 80/20 split. Reconstructing that split finds **2,383 legitimate v2-validation URLs across 2,255 v2-validation domains in the autoencoder training portion**. Its internal held-out AE loss therefore does not establish that the main v2 validation fold is unseen by the AE.

Consequently, 97.90% is a common-cohort comparison, but not a clean independent validation result for URLNet and AE. The URLNet results may be optimistic due to training exposure. The no-overlap assertions in the individual split recipes do not prevent cross-recipe overlap.

### 3. Training/inference URL representation mismatch — verified

`train_hybrid_v2.py` strips `https://www.` from 60% of PhiUSIIL legitimate URLs before its validation split; 12,067 such rows are present in this v2 validation fold. `dataset.py` similarly strips `www` from 65% of its sampled PhiUSIIL legitimate URLs. At serving time, `url_classifier.py` does not apply either stripping step: the feature extractor sees the incoming hostname, and URLNet canonicalization lowercases it but retains `www`. This creates a train/validation-versus-serving representation mismatch, especially for `hostname_subdomain_count` and URLNet's hostname tokens. Its accuracy impact has not been isolated by an ablation.

The v2 numeric feature schema itself is consistent: the 37 ordered `FEATURE_NAMES` match the CatBoost metadata, and the same extractor is used at train and runtime. No feature-order or model/scaler dimensional mismatch was found.

### 4. Autoencoder decision rule and probability do not fully agree — verified

The runtime reports only the mean CatBoost/URLNet phishing probability. The autoencoder can nevertheless change the classification through an additional OR clause, so the returned probability is not always the probability corresponding to the returned class. On this validation fold, 15 rows are classified phishing while their reported mean probability is below threshold; 8 are legitimate-label rows. The AE anomaly flag itself marked 28 legitimate validation rows, of which 8 became additional false positives through the override.

The stored thresholds file reports CatBoost-only independent-test accuracy 87.6026% and CB+AE accuracy 87.5625% (not the current three-model runtime). In those stored results the CB+AE OR rule changes the confusion matrix from `[[5036,395],[844,3719]]` to `[[5000,431],[812,3751]]`: 36 more false positives and 32 fewer false negatives, for 4 fewer correct rows overall. This is a small net accuracy loss, with a recall/false-positive tradeoff.

### 5. Labels, imbalance, duplicates, and domain leakage

- **Class inversion:** none in URLNet (see mapping table).
- **Class imbalance:** prepared training data is 41.76% phishing / 58.24% legitimate; validation is 40.10% / 59.90%; independent test is 45.68% / 54.32%. The shift is relevant, but not an extreme imbalance by itself. URLNet's computed class weights are unused; CatBoost uses balanced class weights and sample weights.
- **Label conflicts:** the existing [dataset audit](url_dataset_audit.md) reports registrable domains with both labels (138 in train and 13 in test). These are domain-level conflicts, not duplicate URL keys with opposing labels, and do not prove any row is mislabeled. The [PhreshPhish audit](phreshphish_label_audit.md) notes the original upstream label token/type is not retained. Its importer assumes numeric source label `"1"` means phishing and `"0"` benign; moreover, `str(row.get("label") or "")` drops an integer `0` before mapping. The local CSV cannot establish whether the upstream numeric convention or types caused actual mislabels; treat this as an unresolved provenance risk, not a verified cause of the 87% result.
- **Duplicates / domain leakage:** the existing dataset audit reports no exact or preparation-normalized URL duplicates across train/test and no train/test domain-group overlap. The reconstructed v2 CatBoost train/validation split also has no group overlap. The cross-recipe URLNet/AE validation overlaps above are the exception for using the v2 fold as a shared evaluation cohort; they are not evidence of leakage into the independent test.
- **Malformed URLs:** v2 feature extraction rejected 3 of 240,665 training CSV rows before creating this validation fold. This audit's model metrics cover feature-valid rows and do not evaluate the runtime's malformed-host fallback path.

## What the 87% number measures

The values are persisted in [hybrid_thresholds_v2.json](../models/hybrid_thresholds_v2.json) and repeated in [url_catboost_v2_features.json](../models/url_catboost_v2_features.json):

| Stored metric | Accuracy | What it evaluates |
|---|---:|---|
| `catboost_test_metrics` | 87.6026% | CatBoost alone on the independent test set |
| `hybrid_cb_ae_test_metrics` | 87.5625% | CatBoost + autoencoder OR decision on the independent test set |

The checked-in [v2 training script](../scripts/train_hybrid_v2.py) computes and saves these two independent-test entries. It does not evaluate URLNet or the current three-model runtime on that test set. **Therefore the reported ~87% is not established as the three-model hybrid's accuracy.** The new 97.90% result is the complete runtime on the v2 validation cohort, not on the independent test set, and is subject to the overlap and distribution caveats above. The independent test remains untouched by this audit.

## Top three verified contributors / risks

1. **Train-to-test source and structural shift.** Verified by source composition and within-class structure statistics in the existing dataset audit, and consistent with lower CatBoost performance on the PhreshPhish-attributed v2 validation subset.
2. **Validation overlap between independently constructed model splits.** The checked-in recipes reconstruct to 5,739 URLNet-train URL matches / 8,526 rows on URLNet-train domains and 2,383 AE-train legitimate validation URLs. This makes the common validation score especially optimistic for URLNet and the complete hybrid.
3. **Mismatch between de-biased training URLs and serving URLs, plus AE override cost.** `www` stripping is applied in training/validation but not inference; the AE OR decision also adds false positives and can disagree with the reported probability. Their isolated effect beyond the measured confusion-matrix changes remains unquantified.

## Exact files implicated for a future change

No fixes were made. Based on verified code paths, the first files to consider are:

1. [`scripts/train_hybrid_v2.py`](../scripts/train_hybrid_v2.py) — use a single explicit domain-separated fold for every model, keep AE fitting within the training side, and evaluate all model decisions on the same untouched validation rows.
2. [`backend/urlnet/dataset.py`](../backend/urlnet/dataset.py) and [`backend/urlnet/train.py`](../backend/urlnet/train.py) — align URLNet's split and URL representation with the shared evaluation plan; decide whether the currently unused class weights are intended.
3. [`backend/qr_analysis/url_classifier.py`](../backend/qr_analysis/url_classifier.py) — decide whether the AE should affect classification and make its influence consistent with the reported score, with validation-only evidence.
4. [`scripts/import_phreshphish.py`](../scripts/import_phreshphish.py) — preserve and verify upstream label values/types before changing any mapping; the current local data does not prove a mapping inversion.

No evidence currently points to a CatBoost feature-order/schema defect in [`backend/qr_analysis/url_features_v2.py`](../backend/qr_analysis/url_features_v2.py). Avoid changing model thresholds or the independent test set until a leakage-free, source-aware validation protocol is established.

## Safest improvement order

1. **Fix evaluation first:** create and persist a domain-grouped validation manifest from training data only; ensure neither URLNet nor AE has seen validation URLs/domains; report each source separately. Keep the independent test locked.
2. **Resolve data provenance and representation:** verify PhreshPhish's upstream numeric label semantics/types, then address verified label-provenance risks; make the `www` treatment at training and inference consistent without changing the independent test.
3. **Reassess the AE and ensemble on validation only:** compare probability-only and AE-gated decisions, report both probability and class decision, and change thresholds only after the clean validation results support it.
4. **Run one final independent-test evaluation only after decisions are frozen.** Do not use the test set for threshold selection or iteration.
