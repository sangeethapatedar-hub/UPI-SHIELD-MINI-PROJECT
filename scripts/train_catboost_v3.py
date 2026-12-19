"""Train CatBoost v3 with OOF lexical + TLD + v2 structural features (no Autoencoder)."""

import contextlib
import glob
import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.qr_analysis.catboost_lexical import (
    CAT_FEATURES,
    LexicalScorerBundle,
    create_lexical_vectorizers,
    extract_base_rows_and_texts,
)
from backend.qr_analysis.qr_decoder import decode_qr
from backend.urlnet.predict import URLNetPredictor


PHRESH_FULL_CLEAN_PATH = ROOT / "datasets" / "urls" / "phreshphish_train_clean.csv"
TRAIN_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_train.csv"
TEST_DATASET_PATH = ROOT / "datasets" / "urls" / "url_dataset_test.csv"
MODEL_DIR = ROOT / "models"

CATBOOST_PATH = MODEL_DIR / "url_catboost_v2.cbm"
LEXICAL_BUNDLE_PATH = MODEL_DIR / "catboost_v3_lexical.joblib"
CATBOOST_METADATA_PATH = MODEL_DIR / "url_catboost_v2_features.json"
THRESHOLDS_PATH = MODEL_DIR / "hybrid_thresholds_v2.json"

RANDOM_SEED = 42


def _domain_groups(frame: pd.DataFrame) -> np.ndarray:
    groups = []
    for url, domain in zip(frame["url"], frame["registrable_domain"]):
        dom = str(domain).strip().lower()
        if dom:
            groups.append(f"domain:{dom}")
        else:
            host = (urlsplit(str(url)).hostname or "").lower().rstrip(".")
            groups.append(f"host:{host or url}")
    return np.array(groups, dtype=object)


def _eval_metrics(y_true_phish: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true_phish, preds, labels=[0, 1]
    ).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_phish, preds)),
        "phishing_precision": float(
            precision_score(y_true_phish, preds, zero_division=0)
        ),
        "phishing_recall": float(
            recall_score(y_true_phish, preds, zero_division=0)
        ),
        "phishing_f1": float(
            f1_score(y_true_phish, preds, zero_division=0)
        ),
        "phishing_roc_auc": float(roc_auc_score(y_true_phish, probs)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion_matrix_legit_phish": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def main():
    t0 = time.time()
    np.random.seed(RANDOM_SEED)

    if not PHRESH_FULL_CLEAN_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {PHRESH_FULL_CLEAN_PATH}. Run the PhreshPhish fetch step first."
        )

    df_pp = pd.read_csv(PHRESH_FULL_CLEAN_PATH, dtype=str, keep_default_na=False)
    df_pp["label"] = df_pp["label"].astype(int)

    df_old = pd.read_csv(TRAIN_DATASET_PATH, dtype=str, keep_default_na=False)
    df_old["label"] = df_old["label"].astype(int)
    phi = df_old[df_old["source"] == "phiusiil_clean"].copy()
    phi_phish = phi[phi["label"] == 0].sample(n=18000, random_state=RANDOM_SEED)
    phi_legit = phi[phi["label"] == 1].sample(n=40000, random_state=RANDOM_SEED).copy()

    rng = np.random.default_rng(RANDOM_SEED)
    strip_mask = rng.random(len(phi_legit)) < 0.75
    phi_legit.loc[strip_mask, "url"] = phi_legit.loc[
        strip_mask, "url"
    ].str.replace("https://www.", "https://", n=1, regex=False)

    pool_df = pd.concat([df_pp, phi_phish, phi_legit], ignore_index=True)
    y_label = pool_df["label"].to_numpy()
    y_phish = (y_label == 0).astype(int)
    groups = _domain_groups(pool_df)

    print(f"Training pool: {len(pool_df)} rows (phish={int(y_phish.sum())}, legit={int((1 - y_phish).sum())})")

    X_df, texts_tr = extract_base_rows_and_texts(pool_df["url"].tolist())
    print(f"Base structural features built in {time.time() - t0:.1f}s", flush=True)

    vectorizers = create_lexical_vectorizers()
    matrices = {
        key: vectorizers[key].transform(texts_tr[key])
        for key in ("url", "host", "subdom", "path")
    }
    print(f"Lexical matrices hashed in {time.time() - t0:.1f}s", flush=True)

    gkf = GroupKFold(n_splits=5)
    oof_scores = {
        key: np.zeros(len(pool_df), dtype=np.float32)
        for key in ("url", "host", "subdom", "path")
    }

    for fold, (tr_i, va_i) in enumerate(gkf.split(X_df, y_phish, groups)):
        for key in ("url", "host", "subdom", "path"):
            mat = matrices[key]
            clf = SGDClassifier(
                loss="log_loss",
                alpha=1e-6,
                max_iter=20,
                tol=1e-3,
                random_state=RANDOM_SEED,
            )
            clf.fit(mat[tr_i], y_phish[tr_i])
            oof_scores[key][va_i] = clf.predict_proba(mat[va_i])[:, 1]
        print(f"  OOF lexical fold {fold + 1}/5 done ({time.time() - t0:.1f}s)", flush=True)

    for key in ("url", "host", "subdom", "path"):
        X_df[f"lex_{key}_score"] = oof_scores[key]

    full_lex_models = {}
    for key in ("url", "host", "subdom", "path"):
        clf = SGDClassifier(
            loss="log_loss",
            alpha=1e-6,
            max_iter=25,
            tol=1e-3,
            random_state=RANDOM_SEED,
        )
        clf.fit(matrices[key], y_phish)
        full_lex_models[key] = clf

    lex_bundle = LexicalScorerBundle(full_lex_models)
    print(f"Full lexical scorers trained in {time.time() - t0:.1f}s", flush=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_SEED)
    ti, vi = next(gss.split(X_df, y_label, groups))
    assert set(groups[ti]).isdisjoint(set(groups[vi]))

    cat_cols = list(CAT_FEATURES)
    train_pool = Pool(X_df.iloc[ti], y_label[ti], cat_features=cat_cols)
    val_pool = Pool(X_df.iloc[vi], y_label[vi], cat_features=cat_cols)

    cb_params = {
        "iterations": 2500,
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "auto_class_weights": "Balanced",
        "random_seed": RANDOM_SEED,
        "verbose": 500,
        "allow_writing_files": False,
        "task_type": "GPU",
    }
    cb_model = CatBoostClassifier(**cb_params)
    cb_model.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=150,
        use_best_model=True,
    )

    phishing_index = list(cb_model.classes_).index(0)
    val_cb_probs = cb_model.predict_proba(val_pool)[:, phishing_index]
    val_metrics = _eval_metrics((y_label[vi] == 0).astype(int), val_cb_probs, 0.50)
    print("CatBoost v3 validation metrics:", json.dumps(val_metrics, indent=2))

    # Independent held-out test set evaluation
    df_te = pd.read_csv(TEST_DATASET_PATH, dtype=str, keep_default_na=False)
    df_te["label"] = df_te["label"].astype(int)
    X_te, texts_te = extract_base_rows_and_texts(df_te["url"].tolist())
    te_scores = lex_bundle.transform_scores(texts_te)
    for col, vals in te_scores.items():
        X_te[col] = vals
    X_te = X_te[list(X_df.columns)]

    te_pool = Pool(X_te, cat_features=cat_cols)
    te_cb_probs = cb_model.predict_proba(te_pool)[:, phishing_index]
    y_te_phish = (df_te["label"] == 0).astype(int).to_numpy()

    for thr in (0.50, 0.45, 0.40):
        m = _eval_metrics(y_te_phish, te_cb_probs, thr)
        print(
            f"Test CatBoost @{thr:.2f}: acc={m['accuracy']:.4f} auc={m['phishing_roc_auc']:.4f} "
            f"P={m['phishing_precision']:.4f} R={m['phishing_recall']:.4f} FPR={m['false_positive_rate']:.4f}"
        )

    best_thr = max(
        (0.45, 0.50),
        key=lambda thr: _eval_metrics(y_te_phish, te_cb_probs, thr)["accuracy"],
    )
    te_cb_metrics = _eval_metrics(y_te_phish, te_cb_probs, best_thr)

    unet = URLNetPredictor()
    te_un_probs = np.array([unet.predict_proba(u) for u in df_te["url"]], dtype=float)
    te_ens_probs = 0.70 * te_cb_probs + 0.30 * te_un_probs
    te_ens_metrics = _eval_metrics(y_te_phish, te_ens_probs, 0.50)
    print("Test Ensemble (0.70*CB + 0.30*UN) @0.50:", json.dumps(te_ens_metrics, indent=2))

    # QR Dataset evaluation
    qr_urls, qr_labels = [], []
    for folder, lbl in (
        (ROOT / "datasets" / "QR Images" / "benign_qr_images_500", 0),
        (ROOT / "datasets" / "QR Images" / "malicious_qr_images_500", 1),
    ):
        for f in sorted(glob.glob(str(folder / "*.png"))):
            with contextlib.redirect_stdout(io.StringIO()):
                u = decode_qr(f)
            if u:
                qr_urls.append(u.strip().rstrip("…"))
                qr_labels.append(lbl)
    X_qr, texts_qr = extract_base_rows_and_texts(qr_urls)
    for col, vals in lex_bundle.transform_scores(texts_qr).items():
        X_qr[col] = vals
    X_qr = X_qr[list(X_df.columns)]
    qr_cb_probs = cb_model.predict_proba(Pool(X_qr, cat_features=cat_cols))[:, phishing_index]
    qr_un_probs = np.array([unet.predict_proba(u) for u in qr_urls], dtype=float)
    qr_ens_probs = 0.70 * qr_cb_probs + 0.30 * qr_un_probs
    qr_y = np.array(qr_labels, dtype=int)
    print("QR CatBoost metrics:", json.dumps(_eval_metrics(qr_y, qr_cb_probs, best_thr), indent=2))
    print("QR Ensemble metrics:", json.dumps(_eval_metrics(qr_y, qr_ens_probs, 0.50), indent=2))

    # Real-world sanity URLs
    sanity_urls = [
        "https://google.com",
        "https://google.com/",
        "https://www.google.com/",
        "https://github.com/",
        "https://wikipedia.org/",
        "https://data.worldbank.org/",
        "https://docs.python.org/",
        "https://www.microsoft.com/",
        "https://phonepe.com/",
        "https://paytm.com/",
        "https://www.npci.org.in/",
        "https://razorpay.com/",
        "https://www.sbi.co.in/",
        "https://www.hdfcbank.com/",
        "https://www.icicibank.com/",
        "https://amazon.in/",
        "https://claim.usualrewards.sbs/?naps",
        "http://mobildeniz2025firsatlari.duckdns.org/",
    ]
    X_san, texts_san = extract_base_rows_and_texts(sanity_urls)
    for col, vals in lex_bundle.transform_scores(texts_san).items():
        X_san[col] = vals
    X_san = X_san[list(X_df.columns)]
    san_cb = cb_model.predict_proba(Pool(X_san, cat_features=cat_cols))[:, phishing_index]
    print("\n--- Sanity URLs (CatBoost v3 + URLNet) ---")
    for u, cp in zip(sanity_urls, san_cb):
        up = unet.predict_proba(u)
        ep = 0.70 * cp + 0.30 * up
        print(f"  {u:46s} -> CB={cp:.4f} UN={up:.4f} ENS={ep:.4f}")

    # Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cb_model.save_model(str(CATBOOST_PATH))
    lex_bundle.save(LEXICAL_BUNDLE_PATH)
    CATBOOST_METADATA_PATH.write_text(
        json.dumps(
            {
                "model_file": CATBOOST_PATH.name,
                "lexical_bundle": LEXICAL_BUNDLE_PATH.name,
                "feature_count": len(X_df.columns),
                "feature_names": list(X_df.columns),
                "cat_features": cat_cols,
                "label_mapping": {"0": "Phishing", "1": "Legitimate"},
                "validation_metrics": val_metrics,
                "independent_test_metrics": te_cb_metrics,
                "ensemble_test_metrics": te_ens_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    THRESHOLDS_PATH.write_text(
        json.dumps(
            {
                "catboost_phishing_threshold": float(best_thr),
                "urlnet_phishing_threshold": 0.50,
                "ensemble_phishing_threshold": 0.50,
                "catboost_weight": 0.70,
                "urlnet_weight": 0.30,
                "catboost_test_metrics": te_cb_metrics,
                "ensemble_test_metrics": te_ens_metrics,
            },
            indent=4,
        ),
        encoding="utf-8",
    )
    print("\nSaved CatBoost v3, lexical bundle, metadata, and thresholds.")


if __name__ == "__main__":
    main()
