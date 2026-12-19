
from pathlib import Path
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from backend.urlnet.dataset import URLDataset, TEST_DATASET_PATH
from backend.urlnet.predict import URLNetPredictor


def main():
    print("Loading existing URLNet model and preprocessor...")

    predictor = URLNetPredictor()
    device = next(predictor.model.parameters()).device

    print("Loading independent test dataset...")

    test_df = pd.read_csv(
        TEST_DATASET_PATH,
        dtype=str,
        keep_default_na=False,
    )

    test_df["label"] = test_df["label"].astype(int)

    # IMPORTANT: Use the exact preprocessor saved with this model.
    processor = predictor.processor

    chars, words = processor.transform(
        test_df["url"].tolist()
    )

    # Original CSV: 0 = Phishing, 1 = Legitimate
    # URLNet: 0 = Legitimate, 1 = Phishing
    labels = (test_df["label"] == 0).astype(int).tolist()

    test_dataset = URLDataset(chars, words, labels)

    loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    print("Saved character vocabulary:", len(processor.char_vocab))
    print("Saved word vocabulary:", len(processor.word_vocab))
    print("Test records:", len(test_dataset))

    all_labels = []
    all_probs = []

    predictor.model.eval()

    print("\nEvaluating existing URLNet...")

    with torch.no_grad():
        for char_batch, word_batch, label_batch in loader:
            char_batch = char_batch.to(device)
            word_batch = word_batch.to(device)

            logits = predictor.model(char_batch, word_batch)

            probabilities = torch.softmax(
                logits, dim=1
            )[:, 1]

            all_labels.extend(label_batch.tolist())
            all_probs.extend(probabilities.cpu().tolist())

    threshold = 0.50

    predictions = [
        int(prob >= threshold)
        for prob in all_probs
    ]

    tn, fp, fn, tp = confusion_matrix(
        all_labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    results = {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(all_labels, predictions)
        ),
        "precision": float(
            precision_score(
                all_labels, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                all_labels, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                all_labels, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(all_labels, all_probs)
        ),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "false_negative_rate": float(
            fn / (fn + tp) if (fn + tp) else 0
        ),
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)],
        ],
    }

    output_path = Path(
        "models/urlnet/experiments/baseline_metrics.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print("\n========== URLNET BASELINE ==========")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
