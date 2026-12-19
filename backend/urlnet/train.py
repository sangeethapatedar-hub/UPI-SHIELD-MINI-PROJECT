import os

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from backend.urlnet.dataset import load_and_split_dataset
from backend.urlnet.model import URLNet


BATCH_SIZE = 256
EPOCHS = 12
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
PATIENCE = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = "models/urlnet"
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for chars, words, labels in loader:
            chars = chars.to(DEVICE)
            words = words.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(chars, words)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            predictions = (probs >= 0.5).long()

            all_probs.extend(probs.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "precision": precision_score(
            all_labels, all_predictions, pos_label=1, zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions, pos_label=1, zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions, pos_label=1, zero_division=0
        ),
        "roc_auc": roc_auc_score(all_labels, all_probs),
    }


def main():
    torch.manual_seed(42)
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading dataset...")
    train_dataset, val_dataset, test_dataset, processor = (
        load_and_split_dataset()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    labels = train_dataset.labels
    class_counts = torch.bincount(labels, minlength=2).float()
    class_weights = (class_counts.sum() / (2 * class_counts)).to(DEVICE)

    print("\nClass counts (0=Legitimate, 1=Phishing):")
    print("Legitimate:", int(class_counts[0]))
    print("Phishing:", int(class_counts[1]))

    model = URLNet(
        char_vocab_size=len(processor.char_vocab),
        word_vocab_size=len(processor.word_vocab),
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_accuracy = -1.0
    best_auc = -1.0
    patience_counter = 0
    best_model_path = os.path.join(MODEL_DIR, "urlnet_best.pth")
    preprocessor_path = os.path.join(MODEL_DIR, "preprocessor.json")

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for chars, words, batch_labels in train_loader:
            chars = chars.to(DEVICE)
            words = words.to(DEVICE)
            batch_labels = batch_labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(chars, words)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, criterion)

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_metrics['loss']:.4f}")
        print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation Precision: {val_metrics['precision']:.4f}")
        print(f"Validation Recall: {val_metrics['recall']:.4f}")
        print(f"Validation F1: {val_metrics['f1']:.4f}")
        print(f"Validation ROC-AUC: {val_metrics['roc_auc']:.4f}")

        validation_key = (
            val_metrics["accuracy"],
            val_metrics["roc_auc"],
        )
        best_key = (best_accuracy, best_auc)
        if validation_key > best_key:
            best_accuracy = val_metrics["accuracy"]
            best_auc = val_metrics["roc_auc"]
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "char_vocab_size": len(processor.char_vocab),
                    "word_vocab_size": len(processor.word_vocab),
                    "char_embedding_dim": 32,
                    "word_embedding_dim": 64,
                    "num_filters": 64,
                    "num_classes": 2,
                },
                best_model_path,
            )
            processor.save(preprocessor_path)
            print("Best model saved.")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("\nEarly stopping triggered.")
                break

    # Final single evaluation on the untouched independent test set
    checkpoint = torch.load(
        best_model_path, map_location=DEVICE, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion)

    print("\nTraining complete.")
    print("Best validation accuracy:", round(best_accuracy, 4))
    print("Best validation ROC-AUC:", round(best_auc, 4))
    print("Independent test metrics:", {k: round(v, 4) for k, v in test_metrics.items()})


if __name__ == "__main__":
    main()
