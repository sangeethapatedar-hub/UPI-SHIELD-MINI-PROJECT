
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from backend.urlnet.dataset import load_and_split_dataset
from backend.urlnet.model import URLNet


BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
PATIENCE = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = "models/urlnet"
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for chars, words, labels in loader:

            chars = chars.to(DEVICE)
            words = words.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(chars, words)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    metrics = {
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
        )
    }

    return metrics


def main():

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
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    # Labels: 0 = Legitimate, 1 = Phishing
    labels = train_dataset.labels
    class_counts = torch.bincount(labels, minlength=2).float()

    class_weights = class_counts.sum() / (
        2 * class_counts
    )

    class_weights = class_weights.to(DEVICE)

    print("\nClass counts:")
    print("Legitimate:", int(class_counts[0]))
    print("Phishing:", int(class_counts[1]))

    model = URLNet(
        char_vocab_size=len(processor.char_vocab),
        word_vocab_size=len(processor.word_vocab)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1
    patience_counter = 0

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0

        for chars, words, labels in train_loader:

            chars = chars.to(DEVICE)
            words = words.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(chars, words)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        val_metrics = evaluate(
            model, val_loader, criterion
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_metrics['loss']:.4f}")
        print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation Precision: {val_metrics['precision']:.4f}")
        print(f"Validation Recall: {val_metrics['recall']:.4f}")
        print(f"Validation F1: {val_metrics['f1']:.4f}")

        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]
            patience_counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "char_vocab_size": len(processor.char_vocab),
                "word_vocab_size": len(processor.word_vocab),
                "char_embedding_dim": 32,
                "word_embedding_dim": 64,
                "num_filters": 64,
                "num_classes": 2
            }, os.path.join(MODEL_DIR, "urlnet_best.pth"))

            processor.save(
                os.path.join(MODEL_DIR, "preprocessor.json")
            )

            print("Best model saved.")

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:
                print("\nEarly stopping triggered.")
                break

    print("\nTraining complete.")
    print("Best validation F1:", round(best_f1, 4))
    print("Test dataset has NOT been used for model selection.")


if __name__ == "__main__":
    main()
