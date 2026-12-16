from pathlib import Path

import torch

from backend.urlnet.model import URLNet
from backend.urlnet.preprocessing import URLPreprocessor


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "urlnet" / "urlnet_best.pth"
DEFAULT_PREPROCESSOR_PATH = ROOT / "models" / "urlnet" / "preprocessor.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class URLNetPredictor:
    """Predict whether a URL is legitimate or phishing using trained URLNet."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        preprocessor_path: Path | str = DEFAULT_PREPROCESSOR_PATH,
    ):
        model_path = Path(model_path)
        preprocessor_path = Path(preprocessor_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"URLNet model not found: {model_path}")
        if not preprocessor_path.is_file():
            raise FileNotFoundError(
                f"URLNet preprocessor not found: {preprocessor_path}"
            )

        self.processor = URLPreprocessor.load(str(preprocessor_path))
        checkpoint = torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True,
        )

        self.model = URLNet(
            char_vocab_size=checkpoint["char_vocab_size"],
            word_vocab_size=checkpoint["word_vocab_size"],
            char_embedding_dim=checkpoint.get("char_embedding_dim", 32),
            word_embedding_dim=checkpoint.get("word_embedding_dim", 64),
            num_filters=checkpoint.get("num_filters", 64),
            num_classes=checkpoint.get("num_classes", 2),
        ).to(DEVICE)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict_proba(self, url: str) -> float:
        """Return raw phishing probability in [0.0, 1.0]."""
        chars, words = self.processor.transform([url])
        char_tensor = torch.tensor(chars, dtype=torch.long, device=DEVICE)
        word_tensor = torch.tensor(words, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            logits = self.model(char_tensor, word_tensor)
            probs = torch.softmax(logits, dim=1)
        return float(probs[0][1].item())

    def predict(self, url: str, threshold: float = 0.50) -> dict:
        phishing_prob = self.predict_proba(url)
        is_phishing = phishing_prob >= threshold
        return {
            "url": url,
            "classification": "PHISHING" if is_phishing else "LEGITIMATE",
            "phishing_probability": round(phishing_prob * 100, 2),
            "legitimate_probability": round((1.0 - phishing_prob) * 100, 2),
        }


_DEFAULT_PREDICTOR: URLNetPredictor | None = None


def predict_url(url: str, threshold: float = 0.50) -> dict:
    global _DEFAULT_PREDICTOR
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = URLNetPredictor()
    return _DEFAULT_PREDICTOR.predict(url, threshold=threshold)


if __name__ == "__main__":
    test_url = input("Enter URL to analyze with URLNet: ").strip()
    result = predict_url(test_url)
    print("\n========== URLNET ANALYSIS ==========")
    for key, value in result.items():
        print(f"{key}: {value}")
    print("=====================================")
