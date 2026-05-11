"""Run inference using a trained NLP text classification model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from utils import clean_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a class label for input text.")
    parser.add_argument(
        "--model",
        default="outputs/nlp_text_classifier.joblib",
        help="Path to trained joblib model pipeline.",
    )
    parser.add_argument("--text", required=True, help="Input text to classify.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. Train the model first with src/train.py."
        )

    model = joblib.load(model_path)
    cleaned = clean_text(args.text)
    prediction = model.predict([cleaned])[0]

    print(f"Input text     : {args.text}")
    print(f"Predicted label: {prediction}")

    classifier = model.named_steps.get("classifier")
    if hasattr(classifier, "predict_proba"):
        probabilities = model.predict_proba([cleaned])[0]
        confidence = max(probabilities)
        print(f"Confidence     : {confidence:.4f}")


if __name__ == "__main__":
    main()
