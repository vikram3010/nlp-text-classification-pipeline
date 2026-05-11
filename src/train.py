"""Train an NLP text classification model using TF-IDF and Logistic Regression."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from utils import load_dataset, validate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a text classification pipeline.")
    parser.add_argument(
        "--data",
        default="data/sample_text_classification.csv",
        help="Path to CSV file containing text and label columns.",
    )
    parser.add_argument(
        "--output",
        default="outputs/nlp_text_classifier.joblib",
        help="Path where the trained model pipeline will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of data to reserve for testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.data)
    row_count, class_count = validate_dataset(df)

    print(f"Loaded {row_count} cleaned rows across {class_count} classes.")
    print("Class distribution:")
    print(df["label"].value_counts().to_string())

    x_train, x_test, y_train, y_test = train_test_split(
        df["text_clean"],
        df["label"],
        test_size=args.test_size,
        random_state=42,
        stratify=df["label"],
    )

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=5000,
                    stop_words="english",
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ]
    )

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
    recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
    f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

    print("\nEvaluation Metrics")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, predictions, zero_division=0))

    labels = sorted(np.unique(df["label"]))
    cm = confusion_matrix(y_test, predictions, labels=labels)
    print("Confusion Matrix")
    print(labels)
    print(cm)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    print(f"\nSaved trained model to: {output_path}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    cm_path = output_path.parent / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
