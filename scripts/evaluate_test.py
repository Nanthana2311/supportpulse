import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


TEST_FILE = Path("data/processed/test.csv")
MODEL_FOLDER = Path("models")
DOCS_FOLDER = Path("docs")
RESULTS_FILE = DOCS_FOLDER / "test_results.json"
TARGETS = ["queue", "priority"]
LATENCY_SAMPLE_SIZE = 200


def evaluate_target(model, test_df, target):
    """Score one saved model on the untouched test set."""

    y_true = test_df[target]
    y_pred = model.predict(test_df["text"])

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print("\nPer-class results:")
    print(classification_report(y_true, y_pred, zero_division=0))

    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )

    labels = sorted(y_true.unique())
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)
    matrix_file = DOCS_FOLDER / f"{target}_confusion_matrix.csv"
    matrix_df.to_csv(matrix_file)
    print(f"Confusion matrix saved to: {matrix_file}")

    per_class = {
        label: {
            "precision": round(report[label]["precision"], 4),
            "recall": round(report[label]["recall"], 4),
            "f1": round(report[label]["f1-score"], 4),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }

    return {
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
    }


def measure_latency(models, texts):
    """Time queue + priority prediction for one ticket at a time."""

    timings = []

    for text in texts:
        start = time.perf_counter()
        for model in models:
            model.predict([text])
        timings.append((time.perf_counter() - start) * 1000)

    return {
        "tickets_timed": len(timings),
        "median_ms": round(float(np.median(timings)), 2),
        "p95_ms": round(float(np.percentile(timings, 95)), 2),
    }


def main():
    print("Loading the untouched test set...")
    test_df = pd.read_csv(TEST_FILE)
    print(f"Test tickets: {len(test_df):,}")

    results = {
        "evaluated_on": "test",
        "test_tickets": len(test_df),
        "model_type": "word_char_tfidf_linear_svm",
        "targets": {},
    }

    loaded_models = {}

    for target in TARGETS:
        print("\n" + "=" * 60)
        print(f"TARGET: {target.upper()}")
        print("=" * 60)

        model = joblib.load(MODEL_FOLDER / f"{target}_model.joblib")
        loaded_models[target] = model
        results["targets"][target] = evaluate_target(model, test_df, target)

    high_recall = results["targets"]["priority"]["per_class"]["high"]["recall"]

    print("\n" + "=" * 60)
    print("HIGH-PRIORITY RECALL")
    print("=" * 60)
    print(f"Share of truly high-priority tickets caught: {high_recall:.1%}")

    print("\n" + "=" * 60)
    print("MODEL LATENCY (queue + priority, one ticket at a time)")
    print("=" * 60)

    sample_texts = test_df["text"].head(LATENCY_SAMPLE_SIZE).tolist()
    latency = measure_latency(list(loaded_models.values()), sample_texts)
    results["model_latency"] = latency

    print(f"Tickets timed: {latency['tickets_timed']}")
    print(f"Median: {latency['median_ms']} ms")
    print(f"P95: {latency['p95_ms']} ms")

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 60)
    print("TEST EVALUATION COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()