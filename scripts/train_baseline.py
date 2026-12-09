import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline


DATA_FOLDER = Path("data/processed")
RESULTS_FILE = Path("docs/baseline_results.json")
RANDOM_STATE = 42
TARGETS = ["queue", "priority"]


def get_body(text):
    """Return only the body part of a combined ticket text."""

    return str(text).split("Body: ", 1)[-1]


def build_models():
    """Create the two models we want to compare."""

    majority_model = DummyClassifier(strategy="most_frequent")

    tfidf_model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return {
        "majority_class": majority_model,
        "tfidf_logistic_regression": tfidf_model,
    }


def main():
    print("Loading the prepared datasets...")
    train_df = pd.read_csv(DATA_FOLDER / "train.csv")
    validation_df = pd.read_csv(DATA_FOLDER / "validation.csv")

    print(f"Training tickets: {len(train_df):,}")
    print(f"Validation tickets: {len(validation_df):,}")

    # Check whether validation ticket bodies also appear in training.
    train_bodies = set(train_df["text"].apply(get_body))
    validation_bodies = validation_df["text"].apply(get_body)
    repeated_bodies = int(validation_bodies.isin(train_bodies).sum())
    repeated_share = repeated_bodies / len(validation_df)

    print("\n" + "=" * 60)
    print("REPEATED BODY CHECK")
    print("=" * 60)
    print(
        "Validation tickets whose body also appears in training: "
        f"{repeated_bodies:,} ({repeated_share:.1%})"
    )

    results = {
        "evaluated_on": "validation",
        "train_tickets": len(train_df),
        "validation_tickets": len(validation_df),
        "validation_bodies_repeated_in_train": repeated_bodies,
        "targets": {},
    }

    for target in TARGETS:
        print("\n" + "=" * 60)
        print(f"TARGET: {target.upper()}")
        print("=" * 60)

        results["targets"][target] = {}

        for model_name, model in build_models().items():
            print(f"\nTraining {model_name}...")
            model.fit(train_df["text"], train_df[target])
            predictions = model.predict(validation_df["text"])

            accuracy = accuracy_score(validation_df[target], predictions)
            macro_f1 = f1_score(
                validation_df[target],
                predictions,
                average="macro",
                zero_division=0,
            )

            print(f"Accuracy: {accuracy:.4f}")
            print(f"Macro-F1: {macro_f1:.4f}")

            results["targets"][target][model_name] = {
                "accuracy": round(float(accuracy), 4),
                "macro_f1": round(float(macro_f1), 4),
            }

            if model_name == "tfidf_logistic_regression":
                print("\nPer-class results:")
                print(
                    classification_report(
                        validation_df[target],
                        predictions,
                        zero_division=0,
                    )
                )

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("=" * 60)
    print("BASELINE COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()