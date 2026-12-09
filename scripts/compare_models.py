import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


DATA_FOLDER = Path("data/processed")
MODEL_FOLDER = Path("models")
RESULTS_FILE = Path("docs/model_comparison.json")
RANDOM_STATE = 42
TARGETS = ["queue", "priority"]

SAMPLE_TICKET = (
    "Subject: Charged twice for my subscription "
    "Body: I was charged twice for my monthly subscription this week. "
    "Please refund the extra payment as soon as possible."
)


def word_features():
    """Words and two-word phrases."""

    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )


def char_features():
    """Groups of 3 to 5 characters inside words."""

    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=100000,
        sublinear_tf=True,
    )


def word_and_char_features():
    """Use word features and character features together."""

    return FeatureUnion(
        [
            ("word", word_features()),
            ("char", char_features()),
        ]
    )


def logistic_regression():
    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def linear_svm():
    return LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def build_candidates():
    """Create the four models we want to compare."""

    return {
        "word_tfidf_logistic_regression": Pipeline(
            [
                ("features", word_features()),
                ("classifier", logistic_regression()),
            ]
        ),
        "word_tfidf_linear_svm": Pipeline(
            [
                ("features", word_features()),
                ("classifier", linear_svm()),
            ]
        ),
        "word_char_tfidf_logistic_regression": Pipeline(
            [
                ("features", word_and_char_features()),
                ("classifier", logistic_regression()),
            ]
        ),
        "word_char_tfidf_linear_svm": Pipeline(
            [
                ("features", word_and_char_features()),
                ("classifier", linear_svm()),
            ]
        ),
    }


def main():
    print("Loading the prepared datasets...")
    train_df = pd.read_csv(DATA_FOLDER / "train.csv")
    validation_df = pd.read_csv(DATA_FOLDER / "validation.csv")

    print(f"Training tickets: {len(train_df):,}")
    print(f"Validation tickets: {len(validation_df):,}")

    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "evaluated_on": "validation",
        "selection_metric": "macro_f1",
        "train_tickets": len(train_df),
        "validation_tickets": len(validation_df),
        "targets": {},
    }

    best_models = {}

    for target in TARGETS:
        print("\n" + "=" * 60)
        print(f"TARGET: {target.upper()}")
        print("=" * 60)

        target_results = {}
        best_name = None
        best_score = -1.0
        best_model = None
        best_predictions = None

        for model_name, model in build_candidates().items():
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

            target_results[model_name] = {
                "accuracy": round(float(accuracy), 4),
                "macro_f1": round(float(macro_f1), 4),
            }

            if macro_f1 > best_score:
                best_name = model_name
                best_score = macro_f1
                best_model = model
                best_predictions = predictions

        print("\n" + "-" * 60)
        print(f"COMPARISON FOR {target.upper()}")
        print("-" * 60)

        for model_name, scores in target_results.items():
            print(
                f"{model_name:<40} "
                f"accuracy {scores['accuracy']:.4f}   "
                f"macro-F1 {scores['macro_f1']:.4f}"
            )

        print(f"\nBest model for {target}: {best_name}")
        print("\nPer-class results for the best model:")
        print(
            classification_report(
                validation_df[target],
                best_predictions,
                zero_division=0,
            )
        )

        model_file = MODEL_FOLDER / f"{target}_model.joblib"
        joblib.dump(best_model, model_file)
        print(f"Saved best {target} model to: {model_file}")

        best_models[target] = best_model

        results["targets"][target] = {
            "best_model": best_name,
            "best_macro_f1": round(float(best_score), 4),
            "models": target_results,
        }

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 60)
    print("SAMPLE PREDICTION")
    print("=" * 60)
    print(f"Ticket: {SAMPLE_TICKET}")

    for target in TARGETS:
        prediction = best_models[target].predict([SAMPLE_TICKET])[0]
        print(f"Predicted {target}: {prediction}")

    print("\n" + "=" * 60)
    print("MODEL COMPARISON COMPLETED")
    print("=" * 60)
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()