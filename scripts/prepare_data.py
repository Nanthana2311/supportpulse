import json
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
RANDOM_STATE = 42

OUTPUT_FOLDER = Path("data/processed")
SUMMARY_FILE = Path("docs/data_summary.json")

SELECTED_QUEUES = [
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
    "Human Resources",
    "General Inquiry",
]


def clean_text(value):
    """Clean one ticket subject or body."""

    if pd.isna(value):
        return ""

    text = str(value)

    # Convert escaped line breaks such as "\n" into spaces.
    text = text.replace("\\n", " ")
    text = text.replace("\\r", " ")
    text = text.replace("\\t", " ")

    # Remove unnecessary spaces.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def create_ticket_text(row):
    """Combine a ticket subject and body."""

    subject = row["subject_clean"]
    body = row["body_clean"]

    if subject:
        return f"Subject: {subject} Body: {body}"

    return f"Body: {body}"


def check_split_overlap(train_df, validation_df, test_df):
    """Confirm that the same ticket does not appear in multiple splits."""

    train_texts = set(train_df["text"])
    validation_texts = set(validation_df["text"])
    test_texts = set(test_df["text"])

    train_validation_overlap = len(train_texts.intersection(validation_texts))
    train_test_overlap = len(train_texts.intersection(test_texts))
    validation_test_overlap = len(
        validation_texts.intersection(test_texts)
    )

    return {
        "train_validation_overlap": train_validation_overlap,
        "train_test_overlap": train_test_overlap,
        "validation_test_overlap": validation_test_overlap,
    }


def main():
    print("Downloading the dataset...")
    dataset = load_dataset(DATASET_NAME, split="train")
    df = dataset.to_pandas()

    original_count = len(df)

    print(f"Original tickets: {original_count:,}")

    # Keep only English tickets.
    df = df[df["language"] == "en"].copy()
    english_count = len(df)

    print(f"English tickets: {english_count:,}")

    # Keep only the selected support categories.
    df = df[df["queue"].isin(SELECTED_QUEUES)].copy()
    selected_queue_count = len(df)

    print(
        "Tickets in selected support queues: "
        f"{selected_queue_count:,}"
    )

    # Clean subject and body.
    df["subject_clean"] = df["subject"].apply(clean_text)
    df["body_clean"] = df["body"].apply(clean_text)

    # Remove empty or extremely short ticket bodies.
    df = df[df["body_clean"].str.len() >= 20].copy()
    after_short_text_removal = len(df)

    print(
        "Tickets after removing empty or short bodies: "
        f"{after_short_text_removal:,}"
    )
    # Remove tickets with duplicate bodies before creating the splits.
    # This prevents the same message with a different subject from
    # appearing in both training and evaluation datasets.
    before_body_duplicates = len(df)
    df = df.drop_duplicates(
        subset=["body_clean"],
        keep="first",
    ).copy()
    body_duplicates_removed = before_body_duplicates - len(df)

    print(
        "Duplicate ticket bodies removed: "
        f"{body_duplicates_removed:,}"
    )

    # Combine subject and body.
    df["text"] = df.apply(create_ticket_text, axis=1)

    # Remove any remaining tickets with identical combined text.
    before_text_duplicates = len(df)
    df = df.drop_duplicates(
        subset=["text"],
        keep="first",
    ).copy()
    text_duplicates_removed = before_text_duplicates - len(df)

    total_duplicates_removed = (
        body_duplicates_removed + text_duplicates_removed
    )

    print(
        "Additional duplicate ticket texts removed: "
        f"{text_duplicates_removed:,}"
    )
    print(
        "Total duplicates removed: "
        f"{total_duplicates_removed:,}"
    )

    # Keep only columns needed for modelling and evaluation.
    model_df = df[
        [
            "text",
            "queue",
            "priority",
            "type",
            "answer",
            "language",
        ]
    ].copy()

    # First split: 70% training and 30% temporary data.
    train_df, temporary_df = train_test_split(
        model_df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=model_df["queue"],
    )

    # Second split: divide temporary data equally.
    # Final result: 70% train, 15% validation, 15% test.
    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temporary_df["queue"],
    )

    overlap_results = check_split_overlap(
        train_df,
        validation_df,
        test_df,
    )

    if any(overlap_results.values()):
        raise ValueError(
            f"Data leakage detected between splits: {overlap_results}"
        )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        OUTPUT_FOLDER / "train.csv",
        index=False,
    )
    validation_df.to_csv(
        OUTPUT_FOLDER / "validation.csv",
        index=False,
    )
    test_df.to_csv(
        OUTPUT_FOLDER / "test.csv",
        index=False,
    )

    summary = {
        "dataset": DATASET_NAME,
        "random_state": RANDOM_STATE,
        "original_tickets": original_count,
        "english_tickets": english_count,
        "tickets_in_selected_queues": selected_queue_count,
        "duplicate_bodies_removed": body_duplicates_removed,
        "duplicate_texts_removed": text_duplicates_removed,
        "total_duplicates_removed": total_duplicates_removed,
        "final_usable_tickets": len(model_df),
        "train_tickets": len(train_df),
        "validation_tickets": len(validation_df),
        "test_tickets": len(test_df),
        "selected_queues": SELECTED_QUEUES,
        "queue_counts": {
            str(label): int(count)
            for label, count in model_df["queue"]
            .value_counts()
            .items()
        },
        "priority_counts": {
            str(label): int(count)
            for label, count in model_df["priority"]
            .value_counts()
            .items()
        },
        "split_overlap": overlap_results,
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("FINAL QUEUE COUNTS")
    print("=" * 60)
    print(model_df["queue"].value_counts().to_string())

    print("\n" + "=" * 60)
    print("FINAL PRIORITY COUNTS")
    print("=" * 60)
    print(model_df["priority"].value_counts().to_string())

    print("\n" + "=" * 60)
    print("DATA SPLITS")
    print("=" * 60)
    print(f"Training tickets: {len(train_df):,}")
    print(f"Validation tickets: {len(validation_df):,}")
    print(f"Test tickets: {len(test_df):,}")

    print("\n" + "=" * 60)
    print("DATA LEAKAGE CHECK")
    print("=" * 60)
    print(
        "Train-validation overlap: "
        f"{overlap_results['train_validation_overlap']}"
    )
    print(
        "Train-test overlap: "
        f"{overlap_results['train_test_overlap']}"
    )
    print(
        "Validation-test overlap: "
        f"{overlap_results['validation_test_overlap']}"
    )

    print("\n" + "=" * 60)
    print("PREPARATION COMPLETED")
    print("=" * 60)
    print(f"Processed datasets saved in: {OUTPUT_FOLDER}")
    print(f"Data summary saved to: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()