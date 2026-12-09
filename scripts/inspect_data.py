from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
OUTPUT_FOLDER = Path("data")
OUTPUT_FILE = OUTPUT_FOLDER / "sample_tickets.csv"


def main():
    print("Downloading the customer-support dataset...")
    dataset = load_dataset(DATASET_NAME, split="train")

    print("Converting the dataset into a table...")
    df = dataset.to_pandas()

    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)

    print(f"Number of tickets: {len(df):,}")
    print(f"Number of columns: {len(df.columns)}")

    print("\nColumn names:")
    for number, column in enumerate(df.columns, start=1):
        print(f"{number}. {column}")

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing_values = df.isnull().sum()
    print(missing_values.to_string())

    columns_to_check = [
        "language",
        "queue",
        "priority",
        "type",
    ]

    for column in columns_to_check:
        if column in df.columns:
            print("\n" + "=" * 60)
            print(f"{column.upper()} COUNTS")
            print("=" * 60)
            print(df[column].value_counts(dropna=False).to_string())

    text_columns = [
        column
        for column in ["subject", "body"]
        if column in df.columns
    ]

    if text_columns:
        duplicate_count = df.duplicated(subset=text_columns).sum()

        print("\n" + "=" * 60)
        print("DUPLICATE CHECK")
        print("=" * 60)
        print(f"Exact duplicate tickets: {duplicate_count:,}")

    print("\n" + "=" * 60)
    print("FIRST THREE TICKETS")
    print("=" * 60)

    display_columns = [
        column
        for column in [
            "subject",
            "body",
            "queue",
            "priority",
            "language",
        ]
        if column in df.columns
    ]

    for index, row in df[display_columns].head(3).iterrows():
        print(f"\nTicket {index + 1}")

        for column in display_columns:
            value = str(row[column])
            shortened_value = value[:300]
            print(f"{column}: {shortened_value}")

    OUTPUT_FOLDER.mkdir(exist_ok=True)
    df.head(100).to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETED")
    print("=" * 60)
    print(f"A sample of 100 tickets was saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()