#!/usr/bin/env python3
"""Export Amazon Grocery item text using the IDs in the processed ReChorus splits."""

import argparse
import ast
import csv
import gzip
import json
from pathlib import Path

import pandas as pd

DATASET = "Grocery_and_Gourmet_Food"
COLUMNS = ["user_id", "item_id", "time"]


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # The original Amazon metadata uses Python dict literals, not always JSON.
                    yield ast.literal_eval(line)


def remap_reviews(path):
    reviews = pd.DataFrame.from_records(
        ((record["reviewerID"], record["asin"], record["unixReviewTime"]) for record in records(path)),
        columns=COLUMNS,
    )
    reviews = reviews.drop_duplicates(COLUMNS).sort_values(["time", "user_id"], kind="mergesort")
    reviews = reviews.reset_index(drop=True)
    users = {user: i for i, user in enumerate(sorted(reviews["user_id"].unique()), 1)}
    items = {asin: i for i, asin in enumerate(sorted(reviews["item_id"].unique()), 1)}
    reviews["user_id"] = reviews["user_id"].map(users)
    reviews["item_id"] = reviews["item_id"].map(items)
    return reviews, items


def verify_mapping(data_dir, reviews, item_count):
    meta = pd.read_csv(data_dir / "item_meta.csv", sep="\t", usecols=["item_id"])
    assert item_count > 0 and sorted(meta["item_id"]) == list(range(1, item_count + 1)), (
        f"item_meta.csv IDs do not match the {item_count:,} distinct review ASINs"
    )

    # Keep each user's first row; the last and penultimate remaining rows are test and dev.
    users = reviews.groupby("user_id", sort=False)
    first = users.cumcount().eq(0)
    from_end = users.cumcount(ascending=False)
    dev = ~first & from_end.eq(1)
    test = ~first & from_end.eq(0)
    max_item_id = 0
    for split, mask in (("train", ~(dev | test)), ("dev", dev), ("test", test)):
        name = f"{split}.csv"
        actual = pd.read_csv(
            data_dir / name, sep="\t", usecols=COLUMNS, dtype=dict.fromkeys(COLUMNS, "int64"),
        )[COLUMNS]
        expected = reviews.loc[mask, COLUMNS].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected, obj=name)
        if not actual.empty:
            max_item_id = max(max_item_id, actual["item_id"].max())
    assert max_item_id == item_count, f"Max interaction item_id {max_item_id} != {item_count:,} distinct ASINs"


def clean(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def category_text(value):
    if not isinstance(value, (list, tuple)):
        return clean(value)
    paths = (
        " > ".join(filter(None, map(clean, path))) if isinstance(path, (list, tuple)) else clean(path)
        for path in value
    )
    return " | ".join(filter(None, paths))


def product_text(record, asin):
    description = record.get("description")
    if isinstance(description, (list, tuple)):
        description = " ".join(filter(None, map(clean, description)))
    fields = (
        ("Title", clean(record.get("title"))),
        ("Brand", clean(record.get("brand"))),
        ("Categories", category_text(record.get("categories"))),
        ("Description", clean(description)[:400].rstrip()),
    )
    return ". ".join(f"{name}: {value}" for name, value in fields if value) or f"ASIN: {asin}"


def extract(raw_dir, data_dir):
    reviews, item_ids = remap_reviews(raw_dir / f"reviews_{DATASET}_5.json.gz")
    verify_mapping(data_dir, reviews, len(item_ids))
    texts = {}
    for record in records(raw_dir / f"meta_{DATASET}.json.gz"):
        asin = record.get("asin")
        if asin in item_ids and asin not in texts:
            texts[asin] = product_text(record, asin)

    output = data_dir / "item_text.tsv"
    with output.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
        writer.writerow(["item_id", "text"])
        for asin, item_id in item_ids.items():
            writer.writerow([item_id, texts.get(asin) or f"ASIN: {asin}"])
    print(f"Verified {len(reviews):,} interactions across train/dev/test and {len(item_ids):,} item IDs")
    print(f"Wrote {len(item_ids):,} texts to {output} ({len(item_ids) - len(texts):,} without metadata)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_dir", type=Path, required=True, help="Directory containing the Amazon reviews and metadata .json.gz files")
    parser.add_argument("--data_dir", type=Path, default=Path("data") / DATASET)
    args = parser.parse_args()
    extract(args.raw_dir, args.data_dir)


if __name__ == "__main__":
    main()
