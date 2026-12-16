#!/usr/bin/env python3
"""Reproduce the MovieLens-1M notebook's Top-K dataset and export movie text."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

NEG_ITEMS = 99
COLUMNS = ["user_id", "item_id", "time", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]


def read_inputs(ratings_file, movies_file):
    ratings = pd.read_csv(
        ratings_file, sep="::", engine="python",
        names=["original_user_id", "original_item_id", "rating", "time"],
        dtype={"original_user_id": str, "original_item_id": str, "time": float},
    )
    movies = pd.read_csv(
        movies_file, sep="::", engine="python", encoding="latin-1", keep_default_na=False,
        names=["original_item_id", "title", "genres"], dtype={"original_item_id": str},
    )
    return ratings, movies


def load_raw(raw_dir):
    for directory in (raw_dir / "ml-1m", raw_dir):
        ratings, movies = directory / "ratings.dat", directory / "movies.dat"
        if ratings.is_file() and movies.is_file():
            return read_inputs(ratings, movies)
    with ZipFile(raw_dir / "ml-1m.zip") as archive:
        prefix = "ml-1m/" if "ml-1m/ratings.dat" in archive.namelist() else ""
        with archive.open(prefix + "ratings.dat") as ratings, archive.open(prefix + "movies.dat") as movies:
            return read_inputs(ratings, movies)


def get_time_range(hour):
    if 5 <= hour <= 8:
        return 0
    if 8 < hour < 11:
        return 1
    if 11 <= hour <= 12:
        return 2
    if 12 < hour <= 15:
        return 3
    if 15 < hour <= 17:
        return 4
    if 18 <= hour <= 19:
        return 5
    if 19 < hour <= 21:
        return 6
    if hour > 21:
        return 7
    return 8


def filter_and_add_context(ratings):
    ratings["label"] = ratings.pop("rating").ge(4)
    positive = ratings.loc[ratings["label"]]
    user_counts = positive["original_user_id"].value_counts()
    item_counts = positive["original_item_id"].value_counts()
    # The notebook's loop stops after one pass: recomputed keys are subsets of the selected IDs.
    core = ratings.loc[
        ratings["original_user_id"].isin(user_counts.index[user_counts.ge(5)])
        & ratings["original_item_id"].isin(item_counts.index[item_counts.ge(5)])
    ].copy()
    if not core["label"].any():
        raise ValueError("No positive interactions after MovieLens 5-core filtering")

    # datetime.fromtimestamp uses the local timezone, as in the notebook.
    timestamp = pd.to_datetime(core["time"].map(datetime.fromtimestamp)).dt
    core["c_hour_c"] = timestamp.hour
    core["c_weekday_c"] = timestamp.weekday
    core["c_period_c"] = core["c_hour_c"].map(get_time_range)
    days = timestamp.normalize()
    core["c_day_f"] = (days - days.min()).dt.days
    print(f"5-core: {len(core):,}/{len(ratings):,} ratings; {core['label'].sum():,} positives")
    return core.loc[core["label"]]


def split_interactions(positives):
    max_day = positives["c_day_f"].max()
    split_time1, split_time2 = int(max_day * 0.8), int(max_day * 0.9)
    train = positives.loc[positives["c_day_f"].le(split_time1)].copy()
    if train.empty:
        raise ValueError("No positive interactions in the MovieLens training period")
    later = positives.loc[positives["c_day_f"].gt(split_time1)].sort_values("time")
    later = later.loc[
        later["original_user_id"].isin(train["original_user_id"].unique())
        & later["original_item_id"].isin(train["original_item_id"].unique())
    ]
    print(f"Split days: train <= {split_time1}; dev <= {split_time2}; last day = {max_day}")
    return train, later.loc[later["c_day_f"].le(split_time2)].copy(), later.loc[later["c_day_f"].gt(split_time2)].copy()


def generate_negative(data, all_items, clicked_items, seed):
    users = data["user_id"].unique()
    for user_id in users:
        available = len(all_items) - len(clicked_items[user_id])
        if available < NEG_ITEMS:
            raise ValueError(f"User {user_id} has {available} unclicked items; {NEG_ITEMS} are required")

    rng = np.random.RandomState(seed)
    negatives = rng.choice(all_items, (len(data), NEG_ITEMS))
    for row, user_id in zip(negatives, data["user_id"]):
        clicked = clicked_items[user_id]
        accepted = set()
        for col, item in enumerate(row):
            while item in clicked or item in accepted:
                item = rng.choice(all_items)
            row[col] = item
            accepted.add(item)
    return negatives.tolist()


def movie_outputs(movies, item_ids):
    # Only training items get a Top-K ID, even if other movies appear in the 5-core data.
    selected = movies.loc[movies["original_item_id"].isin(item_ids)].copy()
    selected["item_id"] = selected["original_item_id"].map(item_ids)
    text = selected.sort_values("item_id")
    assert text["item_id"].tolist() == list(range(1, len(item_ids) + 1)), (
        "movies.dat is missing or duplicating mapped item IDs"
    )
    item_text = pd.DataFrame({
        "item_id": text["item_id"],
        "text": "Title: " + text["title"] + ". Genres: " + text["genres"].str.replace("|", ", ", regex=False),
    })
    for field in ("genres", "title"):
        codes = {value: i for i, value in enumerate(sorted(selected[field].unique()), 1)}
        column = "i_genre_c" if field == "genres" else "i_title_c"
        selected[column] = selected[field].map(codes)
    return selected[["item_id", "i_genre_c", "i_title_c"]], item_text


def prepare(raw_dir, out_dir):
    ratings, movies = load_raw(raw_dir)
    train, dev, test = split_interactions(filter_and_add_context(ratings))
    # Raw IDs are strings in the notebook; sorting numerically would change the mapping.
    user_ids = {uid: i for i, uid in enumerate(sorted(train["original_user_id"].unique()), 1)}
    item_ids = {iid: i for i, iid in enumerate(sorted(train["original_item_id"].unique()), 1)}
    for split in (train, dev, test):
        split["user_id"] = split["original_user_id"].map(user_ids)
        split["item_id"] = split["original_item_id"].map(item_ids)

    all_data = pd.concat([split[["user_id", "item_id"]] for split in (train, dev, test)], ignore_index=True)
    clicked_items = all_data.groupby("user_id")["item_id"].agg(set).to_dict()
    all_items = train["item_id"].unique()  # First appearance, not sorted reindexed IDs.
    dev["neg_items"] = generate_negative(dev, all_items, clicked_items, seed=1)
    test["neg_items"] = generate_negative(test, all_items, clicked_items, seed=2)
    metadata, text = movie_outputs(movies, item_ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, mapping in (("user2newid", user_ids), ("item2newid", item_ids)):
        with (out_dir / f"{name}.json").open("w", encoding="utf-8") as output:
            json.dump({int(key): value for key, value in mapping.items()}, output)
    for name, split, columns in (
        ("train", train, COLUMNS), ("dev", dev, COLUMNS + ["neg_items"]), ("test", test, COLUMNS + ["neg_items"]),
    ):
        split.to_csv(out_dir / f"{name}.csv", columns=columns, sep="\t", index=False)
        print(f"{name}: {len(split):,} interactions, {split['user_id'].nunique():,} users, "
              f"{split['item_id'].nunique():,} items")
    metadata.to_csv(out_dir / "item_meta.csv", sep="\t", index=False)
    text.to_csv(out_dir / "item_text.tsv", sep="\t", index=False)
    print(f"Wrote {len(text):,} item texts (IDs 1..{len(text)}) and Top-K splits to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw_dir", type=Path, required=True, help="Directory with ml-1m.zip or extracted MovieLens files")
    parser.add_argument("--out_dir", type=Path, default=Path("data/ML_1MTOPK"))
    args = parser.parse_args()
    prepare(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
