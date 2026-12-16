#!/usr/bin/env python3
"""Encode item_text.tsv with masked mean pooling and save ID-indexed embeddings."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def read_item_text(path):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if not {"item_id", "text"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain item_id and text columns")
        rows = sorted((int(row["item_id"]), row["text"]) for row in reader)
    if not rows or any(item_id != i for i, (item_id, _) in enumerate(rows, 1)):
        raise ValueError(f"{path} must contain one row per item_id from 1 through max_item_id")
    return [text for _, text in rows]


def encode(texts, model_path, batch_size, max_length, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    embeddings = np.zeros((len(texts) + 1, model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            inputs = inputs.to(device)
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(1)
            pooled = torch.bmm(mask.to(hidden.dtype), hidden).squeeze(1) / mask.sum(dim=2).clamp_min(1)
            embeddings[start + 1:start + len(batch) + 1] = F.normalize(pooled, p=2, dim=1).cpu().numpy()
    return embeddings


def print_neighbors(embeddings, texts):
    catalog = embeddings[1:]
    for item_id in np.linspace(1, len(texts), num=min(3, len(texts)), dtype=int):
        print(f"Neighbors for item {item_id}: {texts[item_id - 1][:120]}")
        if len(texts) == 1:
            print("  (no other items)")
            continue
        similarity = catalog @ embeddings[item_id]
        similarity[item_id - 1] = -np.inf
        for idx in np.argsort(-similarity, kind="stable")[:min(3, len(texts) - 1)]:
            print(f"  {idx + 1} ({similarity[idx]:.4f}): {texts[idx][:120]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text_path", type=Path, required=True)
    parser.add_argument("--out_path", type=Path, required=True)
    parser.add_argument("--model_path", default="/data2/lhf/.MODEL/all-mpnet-base-v2")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--device", help="Torch device (default: cuda if available, otherwise cpu)")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_length <= 0:
        parser.error("--batch_size and --max_length must be positive")

    texts = read_item_text(args.text_path)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    embeddings = encode(texts, args.model_path, args.batch_size, args.max_length, device)
    assert np.isfinite(embeddings).all(), "Embeddings contain NaN or Inf"
    catalog = embeddings[1:]
    squared_norms = np.einsum("ij,ij->i", catalog, catalog)
    assert np.allclose(squared_norms, 1, rtol=0, atol=1e-5), "Item embeddings are not unit-normalized"
    assert not embeddings[0].any(), "Padding row must be all zeros"

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    with args.out_path.open("wb") as dest:
        np.save(dest, embeddings)
    print(f"Saved {embeddings.shape} float32 item embeddings to {args.out_path} ({device}; row 0 is padding)")
    print_neighbors(embeddings, texts)


if __name__ == "__main__":
    main()
