"""Measure recognition and portion error on your own labelled photos.

labels.csv columns: image,food,grams   (one row per food in each image; weigh food on a kitchen scale)
Usage: python evaluate.py photos_folder labels.csv [--url http://127.0.0.1:8000]
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import httpx


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def matches(truth, item):
    t = words(truth)
    return any(t and (t <= words(n) or (words(n) and words(n) <= t))
               for n in [item["name"], *item.get("search_names", [])])


def score(truth, predicted):
    """truth: [(food, grams)]. Returns (correct, n_truth, n_predicted, absolute % errors)."""
    left, correct, errors = list(predicted), 0, []
    for food, grams in truth:
        hit = next((p for p in left if matches(food, p)), None)
        if hit:
            left.remove(hit)
            correct += 1
            errors.append(abs(hit["grams"] - grams) / grams * 100)
    return correct, len(truth), len(predicted), errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("labels")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    truth = defaultdict(list)
    with open(args.labels, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            truth[row["image"]].append((row["food"], float(row["grams"])))
    tc = tt = tp = failed = 0
    errs = []
    for name, rows in truth.items():
        with open(Path(args.folder) / name, "rb") as f:
            res = httpx.post(f"{args.url}/analyze", files={"image": (name, f)}, timeout=120)
        if res.status_code != 200:
            print(f"{name}: failed ({res.status_code}) {res.text[:120]}", file=sys.stderr)
            failed += 1
            continue
        c, t, p, e = score(rows, res.json()["items"])
        tc, tt, tp = tc + c, tt + t, tp + p
        errs += e
        print(f"{name}: {c}/{t} foods found, {p} predicted")
    print(f"\nImages evaluated: {len(truth) - failed} (failed: {failed})")
    print(f"Recall:    {tc / tt:.1%}" if tt else "Recall: n/a")
    print(f"Precision: {tc / tp:.1%}" if tp else "Precision: n/a")
    print(f"Portion mean absolute % error: {sum(errs) / len(errs):.1f}%" if errs else "Portion error: n/a")
    print("Name matching is word based; check mismatches by hand before reporting.")


if __name__ == "__main__":
    main()
