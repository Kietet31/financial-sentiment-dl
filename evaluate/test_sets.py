"""Load the three frozen test sets for the manual week 6 workflow."""

import csv
import json
from pathlib import Path

from train.data import DEFAULT_RAW, LABEL_TO_ID, load_raw, load_split, sha256_file

CLUSTER = "data/splits/cluster_split.jsonl"
GOLD = "labeling/gold_final.csv"
TEST300_IDS = "labeling/test300_ids.csv"
HEADLINES = "data/raw/headlines_2026/headlines.jsonl"
PHRASEBANK = "data/raw/phrasebank/allagree.jsonl"
SOURCES = {"T1": (CLUSTER, *DEFAULT_RAW), "T2": (GOLD, HEADLINES), "T3": (PHRASEBANK,)}
EXPECTED_COUNTS = {"T1": 1791, "T2": 300}
EXPECTED_TEXT_COUNTS = {**EXPECTED_COUNTS, "T3": 2264}
EXPECTED_HASHES = {
    CLUSTER: "8c2c35ea789acf5b2bd9c74c5e59fa0df325034422be42ae7b47f2e8c9c46aaa",
    DEFAULT_RAW[0]: "52158609a11e71afd3dab4cd292773bd3397a9e7890c9354fb5b16cebf7acde0",
    DEFAULT_RAW[1]: "a8cb54b82b1a01c767cdc9b63c697483360fe43ab37cc90c68cb90169af4484a",
    GOLD: "637c98279cd30ff88acf2d2d19eadf543e5ca98ac3b01c987156f4901a3b3510",
    TEST300_IDS: "a58b34842bdf7a09a99be7a504f8c9d03352a41499f647326f01265fdb390614",
    HEADLINES: "28bd2f3d6c2622fb10a7b3d83399996aee1ca4e83e62efe2669e99fd4d9e988f",
    PHRASEBANK: "6eaede7aa7f0c6b42b5fbbca64a6fc7e73a450261a487f31143643eaa0def7d8",
}


def _verify_source(root, source, expected_hashes):
    """Check the source file against its frozen SHA-256."""
    actual = sha256_file(root / source)
    if actual != expected_hashes[source]:
        raise ValueError(f"SHA-256 mismatch for {source}: expected {expected_hashes[source]}, got {actual}")


def load_test300_ids(root=".", *, expected_hashes=EXPECTED_HASHES):
    """Return the ordered T2 IDs from the verified ID-only CSV."""
    root = Path(root)
    _verify_source(root, TEST300_IDS, expected_hashes)
    with (root / TEST300_IDS).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id"]:
            raise ValueError(f"Expected only the id column in {TEST300_IDS}")
        ids = [row["id"].strip() for row in reader]
    if not ids or "" in ids or len(ids) != len(set(ids)):
        raise ValueError(f"Empty or duplicate IDs in {TEST300_IDS}")
    return ids


def _load_text_fields(root, sources, field, expected_hashes):
    """Return JSONL ID-to-text mappings from verified files."""
    texts = {}
    for source in sources:
        _verify_source(root, source, expected_hashes)
        with (root / source).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    texts[row["id"]] = row[field]
    return texts


def load_test_texts(name, root=".", *, expected_hashes=EXPECTED_HASHES, expected_counts=EXPECTED_TEXT_COUNTS):
    """Return {id: text} for Stage A, using only split IDs and source text fields."""
    root = Path(root)
    if name == "T1":
        ids = load_split(root / CLUSTER, expected_hashes[CLUSTER])["test"]
        texts = _load_text_fields(root, DEFAULT_RAW, "text", expected_hashes)
    elif name == "T2":
        ids = load_test300_ids(root, expected_hashes=expected_hashes)
        texts = _load_text_fields(root, (HEADLINES,), "title", expected_hashes)
    elif name == "T3":
        texts = _load_text_fields(root, (PHRASEBANK,), "text", expected_hashes)
        ids = texts
    else:
        raise ValueError(f"Unknown test set: {name}")
    expected_count = expected_counts[name]
    if len(ids) != expected_count:
        raise ValueError(f"Wrong sample count for {name}: expected {expected_count}, got {len(ids)}")
    return {item_id: texts[item_id] for item_id in ids}


def load_test_set(name, root=".", *, expected_hashes=EXPECTED_HASHES, expected_counts=EXPECTED_COUNTS):
    """Return {id: (text, label_index)} for T1, T2 or T3 after verifying source digests."""
    if name not in SOURCES:
        raise ValueError(f"Unknown test set: {name}")
    root = Path(root)
    for source in SOURCES[name]:
        _verify_source(root, source, expected_hashes)

    if name == "T1":
        ids = load_split(root / CLUSTER, expected_hashes[CLUSTER])["test"]
        raw = load_raw(root / source for source in DEFAULT_RAW)
        rows = {i: raw[i] for i in ids}
    elif name == "T2":
        with (root / HEADLINES).open(encoding="utf-8") as stream:
            titles = {row["id"]: row["title"] for row in map(json.loads, stream)}
        with (root / GOLD).open(encoding="utf-8", newline="") as stream:
            rows = {}
            for row in csv.DictReader(stream):
                key = row["id"]
                if key in rows:
                    raise ValueError(f"Duplicate gold ID: {key}")
                rows[key] = (titles[key], LABEL_TO_ID[row["label"]])
    else:
        rows = load_raw([root / PHRASEBANK])

    expected_count = expected_counts.get(name)
    if not rows or (expected_count is not None and len(rows) != expected_count):
        raise ValueError(f"Wrong sample count for {name}: expected {expected_count or 'nonempty'}, got {len(rows)}")
    return rows
