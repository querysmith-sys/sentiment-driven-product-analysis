import argparse
import hashlib
import json
import random
import re
from pathlib import Path


def read(path):
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def extract(text, field):
    match = re.search(rf"<{field}>(.*?)</{field}>", text, re.S | re.I)
    return " ".join(match.group(1).split()) if match else ""


def find_review_files(root, folder):
    folder_path = root / folder
    nested = folder_path / folder
    search_root = nested if nested.is_dir() else folder_path
    return sorted(search_root.rglob("*.txt"))


def pair_groups(root):
    groups = {}
    pairing = root / "file_pairing.txt"
    if not pairing.exists():
        return groups

    for i, line in enumerate(read(pairing).splitlines()):
        if "PAIR" in line.upper() and ":" in line:
            names = line.split(":", 1)[1].split()
            if len(names) >= 2:
                ironic_name = names[0]
                regular_name = names[1]
                groups[("ironic", Path(ironic_name).stem)] = f"pair{i}"
                groups[("regular", Path(regular_name).stem)] = f"pair{i}"
    return groups


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest().hex()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--field", choices=["review", "title"], default="review")
    parser.add_argument("--test", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.test < 1:
        raise SystemExit("--test must be between 0 and 1")

    dataset_dir = Path("datasets")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    groups = pair_groups(args.root)
    rows = []
    seen = set()
    skipped = 0

    for folder, label in (("Ironic", 1), ("Regular", 0)):
        files = find_review_files(args.root, folder)
        if not files:
            raise SystemExit(f"No .txt files under {args.root / folder}")
        for path in files:
            text = extract(read(path), args.field.upper())
            normalized = text.lower()
            if not text or normalized in seen:
                skipped += 1
                continue
            seen.add(normalized)
            key = (folder.lower(), path.stem)
            rows.append({
                "headline": text,
                "is_sarcastic": label,
                "group": groups.get(key, f"{folder}/{path.stem}"),
            })

    group_ids = sorted({row["group"] for row in rows})
    random.Random(args.seed).shuffle(group_ids)
    test_count = int(len(group_ids) * args.test)
    test_ids = set(group_ids[:test_count])

    train = [row for row in rows if row["group"] not in test_ids]
    test = [row for row in rows if row["group"] in test_ids]
    random.Random(args.seed).shuffle(train)
    random.Random(args.seed).shuffle(test)

    output = dataset_dir / "Ecommerce_Sarcasm_Headlines_Dataset.json"
    all_records = train + test
    random.Random(args.seed).shuffle(all_records)
    with output.open("w", encoding="utf-8") as handle:
        for row in all_records:
            handle.write(json.dumps({
                "headline": row["headline"],
                "is_sarcastic": row["is_sarcastic"],
            }, ensure_ascii=False) + "\n")

    split_path = dataset_dir
    for name, part in (("train", train), ("test", test)):
        with (split_path / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for row in part:
                handle.write(json.dumps({
                    "headline": row["headline"],
                    "is_sarcastic": row["is_sarcastic"],
                }, ensure_ascii=False) + "\n")

    paired = sum(row["group"].startswith("pair") for row in rows)
    manifest = {
        "name": "Filatova Amazon Sarcasm Corpus",
        "task": "binary sarcasm detection in Amazon product reviews",
        "source": "https://github.com/ef2020/SarcasmAmazonReviewsCorpus.git",
        "field": args.field,
        "seed": args.seed,
        "source_records": len(rows),
        "cleaned_records": len(rows),
        "removed_empty_or_duplicates": skipped,
        "train_records": len(train),
        "test_records": len(test),
        "train_sarcastic": sum(row["is_sarcastic"] for row in train),
        "test_sarcastic": sum(row["is_sarcastic"] for row in test),
        "paired_records": paired,
        "group_split": "Paired ironic/regular reviews share a group and remain in the same split",
        "features_used": ["headline"],
        "excluded_features": ["product", "stars", "author", "date", "article_link"],
        "limitations": [
            "Crowd-derived corpus labels may contain annotation noise.",
            "Title mode tests short review titles rather than full review bodies.",
            "License/status should be confirmed before external redistribution.",
        ],
    }
    (dataset_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
