import json
from collections import Counter
from pathlib import Path


DATASET_DIR = Path("datasets")
FILES = [
    DATASET_DIR / "Ecommerce_Sarcasm_Headlines_Dataset.json",
    DATASET_DIR / "train.jsonl",
    DATASET_DIR / "test.jsonl",
]


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise AssertionError(f"{path}:{line_number}: invalid JSON: {error}") from error
            rows.append(row)
    return rows


def normalize(text):
    return " ".join(text.lower().split())


def validate_rows(path, require_unique=False):
    rows = load_jsonl(path)
    assert rows, f"{path}: empty dataset"

    headlines = []
    labels = []
    for index, row in enumerate(rows, start=1):
        assert set(row) == {"headline", "is_sarcastic"}, (
            f"{path}:{index}: unexpected fields {sorted(row)}"
        )
        assert isinstance(row["headline"], str) and row["headline"].strip(), (
            f"{path}:{index}: invalid headline"
        )
        assert row["is_sarcastic"] in (0, 1), (
            f"{path}:{index}: invalid label"
        )
        headlines.append(normalize(row["headline"]))
        labels.append(row["is_sarcastic"])

    assert len(set(labels)) == 2, f"{path}: both label classes are required"
    if require_unique:
        assert len(headlines) == len(set(headlines)), f"{path}: duplicate headlines"
    return rows


def main():
    cleaned = validate_rows(FILES[0], require_unique=True)
    split_rows = {}
    for path in FILES[1:]:
        split_rows[path.name] = validate_rows(path)

    split_headlines = {
        normalize(row["headline"])
        for rows in split_rows.values()
        for row in rows
    }
    all_split_headlines = [
        normalize(row["headline"])
        for rows in split_rows.values()
        for row in rows
    ]
    assert len(all_split_headlines) == len(set(all_split_headlines)), (
        "A headline appears in more than one split"
    )

    for split_name, rows in split_rows.items():
        counts = Counter(row["is_sarcastic"] for row in rows)
        print(f"{split_name}: rows={len(rows)}, labels={dict(counts)}")

    print(
        f"{FILES[0].name}: rows={len(cleaned)}, "
        f"labels={dict(Counter(row['is_sarcastic'] for row in cleaned))}"
    )
    print("Validation passed.")


if __name__ == "__main__":
    main()
