"""Check the saved CSVs against their inputs without scoring any OCR output."""
import csv
import json
from collections import Counter

import pyarrow.parquet as pq

from prepare_data import FIELDS, LOCAL, RAW, TEST, VAL, check, inputs, sha


def read(name, fields=None):
    with (LOCAL / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if fields and tuple(header) != fields:
            raise ValueError(f"Wrong columns in {name}")
        return list(map(tuple, reader))


def verify():
    inputs(False)
    log = json.loads((LOCAL / "checksums.json").read_text(encoding="utf-8"))
    for name, digest in log["outputs"].items():
        if sha(LOCAL / name) != digest:
            raise ValueError(f"Changed file {name}")
    pairs = read("pairs", FIELDS)
    origins = read("origins")
    check(pairs, origins)
    for split in ("train", "val", "test"):
        if read(split, FIELDS) != [row for row in pairs if row[2] == split]:
            raise ValueError(f"Incorrect rows in {split}.csv")

    # Each page reference line and each source crop record must be accounted for once.
    remaining = {}
    for dataset in ("swapnil", "printed"):
        table = pq.read_table(RAW / f"{dataset}.parquet", columns=["image.path", "text"])
        for i, (name, text) in enumerate(zip(*[col.to_pylist() for col in table.columns])):
            if dataset == "printed":
                remaining[dataset, str(i), name, ""] = text.strip()
            else:
                for n, line in enumerate(text.splitlines() or [""], 1):
                    remaining[dataset, str(i), name, str(n) if text else ""] = line.strip()

    def consume(dataset, index, name, n):
        return remaining.pop((dataset, index, name, n if dataset == "swapnil" else ""))

    for row, origin in zip(pairs, origins, strict=True):
        doc, line, split, gt, _, source = row
        if gt != consume(*origin[2:6]):
            raise ValueError(f"Transcription changed for {line}")
        if source == "book" and doc != origin[4].split("_Page")[0]:
            raise ValueError(f"Book ID mismatch for {line}")
        expected = "test" if doc in TEST else "val" if doc in VAL else "train"
        if split != expected:
            raise ValueError(f"Changed partition for {doc}")
    drops = read("dropped")
    for *key, reason in drops:
        if not reason.strip():
            raise ValueError("Unexplained drop")
        consume(*key)
    if remaining:
        raise ValueError(f"{len(remaining)} unaccounted input records")
    for split, source, documents, lines in read("counts"):
        subset = [r for r in pairs if split in ("all", r[2]) and source in ("all", r[5])]
        if (len({r[0] for r in subset}), len(subset)) != (int(documents), int(lines)):
            raise ValueError("Split or source count mismatch")
    reasons = Counter((r[0], "line count mismatch" if r[-1].startswith("band count ")
                       else r[-1]) for r in drops)
    if reasons != {(d, r): int(n) for d, r, n in read("drop_counts")}:
        raise ValueError("Drop count mismatch")
    print(f"Verified {len(pairs)} pairs, {len(drops)} exclusions, all checksums and partitions.")


if __name__ == "__main__":
    verify()
