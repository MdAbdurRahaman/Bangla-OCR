"""Build a local replacement corpus from pinned public Bengali OCR data."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_THREAD_LIMIT"] = "1"
import cv2
import numpy as np
import pyarrow.parquet as pq
import tesserocr
from PIL import Image, ImageOps

cv2.setNumThreads(1)
DATA = Path(__file__).resolve().parents[1] / "data"
LOCAL = DATA / "local"
RAW = LOCAL / "raw"
FIELDS = ("doc_id", "line_id", "split", "gt", "ocr", "source")
FILES = {
    "swapnil.parquet": (
        "https://huggingface.co/datasets/swapnil7777/bangla-ocr-dataset/resolve/"
        "1984838b7bab5d05fb9d0e4bbf37ea5b55a2a3d2/data/train-00000-of-00001.parquet",
        "42610aab960732f47a24da1f951198125f1131c2b5b54687755ee8e439227dd6"),
    "printed.parquet": (
        "https://huggingface.co/datasets/arobin79/bangla-ocr-validation_data_printed/resolve/"
        "17f131ca421cf85365bf4f43a63c631f780b2745/data/train-00000-of-00001.parquet",
        "7196209e5fb3de21683ebb1bfb2f146fee76f1f4993c7cc084d997a210992e0a"),
    "ben.traineddata": (
        "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/ben.traineddata",
        "31163084c279aaebd376216f0c3d5c17ad4b5fee8db49dae79c20000b5de5964"),
}

# Frozen before OCR. Whole titles, including all page ranges, travel together.
VAL = {"Bijoy_Chai", "Class_8_Krishi_Shikkha", "Class_8_Sharirik_Shikkha",
       "Bibekhin_Last", "Nuliacorir_Sonar_Pahar", "Sundori_Komola",
       "Beraler_Jongoljatra", "Kobor"}
TEST = {"Class_8_Bangla_Bekoron", "Class_8_Kormo_o_Jibon_Mukhi_Shikkha",
        "Class_8_Information_Technology", "Tin_Upannash", "Vashoman_Prem",
        "Oshud_Somporke_Socheton_Hon", "Mollobodhe_Jibongadon", "Sathronga_Rupkatha"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(download):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        path = RAW / name
        if not path.exists() and download:
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=180) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if sha(tmp) != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            tmp.replace(path)
        if not path.exists() or sha(path) != digest:
            raise ValueError(f"Missing or changed input {name}. See data/README.md")


def rotate(im, angle, fill):
    h, w = im.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(im, matrix, (w, h), borderValue=fill)


def segment(gray):
    """Find text bands without consulting either transcription or OCR."""
    h, w = gray.shape
    small = cv2.resize(gray, (720, round(720 * h / w)), interpolation=cv2.INTER_AREA)
    _, mask = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask[:, :18] = mask[:, -18:] = 0
    mask[:12] = mask[-12:] = 0

    def energy(a):
        rows = cv2.reduce(rotate(mask, a, 0), 1, cv2.REDUCE_SUM, dtype=cv2.CV_32F)
        return float(np.square(rows).sum())

    angle = max(range(-3, 4), key=energy)
    angle = max([angle + i / 5 for i in range(-4, 5)], key=energy)
    gray = rotate(gray, angle, 255)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    pad = round(w * 0.023)
    ink[:, :pad] = ink[:, -pad:] = 0
    ink[:pad] = ink[-pad:] = 0
    # Ignore scan borders and thin rules. Short isolated marks are noise.
    ink -= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, w // 3), np.uint8))
    profile = ink.sum(axis=1)
    active = (profile >= max(4, w * 0.005)).astype(np.uint8)
    active = cv2.morphologyEx(active[:, None], cv2.MORPH_CLOSE,
                              np.ones((max(2, w // 400), 1), np.uint8)).ravel()
    edges = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
    bands = [(int(a), int(b)) for a, b in edges if b - a >= w * .009]
    if not bands:
        return angle, []
    typical = np.median([b - a for a, b in bands])
    lines = []
    for i, (a, b) in enumerate(bands):
        # Discard illustrations and horizontal noise, including tiny specks.
        if not .4 * typical <= b - a <= 1.65 * typical:
            continue
        top = max(a - int(typical * .22), (bands[i-1][1] + a) // 2 if i else 0)
        end = min(b + int(typical * .22), (bands[i+1][0] + b) // 2 if i+1 < len(bands) else h)
        xs = np.flatnonzero(ink[a:b].sum(axis=0) >= max(2, (b-a) * .08))
        if len(xs):
            x0, x1 = max(0, int(xs[0]) - 6), min(w, int(xs[-1]) + 7)
            lines.append(((x0, top, x1, end), gray[top:end, x0:x1]))
    return angle, lines


def compatible(lines, refs):
    # Large width/length discrepancies indicate lost or merged lines.
    widths = np.array([im.shape[1] for _, im in lines])
    lengths = np.array([len(" ".join(s.split())) for _, s in refs])
    typical = np.median(widths / lengths)
    bad = (abs(widths / typical - lengths) > np.maximum(12, lengths * .54))
    return bad.sum() <= max(1, len(lines) // 10)


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def candidates(item):
    dataset, index, row = item
    name = row["image"]["path"]
    kept, dropped = [], []

    def drop(n, reason):
        dropped.append((dataset, index, name, n, reason))

    if dataset == "printed":
        if row["type"] != "line":
            drop("", "page record in crop dataset")
            return kept, dropped
        if not name.startswith(("page_", "photo_")):
            drop("", "named book collection overlaps page dataset")
            return kept, dropped
        page, num = re.fullmatch(r"(.+)_(?:crop|line)_(\d+)\.jpg", name).groups()
        # Anonymous scans cannot be reliably separated by title. Keep them in train.
        doc = "scan_" + page if page.startswith("photo_") else "scan_numbered"
        text = row["text"].strip()
        if len(text.splitlines()) != 1 or re.search("assistant|transcription text|nothing else", text, re.I):
            drop(num, "multiline or contaminated label")
            return kept, dropped
        im = decode(row["image"]["bytes"])
        angle, lines, refs = 0, [((0, 0, im.shape[1], im.shape[0]), im)], [(num, text)]
        source = "scan"
    else:
        doc = name.split("_Page")[0]
        page = Path(name).stem
        refs = []
        for i, line in enumerate(row["text"].splitlines(), 1):
            if line.strip():
                refs.append((i, line.strip()))
            else:
                drop(i, "blank reference")
        if not refs:
            if not row["text"].splitlines():
                drop("", "empty page")
            return kept, dropped
        angle, lines = segment(decode(row["image"]["bytes"]))
        if len(lines) != len(refs) or len(refs) < 4 or not compatible(lines, refs):
            reason = (f"band count {len(lines)} vs {len(refs)} references" if len(lines) != len(refs)
                      else "fewer than four lines" if len(refs) < 4 else "inconsistent line widths")
            for n, _ in refs:
                drop(n, reason)
            return kept, dropped
        source = "book"
    for (n, gt), (box, im) in zip(refs, lines, strict=True):
        if not re.search(r"[\u0985-\u09B9\u09CE\u09DC-\u09DF\u09F0-\u09F1]", gt):
            drop(n, "no Bangla letter (e.g. page number)")
            continue
        line_id = f"{page}:{n}"
        split = "test" if doc in TEST else "val" if doc in VAL else "train"
        kept.append(((doc, line_id, split, gt, source), (dataset, index, name, n, angle, *box), im))
    return kept, dropped


def items():
    for dataset in ("swapnil", "printed"):
        index = 0
        for batch in pq.ParquetFile(RAW / f"{dataset}.parquet").iter_batches(batch_size=16):
            for row in batch.to_pylist():
                yield dataset, index, row
                index += 1


def init_engine():
    global engine
    engine = tesserocr.PyTessBaseAPI(
        path=str(RAW), lang="ben", psm=tesserocr.PSM.SINGLE_LINE,
        oem=tesserocr.OEM.LSTM_ONLY, variables={"classify_enable_learning": "0"})


def recognize(item):
    kept, dropped = candidates(item)
    results = []
    for (doc, line, split, gt, source), meta, im in kept:
        image = Image.fromarray(im)
        if image.height < 48:
            image = image.resize((round(48 * image.width / image.height), 48), Image.Resampling.LANCZOS)
        engine.SetImage(ImageOps.expand(image, 10, 255))
        hyp = engine.GetUTF8Text().rstrip("\r\n")
        fingerprint = hashlib.sha256(im.tobytes()).hexdigest()
        results.append(((doc, line, split, gt, hyp, source), (doc, line, *meta, fingerprint)))
    return results, dropped


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def build(workers):
    pairs, manifest, drops = [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_engine) as pool:
        for i, (results, rejected) in enumerate(pool.map(recognize, items()), 1):
            for pair, origin in results:
                pairs.append(pair)
                manifest.append(origin)
            drops.extend(rejected)
            if i % 200 == 0:
                print(f"Processed {i} records, {len(pairs)} pairs", flush=True)
    check(pairs, manifest)
    write_csv(LOCAL / "pairs.csv", FIELDS, pairs)
    for split in ("train", "val", "test"):
        write_csv(LOCAL / f"{split}.csv", FIELDS, (r for r in pairs if r[2] == split))
    write_csv(LOCAL / "origins.csv",
              ("doc_id", "line_id", "dataset", "row_index", "image", "reference_line",
               "angle", "left", "top", "right", "bottom", "crop_sha256"), manifest)
    write_csv(LOCAL / "dropped.csv",
              ("dataset", "row_index", "image", "reference_line", "reason"), drops)
    report(pairs, drops)


def check(pairs, manifest):
    seen, images, docs = set(), set(), {}
    for row, origin in zip(pairs, manifest, strict=True):
        doc, line, split, gt, hyp, source = row
        if not doc or not line or row[:2] != origin[:2] or row[:2] in seen:
            raise ValueError("Invalid, mismatched or duplicated line ID")
        seen.add(row[:2])
        if not gt.strip() or len(gt.splitlines()) != 1 or len(hyp.splitlines()) > 1:
            raise ValueError(f"Invalid line at {doc}/{line}")
        if split not in ("train", "val", "test") or docs.setdefault(doc, split) != split:
            raise ValueError("Invalid or leaking document split")
        if source not in ("book", "scan") or (source == "scan" and split != "train"):
            raise ValueError("Unexpected source or split")
        if origin[-1] in images:
            raise ValueError("Repeated image")
        images.add(origin[-1])
    if set(docs.values()) != {"train", "val", "test"}:
        raise ValueError("Missing split")


def report(pairs, drops):
    stats = []
    for split in ("train", "val", "test", "all"):
        for source in ("book", "scan", "all"):
            rows = [r for r in pairs if split in ("all", r[2]) and source in ("all", r[5])]
            stats.append((split, source, len({r[0] for r in rows}), len(rows)))
    write_csv(LOCAL / "counts.csv", ("split", "source", "documents", "lines"), stats)
    reasons = Counter((r[0], "line count mismatch" if r[-1].startswith("band count ")
                       else r[-1]) for r in drops)
    write_csv(LOCAL / "drop_counts.csv", ("dataset", "reason", "records"),
              [(*k, v) for k, v in sorted(reasons.items())])
    details = {"ocr": tesserocr.tesseract_version().splitlines()[0], "group_lines": 0,
               "inputs": {k: {"url": v[0], "sha256": v[1]} for k, v in FILES.items()},
               "outputs": {name + ".csv": sha(LOCAL / (name + ".csv")) for name in
                           ("pairs", "train", "val", "test", "origins", "dropped", "counts", "drop_counts")}}
    (LOCAL / "checksums.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print((LOCAL / "counts.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public files")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 6))
    args = parser.parse_args()
    inputs(args.download)
    build(args.workers)
