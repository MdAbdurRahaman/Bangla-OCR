# CSE752 Bangla OCR line pairs

The prepared table is [local/pairs.csv](local/pairs.csv). Use [train.csv](local/train.csv) for fitting and [val.csv](local/val.csv) for development. Reserve [test.csv](local/test.csv) for one evaluation after freezing the parameters. The combined file contains all three splits.

**Section 5 exception.** No course pair table was distributed to this group. Both public releases supply images and reference text in one file labelled `train`. Neither supplies the assignment's hypotheses or three-way split. This replacement corpus uses a fixed OCR run and a new document split. Describe that substitution in the paper and confirm that it is acceptable for grading. If the course table becomes available, its split takes precedence.

## Inventory

| Split | Book documents | Book lines | Scan documents | Scan lines | Total documents | Total lines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 21 | 7,289 | 26 | 1,074 | 47 | 8,363 |
| val | 6 | 2,438 | 0 | 0 | 6 | 2,438 |
| test | 7 | 1,529 | 0 | 0 | 7 | 1,529 |
| Total | 34 | 11,256 | 26 | 1,074 | 60 | 12,330 |

The two public datasets form the base collection. **Added group lines = 0.** Any future group additions require a second member's check, `source=group` and `split=train`. Never add lines from a held-out document to training. Keep identifying pages out of Git.

## Table

UTF-8 CSV with a header and one record per line. Read all fields as strings. With pandas use `keep_default_na=False` to retain empty OCR output.

| Column | Meaning |
| --- | --- |
| `doc_id` | Book title key across all page ranges, a photo page key, or the shared key `scan_numbered` for the anonymous numbered sequence. |
| `line_id` | Source image stem without the crop suffix, followed by a colon and the original reference line number or crop ID. Unique within the document. |
| `split` | Fixed `train`, `val` or `test`. |
| `gt` | Published Unicode transcription with outside whitespace trimmed. Treat as a reference annotation subject to error. |
| `ocr` | Tesseract output with the terminal line break removed. An empty string represents a recognition failure and stays in the table. |
| `source` | `book` for lines extracted from printed book pages or `scan` for anonymous scan and photo crops. |

No correction, spelling changes, digit conversion or joiner removal was applied. Apply the assignment's Algorithm 1 to both text columns at measurement time.

## Sources and preparation

1. [swapnil7777/bangla-ocr-dataset](https://huggingface.co/datasets/swapnil7777/bangla-ocr-dataset/tree/1984838b7bab5d05fb9d0e4bbf37ea5b55a2a3d2) supplies 1,051 book pages. The script deskews each page, locates horizontal ink bands and pairs them in reading order with nonblank reference lines. It requires at least four lines, matching counts and plausible line widths relative to reference lengths. It removes lines without a Bangla letter, including isolated page numbers. 414 pages contributed lines.
2. [arobin79/bangla-ocr-validation_data_printed](https://huggingface.co/datasets/arobin79/bangla-ocr-validation_data_printed/tree/17f131ca421cf85365bf4f43a63c631f780b2745) contains 1,505 line crops and 50 page records in the downloaded file. The card lists 1,507 crops. Use the actual file counts. Only anonymous `page_*` and `photo_*` crops were eligible. The named book series overlaps the first dataset.
3. [Tesseract Bengali fast model, tag 4.1.0](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/ben.traineddata) produced hypotheses locally using Tesseract 5.5.4, LSTM only, single-line mode (PSM 7). Grayscale crops shorter than 48 pixels were scaled to 48 pixels in height with Lanczos resampling. All crops received a 10-pixel white border. Each hypothesis uses only the image. No recognizer was trained and no OCR output was used to select rows.

The explicit `VAL` and `TEST` title lists in [prepare_data.py](../scripts/prepare_data.py) were chosen before OCR to include both literature and textbooks. All remaining titles and anonymous scans go to train. Some nominated titles yielded no usable pages. The counts above describe retained rows. Grouping by title prevents pages of a known book crossing partitions. The anonymous filenames do not establish book identity, so the scan document count describes grouping keys. There are no identical grayscale crops. Nine short reference strings recur across splits after NFC and whitespace folding, each from distinct book documents. Repeated text alone was not grounds for deletion.

**Limits.** Validation and test measure books only. The test set contains seven book clusters, so document-level uncertainty estimates may be unstable. The geometry checks favor simpler page layouts and cannot guarantee perfect alignment. Some public labels contain transcription errors. Training samples were spot-checked. No independent human review of the full corpus or test performance evaluation was performed.

## Exclusions and traceability

[origins.csv](local/origins.csv) maps each pair to the source file, zero-based Parquet row, original image name, reference line or crop number, rotation in degrees, crop coordinates on the rotated image and SHA-256 of the grayscale crop bytes. Book reference lines start at 1 and include blank lines in the numbering. Crop bounds exclude the right and bottom edges.

[dropped.csv](local/dropped.csv) lists each exclusion with its reason. Units are individual reference lines for the book dataset and original records for the crop dataset. A rejected full-page record counts once. The 13,676 exclusions are not all eligible line pairs.

| Input | Reason | Count |
| --- | --- | ---: |
| Book | Detected band count differs from reference count | 11,341 |
| Book | Inconsistent widths across the page | 1,279 |
| Book | Blank reference | 341 |
| Book | No Bangla letter | 220 |
| Book | Fewer than four lines on page | 14 |
| Crop | Named book series excluded for overlap | 358 |
| Crop | Multiline or contaminated annotation | 73 |
| Crop | Full-page record | 50 |

## Local files and reproduction

The dataset cards do not state a redistribution license. Source images, annotations, OCR pairs and audit files remain under Git-ignored `data/local/`. The repository can carry the scripts and this README. [checksums.json](local/checksums.json) records all input URLs and output hashes. The snapshot uses these SHA-256 values.

| File under `data/local/` | SHA-256 |
| --- | --- |
| `pairs.csv` | `f5aa6fb39ab234bb1486cb6fdd3ad42c286c217f6914cdccd3b6b60da0c70314` |
| `raw/swapnil.parquet` | `42610aab960732f47a24da1f951198125f1131c2b5b54687755ee8e439227dd6` |
| `raw/printed.parquet` | `7196209e5fb3de21683ebb1bfb2f146fee76f1f4993c7cc084d997a210992e0a` |
| `raw/ben.traineddata` | `31163084c279aaebd376216f0c3d5c17ad4b5fee8db49dae79c20000b5de5964` |

Run from the repository root in PowerShell with 64-bit Python 3.12. The first three commands are for a fresh checkout. Preparation replaces generated files and reuses verified inputs when present. OCR builds on other platforms can differ.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py --download
.\.venv\Scripts\python.exe scripts/verify_data.py
```

Verification checks hashes, IDs, partitions, repeated crop bytes, reference provenance, drop reasons and counts. It performs no accuracy calculations. [counts.csv](local/counts.csv) and [drop_counts.csv](local/drop_counts.csv) contain the generated summaries.
