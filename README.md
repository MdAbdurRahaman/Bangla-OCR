# Bangla OCR

Research project on **evaluating the quality of Bangla OCR output**: code-point CER, grapheme-cluster CER, WER, key-character CER, a low-parameter quality score and a calibrated confidence model. See [brainstorming.md](brainstorming.md) for the full plan and [notes.txt](notes.txt) for a short summary.

## Repository layout

| Path | Contents |
|------|----------|
| `notebooks/bangla_line_segmentation_ocr.ipynb` | Pilot: printed Bangla page → line crops → Tesseract OCR → Excel table |
| `scripts/` | Data preparation and verification scripts (`prepare_data.py`, `verify_data.py`) |
| `data/` | Dataset notes (see `data/README.md`) |
| `requirements-data.txt` | Python dependencies for the data scripts |
| `brainstorming.md`, `notes.txt` | Project plan and summary |

## Line segmentation pilot notebook

[notebooks/bangla_line_segmentation_ocr.ipynb](notebooks/bangla_line_segmentation_ocr.ipynb) turns one printed Bangla page into per-line images with paired ground truth and OCR text. It is written for Google Colab but also runs locally.

### Pipeline

1. **Upload** a page image (PNG/JPG/TIFF). `doc_id` comes from the file name.
2. **Binarize** with Gaussian blur + Otsu threshold (ink = white).
3. **Deskew**: tries rotations from -5° to +5° (0.1° steps) and keeps the angle that maximises the variance of the row-ink profile.
4. **Find lines**, two methods side by side:
   - **(A) Projection profile**: sum ink per row, smooth, and treat each run above `PROFILE_MIN_INK` × the peak as one line.
   - **(B) Morphology**: dilate with a wide, 1 px tall kernel so each line becomes one blob, then take `findContours` bounding boxes.
5. **Clean up boxes**: boxes much shorter than a normal line (for example only ু/ৃ marks under a line, or a dot above it) are merged into the nearest line. Then padding is added and boxes are sorted top to bottom.
6. **Crop** each line from the deskewed grayscale page and save it as `<doc_id>_L001.png`, `_L002.png`, and so on, along with overlay images and `boxes_<method>.csv`.
7. **OCR** each crop with Tesseract (`ben`), trying `--psm 7`, then `13`, then `6` until one returns text. The mode used is recorded.
8. **Ground truth**: upload a UTF-8 `.txt` with one printed line per text line. Lines are paired with crops by order. If the counts differ, every row is flagged `needs_check = yes`.
9. **Export** `ocr_lines.xlsx` (one row per line) and a zip of crops, overlays and CSVs.

### Settings

| Setting | Default | Meaning |
|---------|---------|---------|
| `DESKEW` | `True` | Straighten a slightly rotated page |
| `MAX_SKEW_DEG` | `5` | Search range for the skew angle |
| `PROFILE_MIN_INK` | `0.03` | Method A: row counts as text above this fraction of the busiest row |
| `PAD_FRAC` | `0.20` | Vertical padding as a fraction of the median line height |
| `PAD_X` | `8` | Horizontal padding in pixels |
| `METHOD` | `"projection"` | Which crop set goes to OCR (`projection` or `morphology`) |
| `SOURCE` | `"book"` | Source label written to the table |
| `PSM_ORDER` | `[7, 13, 6]` | Tesseract page-segmentation modes to try, in order |

### Output table (`ocr_lines.xlsx`)

`doc_id, line_id, split, gt, ocr, source, image_file, method, x, y, w, h, skew_deg, needs_check, ocr_psm, ocr_raw`

- `split` is left blank. Fill it later **by document**, so all lines of one page land in the same split.
- Each run adds the page's rows to the existing file, replacing rows with the same `line_id`. Running the notebook once per page builds one combined table.

### Pilot result

On one 722×969 screenshot of a printed Bangla book page, both methods found **24 lines** and the skew estimate was 0.0°. Tesseract read the first lines well (for example `০১। গাছের একটি শসা চুরির অপরাধে ...`) using `--psm 7`. This is a single-page check, not a benchmark.

### What to check before trusting the crops

- **Clipping**: a matra, ি/ী hook, chandrabindu or ু ূ ৃ cut at the crop edge → raise `PAD_FRAC` (for example 0.3).
- **Merging**: two lines in one box → raise `PROFILE_MIN_INK` (A), or check for leftover skew (B).
- **Splitting**: one line broken into two boxes → lower `PROFILE_MIN_INK` (A).

### Running it

- **Colab**: upload the notebook, run all cells. OpenCV, NumPy and Matplotlib are preinstalled; the OCR cell installs Tesseract and the `ben` model on first run.
- **Locally**: install Tesseract with the Bengali data (`tesseract-ocr`, `tesseract-ocr-ben`), then `pip install numpy opencv-python matplotlib pytesseract pandas openpyxl`. Set `IMAGE_PATH` to your page image and `GT_PATH` to your ground-truth text file.

## Limitations

- Line-level only: no layout analysis, columns, tables or handwriting.
- Lines are paired with ground truth purely by order, so any segmentation error shifts the pairing. This is why `needs_check` exists.
- Tested on one clean printed page so far.
