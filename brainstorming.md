# Brainstorming: Measuring Bangla OCR with a Low-Parameter Score and Calibrated Confidence

**Project type:** OCR evaluation and quality estimation\
**Primary script:** Bengali (Bangla)\
**Core principle:** Evaluate OCR outputs; do not train a new OCR
recognizer.

------------------------------------------------------------------------

## 1. Project idea and scope

The project investigates whether Bangla OCR quality can be measured more
meaningfully through:

1.  Unicode-aware character evaluation, comparing code-point CER with
    grapheme-cluster CER.
2.  A lightweight quality score with a strict parameter budget.
3.  A calibrated confidence estimate computed from the OCR string alone,
    without ground truth at prediction time.

The **unit of analysis is one text line**. The working dataset must
contain one row per line.

### Research questions

-   **RQ1 --- Error measurement:** How do code-point CER and
    grapheme-cluster CER differ on Bangla OCR output? Which error types
    occur most often (matra, conjunct, visually similar characters,
    dropped spaces, etc.)?
-   **RQ2 --- Quality score:** Can a declared, low-parameter score
    summarize held-out line quality?
-   **RQ3 --- Confidence:** Can features extracted only from an OCR
    hypothesis predict whether that line is exactly correct, with useful
    calibration?

### Scope boundary

This is not a project to train a new OCR recognizer. An existing OCR
engine supplies the hypothesis (`ocr`). The research contribution is the
evaluation, scoring, confidence estimation and analysis.

------------------------------------------------------------------------

## 2. Dataset strategy

Two candidate Hugging Face datasets identified during brainstorming:

-   [swapnil7777/bangla-ocr-dataset](https://huggingface.co/datasets/swapnil7777/bangla-ocr-dataset)
-   [arobin79/bangla-ocr-validation_data_printed](https://huggingface.co/datasets/arobin79/bangla-ocr-validation_data_printed)

The second dataset appears more immediately suitable because it is
described as containing line-level image/text examples as well as some
page-level examples. Inspect the current dataset card, schema, examples,
provenance and license before relying on any counts or assumptions.

### Candidate dataset roles

  -----------------------------------------------------------------------
  Dataset material        Potential use           Main concern
  ----------------------- ----------------------- -----------------------
  Individual line image + Primary line-level      Confirm transcription
  transcription           evaluation data         quality, script
                                                  encoding, source and
                                                  license

  Full-page image + page  Additional data after   Page text may not
  transcription           segmentation and        preserve exact image
                          line-level GT alignment line boundaries

  Full-page image + PAGE  Strong source for line  Check annotation
  XML line annotations    crops and aligned GT    completeness and
                                                  reading order

  Synthetic OCR samples   Optional controlled     May not represent real
                          diagnostic experiment   printed-book OCR errors
  -----------------------------------------------------------------------

### Important data rules

-   A page-level transcription cannot safely be split by newline and
    paired with automatically detected image lines unless line
    boundaries and reading order are verified.
-   OCR may merge, split, omit or reorder lines. A positional pairing of
    line 1 with line 1 is not automatically valid.
-   Preserve the parent document/page identity and line identity.
-   Preserve raw OCR output. Do not manually correct predictions.
-   If GT is corrected or uncertain, record the annotation procedure and
    review status separately.
-   Keep all lines from the same source document in the same split to
    prevent leakage.
-   The assignment refers to a distributed split column, but no dataset
    was supplied. Clarify with the instructor whether creating
    document-level train/validation/test splits from public data is
    permitted, and how the instruction about group-added lines applies.

### Proposed working table

Required fields from the assignment should be retained:

  ---------------------------------------------------------------------
  Column                             Meaning
  ---------------------------------- ----------------------------------
  `doc_id`                           Parent document identity; all its
                                     lines remain in one split

  `line_id`                          Unique line identifier within the
                                     document

  `split`                            `train`, `val` or `test`,
                                     according to the approved split
                                     protocol

  `gt`                               Ground-truth Bangla transcription

  `ocr`                              Raw OCR hypothesis for that line

  `source`                           E.g. printed book, form, sign,
                                     scan, or `group` where required
  ---------------------------------------------------------------------

Useful optional provenance fields (keep outside the required table if
the assignment schema must remain exact):

-   `image_path`
-   `page_id`
-   `bbox` or polygon coordinates
-   `ocr_engine`
-   `ocr_engine_version`
-   `ocr_config`
-   `annotation_status`
-   `reviewer`
-   `dataset_name`
-   `license`
-   `normalization_version`

Do not commit private or identifying page images. Follow the
assignment's repository and data-sharing rules.

------------------------------------------------------------------------

## 3. Page-to-line processing pipeline

For a page-level dataset, the proposed process is:

``` text
Full-page image
      |
      v
Image inspection and preprocessing
(grayscale, deskew, noise handling if needed)
      |
      v
Text-line segmentation
      |
      v
Line bounding boxes / polygons
      |
      +----------------------------+
      |                            |
      v                            v
Run OCR on each crop         Align page GT to each crop
      |                            |
      v                            v
Raw line-level OCR           Verified line-level GT
      |                            |
      +-------------+--------------+
                    |
                    v
             One row per line
                    |
                    v
        Evaluation and confidence
```

### 3.1 What a bounding box represents

A rectangular line box can be represented as:

``` python
(x, y, width, height)
```

-   `x`, `y`: top-left position in the page image.
-   `width`, `height`: dimensions of the detected line region.

Each line has its own dynamic width and height. Do not force all line
boxes to have the same dimensions. Sort detected regions in reading
order, usually top-to-bottom for a simple single-column page.
Multi-column pages need layout-aware reading-order handling.

Add a small crop margin so Bangla marks are not clipped. Keep the
original coordinates for traceability.

### 3.2 How line boundaries can be detected

A line segmenter does not need to recognize Bangla characters. It
detects spatial regions containing text.

Candidate methods:

1.  **Horizontal projection profile:** Count foreground/text pixels in
    each image row. Low-density horizontal bands can indicate gaps
    between lines. Best as a baseline for clean, straight pages.
2.  **Morphological processing:** Connect nearby text components
    horizontally, then detect regions. Kernel sizes need tuning and can
    merge adjacent lines.
3.  **Connected-component analysis:** Group nearby components into line
    regions. Complex marks and close lines can make grouping difficult.
4.  **Trained text-line detector:** Predict line regions for skewed,
    noisy or complex layouts. More setup and annotation may be needed.

Bangla-specific risk: dependent vowel signs, hasanta and other marks may
extend above or below the main character body. A simplistic projection
or crop can clip these marks or merge adjacent lines. Inspect
segmentation visually.

### 3.3 Ground-truth alignment is the difficult part

Best case: the dataset provides line images with matching line
transcriptions, or page images with PAGE XML line polygons and
line-level text.

If only a page image and a page-level text transcription are available:

-   Determine whether the transcription preserves line breaks and exact
    reading order.
-   If it does not, line-level GT must be annotated or aligned.
-   Do not assume OCR output line breaks match the GT line breaks.
-   Manually review uncertain alignments.
-   If reliable line alignment cannot be achieved, do not use those
    pages as line-level evaluation examples.

### 3.4 First implementation experiment

Before processing hundreds of pages:

1.  Select 10--20 representative pages.
2.  Run a simple OpenCV segmentation baseline on clean pages.
3.  Save the detected boxes on an overlay image.
4.  Save each crop with a stable line ID.
5.  Inspect every crop for clipped marks, merged lines and duplicate
    fragments.
6.  Establish and verify the corresponding GT.
7.  Run an OCR engine on the crops and preserve raw output.
8.  Measure the segmentation and alignment failure rate before scaling
    up.

A fixed horizontal morphology kernel is only a starting point, not a
production-ready Bengali line segmenter.

------------------------------------------------------------------------

## 4. OCR engine strategy

Use an existing OCR engine to generate hypotheses for the line images.

Potential baseline candidates to investigate:

-   Tesseract with the Bengali `ben` language model.
-   Surya OCR, after verifying current Bengali support and output
    format.
-   Other engines only after checking that they support Bangla and can
    return text at the required line level.

For reproducibility, record:

-   Engine and model name.
-   Version or model revision.
-   Language setting.
-   Preprocessing configuration.
-   Any decoding or recognition options.
-   Whether the engine returned line boxes and confidence.

Start with one engine to keep the experiment controlled. Additional
engines can be added as a comparison if time and assignment scope allow.

Do not treat an engine-provided confidence value as the assignment's
required confidence model. The assignment asks for confidence derived
from OCR-string features alone.

------------------------------------------------------------------------

## 5. Unicode and Bangla text handling

Unicode representation is central to the evaluation.

Important distinctions:

-   **Code point:** A Unicode scalar value in the string.
-   **Extended grapheme cluster:** A unit defined by Unicode
    text-segmentation rules.
-   **Orthographic syllable / akshara:** A linguistic or script-specific
    unit; it is not always identical to a Unicode grapheme cluster.

Do not assume generic grapheme segmentation automatically corresponds to
every Bengali orthographic unit. Follow the assignment's exact
definition of `CERg`, document the segmentation implementation, and test
it on representative Bangla examples.

### Normalization

-   Apply the same prescribed normalization to GT and OCR before
    calculating metrics.
-   Preserve raw strings separately.
-   Do not silently normalize away meaningful distinctions.
-   Document Unicode normalization form and any whitespace handling.
-   Create unit tests for dependent vowels, hasanta, conjuncts,
    punctuation, digits and visually similar characters.

### Illustrative example

GT: `কা`\
OCR: `ক`

The code-point edit distance is one deletion over a two-code-point
reference. At the grapheme-cluster level, one complete cluster differs.
This illustrates why code-point and grapheme-aware metrics can tell
different stories.

------------------------------------------------------------------------

## 6. Evaluation metrics and error analysis

The assignment specifies:

-   Code-point CER.
-   Grapheme-cluster CER (`CERg`).
-   WER.
-   Key-character CER (`CERkey`).

The specified key-character set is:

`শ, ষ, স, ণ, ন, য, য়, ড, ড়, ব, র` and Bangla digits `০–৯`.

Potential error categories for manual or semi-automatic analysis:

-   Matra or dependent-vowel omission/substitution.
-   Hasanta or conjunct errors.
-   Visually similar character substitutions.
-   Character insertion or deletion.
-   Dropped, inserted or merged spaces.
-   Punctuation errors.
-   Bangla digit errors.
-   Line segmentation or crop errors (track separately from OCR
    recognition errors).

Keep a distinction between recognition errors and
preprocessing/segmentation errors. A clipped matra caused by the crop is
not purely an OCR recognizer error.

------------------------------------------------------------------------

## 7. Lightweight quality score (RQ2)

The assignment gives the baseline form:

\[ S = 1 - `\frac{w_c CER_g + w_w WER + w_k CER_{key}}`{=tex} {w_c +
w_w + w_k} \]

The weights must be positive and sum to one. This leaves two free
parameters.

Protocol:

1.  Fit weights using training data only.
2.  Inspect validation performance.
3.  Freeze the formula and parameters before test evaluation.
4.  Do not tune on test results.

The assignment's total fitted-parameter budget is at most 12. Keep a
clear parameter ledger for every fitted quantity.

Questions to investigate:

-   Does the score correlate with line-level quality?
-   Does it summarize quality consistently across documents and sources?
-   Does it behave sensibly on lines with matra, conjunct and
    key-character errors?
-   Does it add useful information beyond each metric reported
    separately?

------------------------------------------------------------------------

## 8. Confidence estimation (RQ3)

The assignment specifies a logistic model:

\[ c = `\sigma`{=tex}(b + `\theta`{=tex}\_1 f_1 + `\dots`{=tex}+
`\theta`{=tex}\_m f_m) \]

with at most six features (`m ≤ 6`), giving at most seven
confidence-model parameters including the intercept.

The target label is:

-   `y = 1` when grapheme-cluster edit distance is zero.
-   `y = 0` otherwise.

The confidence features must be derived from the OCR string alone at
prediction time.

The assignment's suggested feature ideas include:

1.  Fraction of non-Bangla code points.
2.  Malformed hasanta fraction.
3.  Fraction of tokens found in a word list built from training GT only.
4.  Normalized line length.
5.  Longest repeated-code-point run.
6.  Mixed Bangla digit/letter tokens.

Training uses Brier-score minimization. Evaluate calibration on test
using 10 nearly equal-size bins and report ECE, alongside reliability
information where appropriate.

Important leakage safeguards:

-   Build the vocabulary from training GT only.
-   Do not use GT-derived features at prediction time.
-   Do not use test labels to fit model parameters.
-   Do not tune features or thresholds after inspecting test outcomes.
-   Record missing/empty OCR handling explicitly.

------------------------------------------------------------------------

## 9. Statistical uncertainty

The assignment specifies 1,000 document-level bootstrap resamples.

-   Resample documents, not individual lines.
-   Keep all lines belonging to a sampled document together.
-   Report the 2.5th and 97.5th percentiles for `CERg`, WER and score
    `S`.
-   Keep the resampling procedure reproducible with a fixed random seed.

Document-level resampling is important because lines from the same book
or page are not independent observations.

------------------------------------------------------------------------

## 10. Related GitHub projects to inspect

These repositories were discussed as potentially useful examples. Verify
current maintenance, code, tests, license and actual capabilities before
adopting them.

### OCR evaluation and confidence

-   [SBB OCR Confidence
    Evaluation](https://github.com/qurator-spk/sbb_ocr_conf_eval) ---
    confidence and OCR quality analysis.
-   [dinglehopper](https://github.com/qurator-spk/dinglehopper) --- OCR
    evaluation, CER/WER, text differences and document formats.
-   [OCR-Score](https://github.com/TheBengineer/OCR-Score) --- broader
    OCR benchmarking and evaluation ideas.
-   [OCRoscope](https://github.com/Pleias/OCRoscope) --- reusable OCR
    quality measurement components.
-   [GT-free OCR
    metrics](https://github.com/kshitij2605/GT-free-OCR-metrics) ---
    reference-free quality estimation using image-related signals;
    different from the assignment's OCR-string-only model.
-   [eval-ocr-htr](https://github.com/etalab-ia/eval-ocr-htr) ---
    OCR/HTR evaluation and line-level document workflows.
-   [HIPE-OCRepair
    scorer](https://github.com/hipe-eval/HIPE-OCRepair-scorer) ---
    evaluation and normalization conventions.
-   [OCR-D evaluation
    specification](https://github.com/OCR-D/spec/blob/master/ocrd_eval.md)
    --- evaluation definitions and conventions.

### Bengali / Indic / layout references

-   [BengaliAI/BADLAD](https://github.com/BengaliAI/BADLAD) --- Bengali
    document layout analysis.
-   [BengaliAI/chitrolipi](https://github.com/BengaliAI/chitrolipi) ---
    Bengali OCR pipeline.
-   [BengaliAI/graphemePrepare](https://github.com/BengaliAI/graphemePrepare)
    --- Bengali grapheme-related processing.
-   [Orus-OCR-V1.0](https://github.com/Orus-Research/Orus-OCR-V1.0) ---
    potential Bangla OCR baseline; verify model license and current
    language support.
-   [BanglaWild](https://github.com/SadabShiper/BanglaWild) --- Bengali
    scene-text benchmark and error analysis; not a direct substitute for
    printed-book data.

### How to use these projects

Do not clone every repository. First inspect:

1.  SBB OCR Confidence Evaluation for quality/confidence analysis.
2.  dinglehopper for evaluation implementation.
3.  eval-ocr-htr for line-level alignment and document formats.
4.  OCR-Score for experiment reporting and statistical evaluation.
5.  BADLAD or Chitrolipi for Bengali document layout/OCR context.

These projects are references, not proof that the complete assignment
method has already been implemented elsewhere.

------------------------------------------------------------------------

## 11. Related papers and standards to investigate

The following were identified during brainstorming. Confirm
bibliographic details, publication status, full-text availability and
exact claims before citing them in the final report.

### Unicode, graphemes and Indic text

-   [Unicode Text Segmentation, UAX
    #29](https://www.unicode.org/reports/tr29/)
-   [W3C Bengali Layout
    Requirements](https://www.w3.org/International/ilreq/bengali/)
-   [Unicode Normalization and Grapheme Parsing of Indic Languages
    (2024)](https://aclanthology.org/2024.lrec-main.1479/)

### Bangla OCR and document layout

-   Chaudhuri and Pal, *A Complete Printed Bangla OCR System* (1998),
    [DOI](https://doi.org/10.1016/S0031-3203(97)00078-2).
-   [BaDLAD: Bengali Document Layout Analysis
    Dataset](https://arxiv.org/abs/2303.05325).
-   [BanglaDocAtlas
    (2025)](https://doi.org/10.1109/HPEC67600.2025.11196300).

### OCR evaluation and quality estimation

-   [On Calibration of Scene-Text Recognition Models
    (2022)](https://mlanthology.org/eccvw/2022/slossberg2022eccvw-calibration/)
-   [Predicting Text Recognition Word Error Rate Without Ground Truth
    Transcripts
    (2026)](https://link.springer.com/article/10.1007/s10032-026-00578-6)
-   [How Scalable is Quality Assessment of Text Recognition?
    (2025)](https://anthology.ach.org/volumes/vol0003/how-scalable-is-quality-assessment-of-text-of/)
-   [OCR-D evaluation
    specification](https://github.com/OCR-D/spec/blob/master/ocrd_eval.md)

Use papers for the methods they actually study. A paper on image-based
reference-free quality estimation is related background, but it is not
the same as an OCR-string-only confidence model.

------------------------------------------------------------------------

## 12. Proposed experiment plan

### Phase 1 --- Verify and understand the data

-   [ ] Inspect both candidate Hugging Face dataset cards and actual
    examples.
-   [ ] Confirm image/text pairing and whether samples are line-level or
    page-level.
-   [ ] Check dataset licenses and provenance.
-   [ ] Identify whether page-level samples include PAGE XML or other
    line annotations.
-   [ ] Ask the instructor how to create splits when no distributed pair
    table was supplied.
-   [ ] Decide the document-level split protocol only after
    clarification.

### Phase 2 --- Build a small end-to-end pilot

-   [ ] Select a small set of line-level images.
-   [ ] Run one Bangla-capable OCR engine.
-   [ ] Save raw OCR hypotheses.
-   [ ] Build a line-level CSV.
-   [ ] Implement normalization and code-point CER.
-   [ ] Implement and test grapheme segmentation and `CERg`.
-   [ ] Add WER and `CERkey`.
-   [ ] Manually inspect representative errors.

### Phase 3 --- Page segmentation experiment

-   [ ] Select 10--20 representative full pages.
-   [ ] Try horizontal projection and OpenCV morphology on clean pages.
-   [ ] Visualize predicted boxes.
-   [ ] Inspect crops for clipping, merging and splitting.
-   [ ] Align GT to every crop.
-   [ ] Measure segmentation/alignment failures.
-   [ ] Scale up only if quality is acceptable.

### Phase 4 --- Score and confidence model

-   [ ] Implement the declared low-parameter score.
-   [ ] Maintain a parameter-count ledger.
-   [ ] Fit only on training data.
-   [ ] Select/inspect using validation data.
-   [ ] Freeze all choices before test.
-   [ ] Implement no more than six OCR-string-only confidence features.
-   [ ] Fit logistic confidence using Brier score.
-   [ ] Evaluate 10-bin ECE and calibration on test.

### Phase 5 --- Statistical reporting

-   [ ] Run 1,000 document-level bootstrap resamples.
-   [ ] Report 95% percentile intervals.
-   [ ] Prepare RQ1, RQ2 and RQ3 result tables.
-   [ ] Inspect at least ten failing test lines, including at least five
    key-set/matra cases as specified.
-   [ ] Include validation ablations.
-   [ ] Document dropped rows and reasons.
-   [ ] Record limitations and dataset provenance.

------------------------------------------------------------------------

## 13. Risks, open questions and decisions

  -----------------------------------------------------------------------
  Issue                   Risk                    Next action
  ----------------------- ----------------------- -----------------------
  No instructor-provided  Split protocol may be   Ask instructor before
  pair table              ambiguous               defining test set

  Page-level GT lacks     Incorrect image/GT      Prefer line-level data
  line boundaries         pairing                 or PAGE XML; otherwise
                                                  annotate

  Generic grapheme        May not match Bengali   Follow assignment
  segmentation            orthographic units      definition and test
                                                  Bengali cases

  Simple projection       Can merge lines or clip Pilot, inspect overlays
  segmentation            matras                  and crops

  OCR engine confidence   May violate the         Build the required
                          OCR-string-only feature independent confidence
                          requirement             model

  Dataset licensing       Redistribution or       Read the license and
                          research-use            dataset terms
                          restrictions            

  Document leakage        Inflated test           Split by document,
                          performance             never randomly by line

  Test-set tuning         Invalid evaluation      Freeze all parameters
                                                  and choices before test
  -----------------------------------------------------------------------

### Questions for the instructor

1.  Since no pair table was distributed, may we construct our own
    dataset from public datasets?
2.  May we create train/validation/test splits ourselves, provided the
    split is document-level?
3.  Does the `source=group` and train-only rule apply only to lines
    newly collected by our group, or to all externally sourced lines we
    add?
4.  Are the two identified public datasets acceptable as the primary
    source, subject to license and provenance checks?

------------------------------------------------------------------------

## 14. Suggested repository structure

``` text
bangla-ocr-quality/
├── README.md
├── brainstorming.md
├── data/
│   ├── README.md
│   ├── raw/                 # Do not commit restricted/private data
│   ├── line_images/
│   └── processed/
├── configs/
│   └── experiment.yaml
├── notebooks/
│   ├── dataset_inspection.ipynb
│   ├── segmentation_pilot.ipynb
│   └── error_analysis.ipynb
├── src/
│   ├── data/
│   │   ├── load_dataset.py
│   │   ├── segment_lines.py
│   │   └── align_ground_truth.py
│   ├── ocr/
│   │   └── run_ocr.py
│   ├── metrics/
│   │   ├── normalization.py
│   │   ├── graphemes.py
│   │   ├── cer.py
│   │   ├── cer_key.py
│   │   └── wer.py
│   ├── scoring/
│   │   └── quality_score.py
│   ├── confidence/
│   │   ├── features.py
│   │   ├── model.py
│   │   └── calibration.py
│   └── evaluation/
│       ├── bootstrap.py
│       └── reports.py
├── tests/
│   ├── test_normalization.py
│   ├── test_graphemes.py
│   └── test_metrics.py
└── reports/
```

This is a proposed structure, not a requirement. Keep the implementation
as small as possible while preserving reproducibility.

------------------------------------------------------------------------

## 15. Immediate next steps

The most efficient next sequence is:

1.  **Start with the line-level dataset.** It avoids making segmentation
    and GT alignment the first major source of uncertainty.
2.  **Build a small end-to-end baseline.** Generate OCR output,
    construct the line table, and implement CER, `CERg`, WER and
    `CERkey`.
3.  **Validate Bengali grapheme behavior.** Write unit tests before
    running the full experiment.
4.  **Pilot the page-level dataset separately.** Compare segmentation
    methods and verify GT alignment on a small sample.
5.  **Ask the instructor about the missing split protocol.** Do this
    before assigning train/validation/test labels.
6.  **Implement the score and confidence model only after the data and
    metrics are stable.**

**Central research principle:** Keep OCR recognition, line segmentation,
GT alignment, metric computation and confidence estimation as separate
stages. This makes failures diagnosable and prevents a segmentation or
alignment mistake from being mistaken for an OCR recognition error.

------------------------------------------------------------------------

## 16. Link audit and expanded resource index

**Audit date: 17 December 2026.** Links below were checked against
public repository, dataset, publisher, or standards pages where the
pages were accessible. A reachable URL does not mean the resource is
suitable for the assignment, actively maintained, or licensed for
unrestricted use. Check the license and the exact revision before using
code or data.

### 16.1 Datasets

  --------------------------------------------------------------------------------------------------------------------------------------
  Resource          Link                                                                          What the public   Relevance / caution
                                                                                                  page currently    
                                                                                                  indicates         
  ----------------- ----------------------------------------------------------------------------- ----------------- --------------------
  Swapnil's Bangla  https://huggingface.co/datasets/swapnil7777/bangla-ocr-dataset                Public HF dataset Candidate for
  OCR dataset                                                                                     page; 1,051 rows  inspection, but
                                                                                                  with image and    determine whether
                                                                                                  text fields;      images are pages or
                                                                                                  README/card        lines, and verify
                                                                                                  content is        provenance,
                                                                                                  sparse.           annotation quality,
                                                                                                                    and license before
                                                                                                                    using.

  Printed Bangla    https://huggingface.co/datasets/arobin79/bangla-ocr-validation_data_printed   Public HF page    Stronger first
  OCR validation                                                                                  reports 1,555     candidate for
  dataset                                                                                         rows: 1,507       line-level
                                                                                                  line-level images experiments. Counts
                                                                                                  and 50 page-level and schema can
                                                                                                  images, with      change; inspect
                                                                                                  `image`, `text`,  actual examples and
                                                                                                  and `type`        license. Do not
                                                                                                  fields.           assume the
                                                                                                                    page-level subset
                                                                                                                    has line-aligned GT.

  BaDLAD public     https://www.kaggle.com/datasets/reasat/badlad-train                           Public dataset    Useful for Bengali
  training data                                                                                   link referenced   document-layout
                                                                                                  by the BaDLAD     research, not
                                                                                                  project.          automatically an OCR
                                                                                                                    line-transcription
                                                                                                                    dataset. Check
                                                                                                                    access terms and
                                                                                                                    annotations.

  BanglaWild        https://github.com/SadabShiper/BanglaWild                                     Public repository Scene-text domain,
                                                                                                  currently         not a direct
                                                                                                  describes an      replacement for
                                                                                                  in-the-wild       printed
                                                                                                  Bengali           book/document lines.
                                                                                                  scene-text        Repository metadata
                                                                                                  benchmark.        indicates a very
                                                                                                                    early public state;
                                                                                                                    verify data release
                                                                                                                    and paper status.
  --------------------------------------------------------------------------------------------------------------------------------------

### 16.2 Bangla OCR, segmentation, and layout repositories

  -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Repository                                                       Link                                                                                Verified description /    How it may help
                                                                                                                                                       status                    
  ---------------------------------------------------------------- ----------------------------------------------------------------------------------- ------------------------- ----------------------------
  siyam-exe/bangla-ocr                                             https://github.com/siyam-exe/bangla-ocr                                             Public Bangla             Practical end-to-end
                                                                                                                                                       scanned-PDF/book OCR      baseline and workflow
                                                                                                                                                       application using Surya,  reference. Its published
                                                                                                                                                       with review and export    benchmark is based on a
                                                                                                                                                       workflow; Apache-2.0      small selected book-page
                                                                                                                                                       source license is stated  sample, so do not treat the
                                                                                                                                                       in its README. Model and  reported accuracy as a
                                                                                                                                                       third-party licenses      general benchmark.
                                                                                                                                                       remain separate.          

  BengaliAI/BADLAD                                                 https://github.com/BengaliAI/BADLAD                                                 Public Bengali            Relevant to page layout and
                                                                                                                                                       document-layout           region detection. The listed
                                                                                                                                                       dataset/project. README   annotation classes do not by
                                                                                                                                                       describes 33,695 samples  themselves guarantee
                                                                                                                                                       and polygon annotations   line-level transcription
                                                                                                                                                       for text boxes,           boxes.
                                                                                                                                                       paragraphs, images, and   
                                                                                                                                                       tables.                   

  BengaliAI/chitrolipi                                             https://github.com/BengaliAI/chitrolipi                                             Repository is reachable,  Treat as a lead to inspect,
                                                                                                                                                       but its public repository not as a confirmed drop-in
                                                                                                                                                       page currently provides   OCR pipeline. Check README,
                                                                                                                                                       limited descriptive       code, supported inputs,
                                                                                                                                                       metadata.                 model availability, and
                                                                                                                                                                                 license locally.

  BengaliAI/graphemePrepare                                        https://github.com/BengaliAI/graphemePrepare                                        Public repository for     Useful for Bengali
                                                                                                                                                       handwritten Bengali       grapheme/data-preparation
                                                                                                                                                       grapheme                  ideas; it is not a printed
                                                                                                                                                       extraction/ground-truth   line OCR evaluation toolkit.
                                                                                                                                                       preparation, associated   
                                                                                                                                                       with the Bengali.AI       
                                                                                                                                                       grapheme classification   
                                                                                                                                                       work.                     

  Orus OCR 1.0 alpha                                               https://github.com/Orus-Research/Orus-OCR-V1.0                                      Public alpha project      Potential OCR hypothesis
                                                                                                                                                       claims Bangla/English     generator and source of
                                                                                                                                                       printed and handwritten   comparison ideas. Do not
                                                                                                                                                       assume its confidence scores
                                                                                                                                                       satisfy the assignment's
                                                                                                                                                       OCR-string-only calibration
                                                                                                                                                       requirement.

  SwapniL-afk-now/Bangla-Ocr                                       https://github.com/SwapniL-afk-now/Bangla-Ocr                                       Public pipeline describes Useful architecture
                                                                                                                                                       YOLO word detection plus  reference, but it is
                                                                                                                                                       Qwen vision-language      word-detection/recognition
                                                                                                                                                       recognition, with         oriented and has a small
                                                                                                                                                       PyTorch/ONNX backends.    repository history. Verify
                                                                                                                                                                                 model terms and
                                                                                                                                                                                 reproducibility.

  Fazle-Rabby-Sourav/Bangla-Optical-Character-Recognition-System   https://github.com/Fazle-Rabby-Sourav/Bangla-Optical-Character-Recognition-System   Public older SUST         Historical segmentation
                                                                                                                                                       C++/OpenCV project        implementation to study, not
                                                                                                                                                       associated with printed   a modern maintained
                                                                                                                                                       Bangla character          baseline.
                                                                                                                                                       segmentation.             

  BanglaWild                                                       https://github.com/SadabShiper/BanglaWild                                           Public scene-text         Use only as
                                                                                                                                                       benchmark repository.     out-of-domain/contextual
                                                                                                                                                                                 data unless your task
                                                                                                                                                                                 includes scene text.

  BaDLAD paper/project                                             https://arxiv.org/abs/2303.05325                                                    Preprint/project          Background for layout
                                                                                                                                                       reference for Bengali     detection and Bengali
                                                                                                                                                       document layout analysis. document diversity.
  -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

### 16.3 OCR evaluation, confidence, and quality-estimation repositories

  --------------------------------------------------------------------------------------------------------------------------------
  Repository /      Link                                                     Verified purpose            Fit to this assignment
  specification                                                                                          
  ----------------- -------------------------------------------------------- --------------------------- -------------------------
  SBB OCR           https://github.com/qurator-spk/sbb_ocr_conf_eval         Provides tools to evaluate  High relevance to
  Confidence                                                                 OCR word-confidence values  confidence-vs-error
  Evaluation                                                                 against word error rates    analysis; adapt concepts,
                                                                             and inspect confidence      not necessarily its full
                                                                             distributions.              data pipeline.

  dinglehopper      https://github.com/qurator-spk/dinglehopper              OCR evaluation tool;        Strong implementation
                                                                             inspect its supported       reference for
                                                                             formats, alignment, and     reference-vs-hypothesis
                                                                             metric implementation.      evaluation.

  OCR-Score         https://github.com/TheBengineer/OCR-Score                Public web-based OCR        Broad benchmarking
                                                                             benchmarking toolkit;       reference. Larger system
                                                                             README describes            than needed; do not
                                                                             character/word/line-level   import its complexity
                                                                             metrics,                    into a 12-parameter
                                                                             confidence-calibration and  assignment.
                                                                             bootstrap-related features. 

  OCRoscope         https://github.com/Pleias/OCRoscope                      Lightweight OCR quality     Relevant reference-free
                                                                             estimation using            text-quality idea, but
                                                                             language-identification     not the same as a
                                                                             behavior and n-gram         supervised, calibrated
                                                                             signals.                    line-level classifier.

  GT-free OCR       https://github.com/kshitij2605/GT-free-OCR-metrics       Render-and-compare visual   Related reference-free
  metrics                                                                    quality estimation;         quality research, but
                                                                             reconstructs document       **not OCR-string-only**;
                                                                             images from OCR output and  it uses page
                                                                             compares them with source   images/rendering and
                                                                             images.                     substantial visual
                                                                                                         models.

  eval-ocr-htr      https://github.com/etalab-ia/eval-ocr-htr                OCR/HTR benchmark tooling   Very useful for
                                                                             with page and PAGE-XML      line-level data
                                                                             line-level modes, CER/WER,  organization and
                                                                             and paired bootstrap by     document-aware
                                                                             page.                       statistics. It targets an
                                                                                                         API workflow and requires
                                                                                                         PAGE XML for line mode.

  HIPE-OCRepair     https://github.com/hipe-eval/HIPE-OCRepair-scorer        Public scorer for OCR       Useful evaluation and
  scorer                                                                     post-correction; includes   normalization reference;
                                                                             character/word match error  its post-correction task
                                                                             rates and confidence        and MER metrics differ
                                                                             intervals.                  from this assignment's
                                                                                                         CERg/WER setup.

  OCR-D evaluation  https://github.com/OCR-D/spec/blob/master/ocrd_eval.md   Defines OCR evaluation      Useful for metric
  specification                                                              conventions, including      definitions and pitfalls.
                                                                             CER/WER and normalized CER  State clearly which CER
                                                                             discussion.                 denominator your project
                                                                                                         uses.
  --------------------------------------------------------------------------------------------------------------------------------

### 16.4 Research papers and standards

  --------------------------------------------------------------------------------------------------------------------------------------------------------------
  Resource          Link                                                                                       Verified topic /         Why read it
                                                                                                               bibliographic note       
  ----------------- ------------------------------------------------------------------------------------------ ------------------------ ------------------------
  Unicode Text      https://www.unicode.org/reports/tr29/                                                      Official Unicode         Essential for defining
  Segmentation, UAX                                                                                            grapheme/word-boundary   grapheme segmentation.
  #29                                                                                                          specification.           Specify the Unicode
                                                                                                                                        version and
                                                                                                                                        extended-grapheme rules;
                                                                                                                                        do not equate grapheme
                                                                                                                                        clusters automatically
                                                                                                                                        with Bengali
                                                                                                                                        orthographic aksharas.

  W3C Bengali       https://www.w3.org/International/ilreq/bengali/                                            Bengali script layout    Background on script
  Layout                                                                                                       and shaping              behavior and rendering
  Requirements                                                                                                 requirements.            issues.

  Unicode           https://aclanthology.org/2024.lrec-main.1479/                                              ACL Anthology entry;     Very relevant to the
  Normalization and                                                                                            discusses Indic          code-point-vs-grapheme
  Grapheme Parsing                                                                                             orthographic             motivation. Read the
  of Indic                                                                                                     syllables/complex        full paper and define
  Languages                                                                                                    graphemes and Unicode    exactly how its
                                                                                                               encoding.                segmentation relates to
                                                                                                                                        UAX #29 and the
                                                                                                                                        assignment.

  On Calibration of https://mlanthology.org/eccvw/2022/slossberg2022eccvw-calibration/                         ECCV Workshops 2022;     Relevant calibration
  Scene-Text                                                                                                   studies word-level       background, though
  Recognition                                                                                                  confidence calibration   model-internal sequence
  Models (2022)                                                                                                for scene-text           confidence differs from
                                                                                                               recognition.             features extracted only
                                                                                                                                        from OCR text.

  Predicting Text   https://link.springer.com/article/10.1007/s10032-026-00578-6                               IJDAR paper published 25 Strong related work for
  Recognition Word                                                                                             April 2026; predicts WER calibrated quality
  Error Rate of                                                                                                for image recognizers    prediction, but its
  Image Documents                                                                                              using unsupervised       image/document-based
  Without Ground                                                                                               estimates calibrated     methods are not the same
  Truth Transcripts                                                                                            with labelled data,      as OCR-string-only
  (2026)                                                                                                       evaluated on             confidence.
                                                                                                               handwritten-text         
                                                                                                               datasets.                

  How Scalable is   https://anthology.ach.org/volumes/vol0003/how-scalable-is-quality-assessment-of-text-of/   Computational Humanities Useful for discussing
  Quality                                                                                                      Research 2025,           confidence scores and
  Assessment of                                                                                                pp. 1285--1309; studies  scalable quality
  Text Recognition?                                                                                            OCR engine confidence as assessment.
  A Combination of                                                                                             a quality proxy at large 
  Ground Truth and                                                                                             scale.                   
  Confidence Scores                                                                                                                     
  (2025)                                                                                                                                

  A Complete        https://doi.org/10.1016/S0031-3203(97)00078-2                                              DOI link retained from   Historical printed
  Printed Bangla                                                                                               the earlier              Bangla OCR background.
  OCR System                                                                                                   bibliography; publisher  Verify title, authors,
  (1998), Chaudhuri                                                                                            metadata was not         volume/pages and DOI
  & Pal                                                                                                        independently retrieved  resolution through a
                                                                                                               during this audit.       library or publisher
                                                                                                                                        before citing.

  Connected         https://doi.org/10.1109/ICBSLP.2018.8554684                                                IEEE Xplore record       Background on Bangla
  Component                                                                                                    confirms the title,      character segmentation;
  Analysis Based                                                                                               conference, 2018 date    your task is line-level
  Two Zone Approach                                                                                            and DOI.                 evaluation, so use as
  for Bangla                                                                                                                             context rather than a
  Character                                                                                                                             required method.
  Segmentation                                                                                                                          
  (2018)                                                                                                                                

  BaDLAD: A Large   https://arxiv.org/abs/2303.05325                                                           Bengali document-layout  Useful for layout
  Multi-Domain                                                                                                 dataset paper/project.   diversity and
  Bengali Document                                                                                                                      document-region
  Layout Analysis                                                                                                                       detection.
  Dataset                                                                                                      

  BanglaDocAtlas    https://doi.org/10.1109/HPEC67600.2025.11196300                                            DOI URL retained from    Keep as **unverified
  (2025)                                                                                                       earlier research;        citation** until
                                                                                                               metadata page did not    DOI/publisher metadata
                                                                                                               resolve through the web  and paper contents are
                                                                                                               audit.                   checked.

  A Segmentation    https://doi.org/10.12928/telkomnika.v24i3.26961                                            DOI URL retained from    Keep as **unverified
  Based OCR System                                                                                             earlier research;        citation** until
  for Bangla                                                                                                   metadata page did not    DOI/publisher metadata
  Printed Text                                                                                                 resolve through the web  and paper contents are
  (2026)                                                                                                       audit.                   checked.
  --------------------------------------------------------------------------------------------------------------------------------------------------------------

### 16.5 Priority reading order for this project

1.  **UAX #29 + the 2024 Indic grapheme paper** --- settle the exact
    unit used for `CERg`.
2.  **OCR-D evaluation specification + dinglehopper** --- implement and
    validate edit-distance metrics.
3.  **SBB OCR Confidence Evaluation + the 2022 calibration paper** ---
    understand confidence/error relationships and calibration.
4.  **2025 scalable quality-assessment paper + 2026 WER-prediction
    paper** --- position your confidence research against related work.
5.  **eval-ocr-htr** --- borrow document grouping, PAGE XML line
    alignment, and document-level bootstrap ideas.
6.  **BADLAD / siyam-exe/bangla-ocr / Orus OCR** --- investigate layout
    and OCR hypothesis-generation options.

### 16.6 Important interpretation and citation cautions

-   The two Hugging Face dataset cards are candidate sources, not
    instructor-approved data. Confirm permission, license, provenance,
    and split policy before using them.
-   A GitHub repository being public does not mean its datasets,
    checkpoints, or third-party model weights have the same license as
    its source code.
-   Do not describe repositories as "trending" based only on visibility
    or a search result. Stars, commits, releases, issues, and
    reproducibility should be checked at the time you write the report.
-   The 2026 WER-prediction paper uses image/document information and
    labelled calibration data. It is related work, but it does not
    implement the assignment's exact OCR-string-only confidence design.
-   Unicode extended grapheme clusters are a standards-based
    segmentation unit, not a guarantee of one cluster per Bengali
    orthographic syllable in every edge case. Follow the assignment's
    operational definition and document exceptions.
-   The DOI links for BanglaDocAtlas (2025), the 2026 Telkomnika paper,
    and the 1998 Chaudhuri--Pal paper were not fully verified in this
    audit. Do not cite their bibliographic details until you confirm
    them from the publisher or a scholarly index.
-   Re-check links, versions, licenses, and access dates immediately
    before final submission.
