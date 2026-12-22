# Invoice extractor

Extracts invoice fields from PDFs and images, checks them arithmetically, and routes each document to `accepted/` or `needs_review/`.

## Features

- Uses a PDF text layer for extraction when one is present (at least 40 non-space characters). OCR still runs on every document so raw and preprocessed field scores can be compared.
- Preprocesses each page: grayscale, adaptive threshold, deskew, and denoise. Intermediate images are written under `out/intermediate/<doc>/`.
- Runs Tesseract OCR twice, once on the original image and once after preprocessing, and records per-word confidence.
- Extracts `invoice_no`, `date`, `vendor`, `subtotal`, `tax`, `total`, and line items with regex and with word positions. Regex is preferred; the positional value is used when regex finds nothing.
- Validates required fields, line-item sums against the subtotal, subtotal + tax against the total, and the date.
- Routes each document to `accepted/` or `needs_review/` using the rules below.
- Scores raw and preprocessed OCR field extraction against the synthetic ground truth in `samples/ground_truth.json`.

## Tech stack

Python packages listed in `requirements.txt` and used by the pipeline:

- `opencv-python-headless`: image load, grayscale, threshold, deskew, denoise, and sample-image generation.
- `numpy`: image arrays, deskew scoring, and mean OCR confidence.
- `pdfplumber`: PDF text-layer extraction and page rasterisation.
- `pytesseract`: Python wrapper around Tesseract OCR.
- `pillow`: invoice images in `make_samples.py`, and PDF page images from `pdfplumber`.
- `reportlab`: digital and scanned sample PDFs in `make_samples.py`.

The Tesseract binary must be on the PATH. `pytesseract` calls that binary; it is not installed by pip.

## Files

- `make_samples.py`: generates 8 **synthetic** invoices with ground truth in `samples/`. No real invoices were available, so the samples cover the document types but not real-world variation.
- `invoice_extractor.py`: the pipeline (text-layer detection, preprocessing, OCR with and without preprocessing, regex and position extraction, validation, routing).
- `evaluate.py`: scores raw and preprocessed OCR field extraction against ground truth.
- `analysis.md`: where each method failed, and what I would ship.

## Run

    pip install opencv-python-headless numpy pdfplumber pytesseract pillow reportlab
    python3 make_samples.py
    python3 invoice_extractor.py samples --out out
    python3 evaluate.py --samples samples --out out

Requires the Tesseract binary on the PATH.

## Outputs (in `out/`)

- `results.csv`, `results.md`: extracted fields, confidence, validation result and route per document.
- `comparison.csv`: OCR character counts and mean word confidence, raw versus preprocessed.
- `evaluation.md`: field-level accuracy against ground truth.
- `intermediate/<doc>/`: grayscale, threshold, deskew and denoise images for each document.
- `ocr/`: every OCR text (raw, preprocessed, and text layer where present).
- `fields/`: field extraction for each OCR output.
- `accepted/`, `needs_review/`: copies of each document, with a `.reasons.json` file for every review.
- `run.log`: which path ran for each document, and why.

## Routing rules

A document goes to `needs_review/` if any of these hold:

1. Mean OCR word confidence is below 80 (OCR path only).
2. Any required field is missing.
3. Line items do not sum to the subtotal, or any line amount is unreadable.
4. Subtotal + tax does not equal the total.
5. The date cannot be parsed or is implausible.
6. Regex and position extraction disagree.

The date parser assumes day-first (DD/MM/YYYY) for numeric dates, matching the generator. Confirm this against your real documents before using the system.

## Results

Field-level accuracy in `out/evaluation.md`, scored by `evaluate.py` against `samples/ground_truth.json`. Each cell is raw OCR / preprocessed OCR (`Y` correct, `N` incorrect).

| document | invoice_no raw/pre | date raw/pre | vendor raw/pre | subtotal raw/pre | tax raw/pre | total raw/pre | items raw/pre |
|---|---|---|---|---|---|---|---|
| 01_clean_scan | Y/N | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | N/Y |
| 02_clean_scan_b | Y/N | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | N/Y |
| 03_clean_scan_wrong_total | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | N/Y |
| 04_phone_angle | Y/Y | Y/Y | N/Y | Y/Y | Y/Y | Y/Y | Y/Y |
| 05_phone_angle_b | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | Y/N |
| 06_low_res | N/N | N/N | Y/Y | Y/N | N/N | Y/Y | N/N |
| 07_digital | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y |
| 08_scanned_pdf | Y/N | Y/Y | Y/Y | Y/Y | Y/Y | Y/Y | N/N |

Fields correct, raw OCR: 47/56. Fields correct, preprocessed OCR: 46/56.

These scores cover the 8 synthetic documents only. `analysis.md` records where each method failed.

## Tests

`tests/test_fields_by_regex.py` checks `fields_by_regex` with the standard library `unittest` module. From the repository root, after installing the packages above:

    python3 -m unittest discover -s tests -v

The cases are:

- `test_clean_total_line`: invoice number, subtotal, tax, total, and one line item from a clean invoice text.
- `test_total_with_currency_and_colon`: `Total: $1,234.56` is read as `1234.56`.
- `test_subtotal_is_not_the_total`: a Subtotal line is not used as the total.
- `test_ocr_punctuation_before_total`: totals prefixed by OCR noise (`! Total`, `, Total`) from samples 04 and 05.
- `test_total_mentioned_in_prose_does_not_win`: a `Total` mentioned mid-sentence does not beat the labeled total line.
- `test_letters_before_total_are_not_skipped`: a letter fragment (`nay Total`) is not treated as the total label.

## Limits

From `analysis.md`: these results come from 8 synthetic documents, one template family and one OCR engine. They show failure modes, not production accuracy.

The date parser assumes day-first (DD/MM/YYYY) for numeric dates, matching the generator. Confirm this against your real documents before using the system.
