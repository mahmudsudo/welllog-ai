# WellLog AI — scanned well-log curve tracing

A reproducible computer-vision baseline and submission utility for the ROGII Wellbore Curves Recognition competition.

## Competition task
Return each annotated curve as a separate polyline in source-image pixel coordinates. This is not ordinary segmentation: curves must remain distinct and continuous across long scans. The official Curve-PQ metric matches predicted and annotated curves within a 4-pixel tolerance, with one-to-one matching in 1,600-row windows. Official competition: https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing

## Current implementation
- Deterministic grayscale/local-contrast evidence extraction.
- Continuity-constrained dynamic-programming path tracing inside caller-specified track ROIs.
- Iterative suppression for additional curves.
- JSON polyline output and optional QA overlay.
- Official-format submission builder: one CSV row per sample ID, compact JSON curves field, zipped as submission.csv.zip.
- Validation of IDs, coordinate bounds, curve count and point-count limits.

This is a classical CV baseline, not a trained multi-curve model. No competitive score is claimed until evaluated against the official public validation set using the supplied metric.py.

## Setup and tests
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Trace a scan
```bash
python -m welllog.trace path/to/well.png --track 120:280 --curves 1 --output outputs/traces.json --overlay outputs/overlay.png
```
Track boundaries are manual pixel x-ranges. Long tracks are processed in overlapping 1,664-row windows with a 64-row seam and a 1,600-row stride, keeping DP memory bounded while anchoring each new window to the prior path. Tune --window-size and --overlap only with validation. Use the overlay for human QA; an attractive overlay is not a metric score.


## Batch inference

Create a manifest keyed by the exact sample IDs. Each entry contains an image path, manual track x-ranges, and optionally the number of curves per track:

```json
{
  "well-001": {
    "image": "well-001.png",
    "tracks": [[120, 280], [410, 590]],
    "curves_per_track": 2
  }
}
```

Then run:

```bash
welllog-batch --manifest wells.json --image-root /path/to/test/images --output outputs/predictions.json
welllog-submit --sample /path/to/sample_submission.csv --predictions outputs/predictions.json --output submission.csv.zip
```

This batch runner does not infer track boundaries automatically. The manifest must be created from the image layout or supplied annotations; validate every ROI and inspect representative overlays before submitting.

## Build the official submission
The submission builder expects a JSON object keyed by exact IDs from Kaggle sample_submission.csv. Each value is a list of curves; each curve is a list of [x, y] pairs. Use null between disconnected segments.
```bash
python -m welllog.submission --sample /path/sample_submission.csv --predictions outputs/predictions.json --output submission.csv.zip
```
Wells without predictions are included with empty arrays, preserving sample ID order. The ZIP contains exactly one file named submission.csv.

## Data and reproducibility
Download competition data only through the authorized Kaggle competition/dataset interface. The dataset is for competition participation, academic research and education; do not reuse it commercially or commit scans/annotations. Keep data outside Git. Record dataset version, validation split, model/configuration and exact Curve-PQ score for every experiment. Install optional evaluation dependencies with `pip install -e ".[eval]"`. Then run `welllog-validate --truth train_curves_b12.csv --predictions submission.csv.zip --metric-dir /path/to/official/tools`. The metric directory must contain the official `metric.py` and its required native dependencies. Do not report a score unless the official evaluator produced it.

## Known limitations
- Track ROIs are manual; automatic track/curve detection is not implemented.
- Dark-curve assumptions can fail on colored, dashed, dotted, filled or low-contrast traces.
- Greedy curve suppression is not a learned instance-linking method and can fragment or merge overlapping paths.
- No official dataset score is claimed yet.
