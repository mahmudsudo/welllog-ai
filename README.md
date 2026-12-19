# WellLog AI — scanned well-log curve tracing

A reproducible computer-vision pipeline for turning scanned raster well logs into continuous curve polylines. The competition target is the ROGII Wellbore Curves Recognition task, evaluated with Curve-PQ against professional annotations.

## Approach
1. Load the competition image and preserve original pixel coordinates.
2. Detect track boundaries and remove grid/text interference conservatively.
3. Extract candidate curve pixels with color/contrast and morphology features.
4. Link candidates into continuous polylines using continuity, slope, and gap penalties.
5. Export the exact competition submission schema and render overlays for QA.

The pipeline must not invent curves to fill ambiguous regions. Keep model inference, post-processing, and evaluation reproducible.

## Competition data
Competition data is subject to Kaggle's terms and competition-specific use restrictions. Do not commit source images, annotations, or derived private data. Download data through the authorized Kaggle competition interface.

## Current baseline

The repository includes a deterministic dynamic-programming tracer and a CLI that exports pixel-coordinate polylines as JSON. The current baseline assumes a dark curve on a light track; it is not a trained multi-curve model and must be validated against official competition data before claiming a score.

```bash
pip install -e . pytest Pillow
python -m welllog.cli path/to/track.png --max-step 4 --smoothness 2 --output trace.json
```

The `welllog.trace_curve(matrix)` API accepts a rectangular grayscale matrix (0=black, 255=white) and returns points, confidence, and mean path cost.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducibility
- Fixed seeds and explicit configuration.
- Separate train/inference/post-processing commands.
- Save per-image overlays and intermediate masks.
- Record validation metrics and exact dataset version.

## Status
Initial project scaffold. Final submission must be tested against the official Curve-PQ metric and the official Kaggle submission schema.
