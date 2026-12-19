# WellLog AI — scanned well-log curve tracing

A reproducible computer-vision pipeline for turning scanned raster well logs into continuous curve polylines. The competition target is the ROGII Wellbore Curves Recognition task, evaluated with Curve-PQ against professional annotations.

## Current baseline

The repository contains a deterministic grayscale image pipeline:
1. Load a raster image and preserve original pixel coordinates.
2. Extract dark curve evidence using local contrast.
3. Suppress long horizontal grid strokes.
4. Trace continuous paths with dynamic programming and bounded slope changes.
5. Export polylines as JSON and optionally render a visual QA overlay.

This is a classical CV baseline, not a trained multi-curve model. It assumes dark curves on a light background and must be validated against the official competition dataset before any score or accuracy claim.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Run

Track coordinates are pixel columns in the original image. Repeat --track for multiple tracks.

```bash
python -m welllog.trace path/to/well-log.png \
  --track 120:280 \
  --track 310:470 \
  --curves 1 \
  --max-step 8 \
  --output outputs/traces.json \
  --overlay outputs/overlay.png
```

The JSON contains image dimensions, track ranges, curve IDs, pixel-coordinate points, and a mean evidence confidence score. The overlay is intended for human QA; it is not a competition submission file unless the official schema explicitly accepts it.

## API

```python
from welllog.trace import load_gray, trace_track, render_overlay

gray = load_gray("well-log.png")
curves = trace_track(gray, x0=120, x1=280, curves=1)
```

## Competition data and claims

Competition data is subject to Kaggle's terms and competition-specific use restrictions. Download data through the authorized competition interface. Do not commit source images, annotations, or derived private data. No Curve-PQ score is claimed until the official validation set and evaluator have been run.

## Known limitations

- Track boundaries are supplied manually; automatic track detection is not implemented.
- The current evidence model is tuned for dark curves on light paper.
- Text, vertical grid lines, overlapping curves, and broken/low-contrast traces can cause errors.
- Confidence is raw local image evidence, not a calibrated probability.
- Multiple-curve extraction uses iterative suppression and needs validation against annotated examples.

## Reproducibility

- Deterministic algorithm and explicit CLI parameters.
- Pixel coordinates remain in the original image coordinate system.
- Synthetic regression tests cover path accuracy, invalid ROIs, and overlay rendering.
- Keep dataset version, validation configuration, and evaluator output with any reported metric.
