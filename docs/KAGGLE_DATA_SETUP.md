# Kaggle data and evaluation setup

## 1. Attach the official inputs

Accept the competition rules on Kaggle, then open a Kaggle Notebook and add the competition's public train, test and tools datasets from the notebook's Add Data panel. The competition's Code tab is disabled, so do not assume the data is available through a competition-download endpoint.

Keep the image files, CSV annotations and official metric tools in Kaggle's input area. Never commit them to this GitHub repository.

## 2. Install this repository

In a Kaggle Notebook:

```bash
!git clone https://github.com/mahmudsudo/welllog-ai.git
%cd /kaggle/working/welllog-ai
!pip install -e ".[eval]" -r requirements.txt
```

Locate the attached files using:

```bash
!find /kaggle/input -maxdepth 4 -type f | head -100
```

The exact folder names depend on which public datasets you attach. Identify:
- test images;
- sample_submission.csv;
- the annotated public validation CSV (for example train_curves_b12.csv);
- official tools/metric.py and its dependencies.

## 3. Build and inspect predictions

The current classical tracer needs an explicit track manifest with pixel x-ranges. Create a JSON manifest keyed by sample ID; see the example in the main README. Run batch inference, inspect overlays, and then serialize to the official ZIP format.

```bash
welllog-batch --manifest wells.json --image-root /kaggle/input/TEST_DATA --output predictions.json
welllog-submit --sample /kaggle/input/TEST_DATA/sample_submission.csv --predictions predictions.json --output submission.csv.zip
```

## 4. Score before submitting

Run the official metric on a public validation split before claiming performance:

```bash
welllog-validate --truth /kaggle/input/TRAIN_DATA/train_curves_b12.csv --predictions submission.csv.zip --metric-dir /kaggle/input/TOOLS
```

Replace the example paths with the actual attached dataset paths. Record the exact metric output, dataset version and manifest/configuration.

## Important limitation

This repository now has a tested classical path tracer, batch runner, submission serializer and official-metric adapter. It does not yet contain a trained instance-segmentation model or automatic test-track detection. The manifest requires manually defined track ROIs, and no official Curve-PQ score has been measured. Do not submit this baseline as competitive without a validation run.
