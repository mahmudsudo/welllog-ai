"""Run the official competition metric against a local validation split."""
from __future__ import annotations
import argparse
import importlib
import sys
from pathlib import Path


def score_with_official_metric(truth_csv: str, predictions_csv: str, metric_dir: str) -> float:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError('Install evaluation dependencies with: pip install -e ".[eval]"') from exc
    metric_path = str(Path(metric_dir).resolve())
    if metric_path not in sys.path:
        sys.path.insert(0, metric_path)
    metric = importlib.import_module("metric")
    truth = pd.read_csv(truth_csv, dtype={"id": str})
    predictions = pd.read_csv(predictions_csv, dtype={"id": str})
    for frame, name in ((truth, "truth"), (predictions, "predictions")):
        if "id" not in frame.columns or "curves" not in frame.columns:
            raise ValueError(f"{name} CSV must contain id and curves columns")
    if "Usage" not in truth.columns:
        truth["Usage"] = "Public"
    score = metric.score(truth, predictions, "id")
    return float(score)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a ROGII validation CSV with the official metric.py")
    parser.add_argument("--truth", required=True, help="Annotated validation CSV, e.g. train_curves_b12.csv")
    parser.add_argument("--predictions", required=True, help="Generated predictions CSV or submission ZIP")
    parser.add_argument("--metric-dir", required=True, help="Directory containing official metric.py and native dependencies")
    args = parser.parse_args()
    print(f"Curve-PQ: {score_with_official_metric(args.truth, args.predictions, args.metric_dir):.6f}")


if __name__ == "__main__":
    main()
