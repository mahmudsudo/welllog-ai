"""Build the official ROGII Curve-PQ CSV/ZIP from per-well polyline predictions."""
from __future__ import annotations
import argparse, csv, io, json, math, zipfile
from pathlib import Path

def normalize_curves(value, well_id):
    if value is None: return []
    if not isinstance(value, list): raise ValueError(f"{well_id}: curves must be a list")
    if len(value) > 300: raise ValueError(f"{well_id}: more than 300 curves")
    output, count = [], 0
    for ci, curve in enumerate(value):
        if not isinstance(curve, list): raise ValueError(f"{well_id}: curve {ci} must be a list")
        points = []
        curve_length = 0.0
        previous = None
        for point in curve:
            if point is None:
                points.append(None); previous = None; continue
            if isinstance(point, dict): x, y = point.get("x"), point.get("y")
            elif isinstance(point, (list, tuple)) and len(point) == 2: x, y = point
            else: raise ValueError(f"{well_id}: invalid point in curve {ci}")
            if isinstance(x, bool) or isinstance(y, bool): raise ValueError(f"{well_id}: boolean coordinate")
            try: xi, yi = int(x), int(y)
            except (TypeError, ValueError) as exc: raise ValueError(f"{well_id}: coordinates must be integers") from exc
            if xi != x or yi != y or min(xi, yi) < 0 or max(xi, yi) > 1_000_000:
                raise ValueError(f"{well_id}: coordinates must be whole pixels in [0, 1000000]")
            if previous is not None:
                curve_length += math.hypot(xi - previous[0], yi - previous[1])
                if curve_length > 2_000_000:
                    raise ValueError(f"{well_id}: curve {ci} exceeds 2 million pixels")
            points.append([xi, yi]); previous = (xi, yi); count += 1
        output.append(points)
    if count > 5_000_000: raise ValueError(f"{well_id}: more than 5 million points")
    return output

def build_submission(sample_csv, predictions_json, output_zip):
    predictions = json.loads(Path(predictions_json).read_text(encoding="utf-8"))
    if not isinstance(predictions, dict): raise ValueError("predictions JSON must be an object keyed by well id")
    seen, rows, nonempty = set(), 0, 0
    Path(output_zip).parent.mkdir(parents=True, exist_ok=True)
    with open(sample_csv, newline="", encoding="utf-8") as src:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "id" not in reader.fieldnames: raise ValueError("sample must contain id column")
        buffer = io.StringIO(newline=""); writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["id", "curves"])
        for row in reader:
            wid = str(row["id"])
            if wid in seen: raise ValueError(f"duplicate sample id: {wid}")
            seen.add(wid); curves = normalize_curves(predictions.get(wid, []), wid)
            nonempty += bool(curves); writer.writerow([wid, json.dumps(curves, separators=(",", ":"))]); rows += 1
    unknown = set(predictions) - seen
    if unknown: raise ValueError(f"prediction IDs not in sample_submission: {sorted(unknown)[:5]}")
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("submission.csv", buffer.getvalue())
    return {"rows": rows, "wells_with_predictions": nonempty, "empty_wells": rows - nonempty}

def main():
    parser = argparse.ArgumentParser(description="Create ROGII submission.csv.zip from per-well curve JSON")
    parser.add_argument("--sample", required=True); parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default="submission.csv.zip"); args = parser.parse_args()
    stats = build_submission(args.sample, args.predictions, args.output)
    print(f"Wrote {args.output}: {stats['rows']} wells, {stats['wells_with_predictions']} non-empty")

if __name__ == "__main__": main()
