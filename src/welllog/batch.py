"""Run the classical tracer over a manifest of wells and track ROIs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from .trace import trace_image


def run_manifest(manifest_path: str, image_root: str, output_path: str,
                 window_size: int = 1664, overlap: int = 64, max_step: int = 8) -> dict:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object keyed by sample id")
    root = Path(image_root)
    predictions = {}
    for well_id, config in manifest.items():
        if not isinstance(config, dict) or "image" not in config or "tracks" not in config:
            raise ValueError(f"{well_id}: each entry needs image and tracks")
        image_path = Path(config["image"])
        if not image_path.is_absolute():
            image_path = root / image_path
        tracks = config["tracks"]
        if not isinstance(tracks, list) or not tracks:
            raise ValueError(f"{well_id}: tracks must be a non-empty list of [x0, x1]")
        normalized_tracks = []
        for roi in tracks:
            if not isinstance(roi, list) or len(roi) != 2:
                raise ValueError(f"{well_id}: invalid track ROI {roi!r}")
            normalized_tracks.append((int(roi[0]), int(roi[1])))
        result = trace_image(str(image_path), normalized_tracks,
                             int(config.get("curves_per_track", 1)), max_step,
                             window_size, overlap)
        predictions[str(well_id)] = [
            curve["points"]
            for track in result["tracks"]
            for curve in track["curves"]
        ]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(predictions, separators=(",", ":")), encoding="utf-8")
    return {"wells": len(predictions), "curves": sum(len(v) for v in predictions.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace wells from a JSON manifest of image paths and track ROIs")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--output", default="outputs/predictions.json")
    parser.add_argument("--window-size", type=int, default=1664)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--max-step", type=int, default=8)
    args = parser.parse_args()
    stats = run_manifest(args.manifest, args.image_root, args.output,
                         args.window_size, args.overlap, args.max_step)
    print(f"Wrote {args.output}: {stats['wells']} wells, {stats['curves']} curves")


if __name__ == "__main__":
    main()
