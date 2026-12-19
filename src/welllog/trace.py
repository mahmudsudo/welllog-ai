"""Baseline curve tracing for tall raster well logs.

The algorithm traces x as a function of depth-row y inside a caller-specified
track ROI. It uses image evidence plus a continuity-constrained dynamic
programming path. It is intentionally conservative and emits confidence
scores so uncertain segments can be reviewed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image


def load_gray(path: str | Path) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def evidence_map(gray: np.ndarray) -> np.ndarray:
    """Return a float evidence map where likely curve pixels score highly."""
    # Local contrast helps when scans have uneven paper/background intensity.
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=17, sigmaY=17)
    dark = np.clip((background.astype(np.float32) - gray.astype(np.float32) - 5) / 55, 0, 1)
    # Suppress long horizontal grid strokes while preserving short curve segments.
    binary = (dark > 0.22).astype(np.uint8) * 255
    kernel_w = max(25, gray.shape[1] // 5)
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1)),
    )
    grid = cv2.dilate(horizontal, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))
    evidence = dark * (1.0 - (grid.astype(np.float32) / 255.0))
    # A mild blur bridges antialiasing without joining distant marks.
    return cv2.GaussianBlur(evidence, (3, 3), 0.6)


def _best_path(score: np.ndarray, max_step: int = 8,
               slope_penalty: float = 0.035, start_x: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Find a high-evidence continuous path; score shape is depth x width."""
    height, width = score.shape
    if height == 0 or width == 0:
        raise ValueError("Empty track ROI")
    previous = score[0].astype(np.float32)
    if start_x is not None:
        previous -= 0.035 * np.abs(np.arange(width, dtype=np.float32) - int(start_x))
    back = np.zeros((height, width), dtype=np.uint16)
    x = np.arange(width)
    for y in range(1, height):
        best = np.full(width, -1e9, dtype=np.float32)
        best_prev = np.zeros(width, dtype=np.uint16)
        for delta in range(-max_step, max_step + 1):
            # Current x receives a transition from previous x = current x - delta.
            src = x - delta
            valid = (src >= 0) & (src < width)
            candidate = np.full(width, -1e9, dtype=np.float32)
            candidate[valid] = previous[src[valid]] - slope_penalty * abs(delta)
            better = candidate > best
            best[better] = candidate[better]
            best_prev[better] = src[better].astype(np.uint16)
        previous = best + score[y].astype(np.float32)
        back[y] = best_prev
    end_x = int(np.argmax(previous))
    path = np.empty(height, dtype=np.int32)
    path[-1] = end_x
    for y in range(height - 1, 0, -1):
        path[y - 1] = int(back[y, path[y]])
    confidence = score[np.arange(height), path]
    return path, confidence


def trace_track(gray: np.ndarray, x0: int, x1: int, curves: int = 1,
                max_step: int = 8, suppression_radius: int = 5,
                window_size: int = 1600, overlap: int = 64) -> list[dict]:
    if not (0 <= x0 < x1 <= gray.shape[1]):
        raise ValueError("Track ROI must satisfy 0 <= x0 < x1 <= image width")
    if curves < 1:
        raise ValueError("curves must be >= 1")
    if window_size < 2 or overlap < 0 or overlap >= window_size:
        raise ValueError("window_size must be >= 2 and overlap must be in [0, window_size)")
    roi = gray[:, x0:x1]
    height = roi.shape[0]
    stride = window_size - overlap
    points_by_curve: list[list[list[int]]] = [[] for _ in range(curves)]
    confidence_by_curve: list[list[float]] = [[] for _ in range(curves)]
    previous_by_curve: list[tuple[np.ndarray, int] | None] = [None] * curves

    # The official metric evaluates aligned 1,600-row windows. Chunking keeps
    # peak DP memory bounded for scans that exceed 100k rows. A 64-row overlap
    # and previous-window anchor reduce visible jumps at chunk boundaries.
    for window_index, y0 in enumerate(range(0, height, stride)):
        y1 = min(height, y0 + window_size)
        score = evidence_map(roi[y0:y1])
        for curve_index in range(curves):
            previous = previous_by_curve[curve_index]
            anchor_x = None
            if previous is not None:
                previous_path, previous_y0 = previous
                anchor_index = y0 - previous_y0
                if 0 <= anchor_index < len(previous_path):
                    anchor_x = int(previous_path[anchor_index])
            path, confidence = _best_path(score, max_step=max_step, start_x=anchor_x)
            emit_from = 0 if window_index == 0 else min(overlap, len(path))
            for local_y in range(emit_from, len(path)):
                points_by_curve[curve_index].append([int(path[local_y] + x0), int(y0 + local_y)])
                confidence_by_curve[curve_index].append(float(confidence[local_y]))
            previous_by_curve[curve_index] = (path, y0)
            for local_y, x in enumerate(path):
                left = max(0, int(x) - suppression_radius)
                right = min(score.shape[1], int(x) + suppression_radius + 1)
                score[local_y, left:right] = 0

    results = []
    for curve_index in range(curves):
        confidences = confidence_by_curve[curve_index]
        results.append({
            "curve_id": curve_index,
            "points": points_by_curve[curve_index],
            "mean_confidence": float(np.mean(confidences)) if confidences else 0.0,
        })
    return results

def trace_image(path: str | Path, tracks: Iterable[tuple[int, int]],
                curves_per_track: int = 1, max_step: int = 8,
                window_size: int = 1600, overlap: int = 64) -> dict:
    gray = load_gray(path)
    output_tracks = []
    for track_index, (x0, x1) in enumerate(tracks):
        output_tracks.append({
            "track_id": track_index,
            "x_range": [int(x0), int(x1)],
            "curves": trace_track(gray, x0, x1, curves_per_track, max_step,
                                  window_size=window_size, overlap=overlap),
        })
    return {
        "image": Path(path).name,
        "image_size": {"width": int(gray.shape[1]), "height": int(gray.shape[0])},
        "tracks": output_tracks,
    }


def render_overlay(gray: np.ndarray, result: dict) -> np.ndarray:
    """Render extracted polylines over a grayscale image for human QA."""
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    palette = [(40, 220, 120), (40, 170, 245), (220, 90, 220), (245, 210, 50)]
    for track in result.get("tracks", []):
        for curve in track.get("curves", []):
            points = np.asarray(curve.get("points", []), dtype=np.int32)
            if points.ndim == 2 and points.shape[0] >= 2 and points.shape[1] == 2:
                color = palette[int(curve.get("curve_id", 0)) % len(palette)]
                cv2.polylines(canvas, [points.reshape((-1, 1, 2))], False, color, 2, cv2.LINE_AA)
    return canvas


def parse_track(value: str) -> tuple[int, int]:
    try:
        left, right = value.split(":", 1)
        return int(left), int(right)
    except Exception as exc:
        raise argparse.ArgumentTypeError("Track must be X0:X1") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace well-log curves from a scanned image.")
    parser.add_argument("image", help="Input raster image")
    parser.add_argument("--track", action="append", type=parse_track, required=True,
                        help="Track ROI as pixel range X0:X1; may be repeated")
    parser.add_argument("--curves", type=int, default=1, help="Curves to extract per track")
    parser.add_argument("--max-step", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=1600)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--output", default="outputs/traces.json")
    parser.add_argument("--overlay", help="Optional QA overlay image path (PNG/JPEG)")
    args = parser.parse_args()
    result = trace_image(args.image, args.track, args.curves, args.max_step,
                         args.window_size, args.overlap)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, separators=(",", ":")))
    print(f"Wrote {output}")
    if args.overlay:
        overlay = render_overlay(load_gray(args.image), result)
        overlay_path = Path(args.overlay)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(overlay_path), overlay):
            raise RuntimeError(f"Could not write overlay to {overlay_path}")
        print(f"Wrote {overlay_path}")


if __name__ == "__main__":
    main()
