"""Continuity-aware curve extraction from a single grayscale well-log track.

Input is a 2-D sequence of grayscale intensities (0=black, 255=white).
The extractor uses dynamic programming to find a dark, smooth path. It is
intentionally conservative: missing/ambiguous rows are reported as gaps.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class Trace:
    points: list[tuple[int, int]]
    confidence: float
    mean_cost: float

def trace_curve(image: Sequence[Sequence[float]], *, max_step: int = 4,
                smoothness: float = 2.0, darkness_weight: float = 1.0,
                min_confidence: float = 0.0) -> Trace:
    if not image or not image[0]:
        raise ValueError("image must be a non-empty rectangular matrix")
    width = len(image[0])
    if any(len(row) != width for row in image):
        raise ValueError("image rows must have equal width")
    if max_step < 0 or smoothness < 0:
        raise ValueError("max_step and smoothness must be non-negative")
    # Cost favors dark pixels while penalizing abrupt lateral movement.
    costs = [[darkness_weight * (float(v) / 255.0) for v in row] for row in image]
    dp = [row[:] for row in costs]
    back: list[list[int]] = [[-1] * width for _ in image]
    for y in range(1, len(image)):
        for x in range(width):
            lo, hi = max(0, x-max_step), min(width, x+max_step+1)
            best_prev = min(range(lo, hi),
                            key=lambda px: dp[y-1][px] + smoothness * (x-px)**2)
            dp[y][x] += dp[y-1][best_prev] + smoothness * (x-best_prev)**2
            back[y][x] = best_prev
    x = min(range(width), key=lambda px: dp[-1][px])
    points = [(x, len(image)-1)]
    for y in range(len(image)-1, 0, -1):
        x = back[y][x]
        points.append((x, y-1))
    points.reverse()
    mean_cost = dp[-1][points[-1][0]] / len(image)
    # Confidence is relative darkness-vs-midgray, clamped to [0,1].
    confidence = max(0.0, min(1.0, 1.0 - mean_cost / max(1.0, darkness_weight)))
    if confidence < min_confidence:
        return Trace([], confidence, mean_cost)
    return Trace(points, confidence, mean_cost)
