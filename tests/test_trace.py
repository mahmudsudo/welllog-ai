import numpy as np
import pytest

from welllog.trace import _best_path, trace_track


def test_dynamic_path_follows_synthetic_curve():
    height, width = 80, 60
    score = np.zeros((height, width), dtype=np.float32)
    expected = np.array([20 + (y // 10) for y in range(height)])
    score[np.arange(height), expected] = 1.0
    path, confidence = _best_path(score, max_step=2, slope_penalty=0.01)
    assert np.mean(np.abs(path - expected)) < 1.0
    assert confidence.mean() > 0.8


def test_invalid_track_roi():
    with pytest.raises(ValueError):
        trace_track(np.zeros((20, 30), dtype=np.uint8), 20, 10)
