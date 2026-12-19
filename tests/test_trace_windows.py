import numpy as np
import pytest

from welllog.trace import trace_track


def test_long_curve_is_traced_across_overlapping_windows():
    height, width = 3600, 120
    gray = np.full((height, width), 245, dtype=np.uint8)
    expected = []
    for y in range(height):
        x = 48 + int(9 * np.sin(y / 230))
        gray[y, x] = 15
        expected.append(x)

    result = trace_track(gray, 0, width, curves=1, max_step=3,
                         window_size=512, overlap=32)[0]
    points = result["points"]
    assert len(points) == height
    assert [point[1] for point in points] == list(range(height))
    errors = [abs(point[0] - expected[point[1]]) for point in points]
    assert float(np.mean(errors)) < 2.5


def test_invalid_window_configuration_is_rejected():
    image = np.full((20, 40), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="window_size"):
        trace_track(image, 0, 40, window_size=32, overlap=32)
