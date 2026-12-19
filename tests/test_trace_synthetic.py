import numpy as np
import pytest

from welllog.trace import render_overlay, trace_track


def _synthetic_log(height=180, width=120):
    image = np.full((height, width), 245, dtype=np.uint8)
    for y in range(height):
        x = int(55 + 12 * np.sin(y / 24))
        image[y, max(0, x - 1):x + 2] = 25
    image[30::30, :] = 205
    return image


def test_trace_follows_synthetic_curve_and_preserves_global_coordinates():
    image = _synthetic_log()
    curves = trace_track(image, 20, 100)
    assert len(curves) == 1
    points = np.asarray(curves[0]["points"])
    expected = np.asarray([55 + 12 * np.sin(y / 24) for y in range(image.shape[0])])
    assert points.shape == (image.shape[0], 2)
    assert np.mean(np.abs(points[:, 0] - expected)) < 4
    assert np.array_equal(points[:, 1], np.arange(image.shape[0]))
    assert curves[0]["mean_confidence"] > 0


def test_invalid_roi_and_curve_count_are_rejected():
    image = _synthetic_log()
    with pytest.raises(ValueError):
        trace_track(image, 40, 40)
    with pytest.raises(ValueError):
        trace_track(image, 10, 90, curves=0)


def test_overlay_renders_trace_on_original_image():
    image = _synthetic_log()
    curves = trace_track(image, 20, 100)
    overlay = render_overlay(image, {"tracks": [{"curves": curves}]})
    assert overlay.shape == (image.shape[0], image.shape[1], 3)
    x, y = curves[0]["points"][80]
    assert not np.array_equal(overlay[y, x], np.repeat(image[y, x], 3))
