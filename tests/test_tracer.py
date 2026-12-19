import pytest
from welllog.tracer import trace_curve

def test_tracks_dark_curve_through_noise():
    img = [[230] * 12 for _ in range(8)]
    for y in range(8):
        img[y][3 + (y // 3)] = 10
    result = trace_curve(img, max_step=2)
    assert len(result.points) == 8
    assert all(abs(x - (3 + (y // 3))) <= 1 for x, y in result.points)
    assert 0 <= result.confidence <= 1

def test_rejects_ragged_image():
    with pytest.raises(ValueError):
        trace_curve([[1, 2], [3]])

def test_rejects_low_confidence():
    result = trace_curve([[240] * 5 for _ in range(4)], min_confidence=.9)
    assert result.points == []
