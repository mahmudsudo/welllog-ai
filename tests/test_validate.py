import sys
import types
import pytest

pd = pytest.importorskip("pandas")
from welllog.validate import score_with_official_metric


def test_calls_official_metric_with_string_ids_and_public_usage(tmp_path, monkeypatch):
    truth = tmp_path / "truth.csv"
    pred = tmp_path / "pred.csv"
    truth.write_text('id,curves,zone\n001,"[]","[]"\n')
    pred.write_text('id,curves\n001,"[]"\n')
    fake = types.SimpleNamespace(score=lambda a, b, key: (1.0 if a["Usage"].iloc[0] == "Public" and key == "id" else 0.0))
    monkeypatch.setitem(sys.modules, "metric", fake)
    assert score_with_official_metric(str(truth), str(pred), str(tmp_path)) == 1.0
