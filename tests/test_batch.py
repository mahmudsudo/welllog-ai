import json
from welllog import batch


def test_manifest_flattens_track_curves_and_writes_json(tmp_path, monkeypatch):
    image = tmp_path / "well.png"
    image.write_bytes(b"placeholder")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"well-1": {"image": "well.png", "tracks": [[10, 30], [40, 60]]}}))
    def fake_trace(path, tracks, curves, max_step, window_size, overlap):
        return {"tracks": [{"curves": [{"points": [[10, 0], [11, 1]]}]},
                           {"curves": [{"points": [[40, 0], [41, 1]]}]}]}
    monkeypatch.setattr(batch, "trace_image", fake_trace)
    output = tmp_path / "predictions.json"
    stats = batch.run_manifest(str(manifest), str(tmp_path), str(output))
    assert stats == {"wells": 1, "curves": 2}
    assert json.loads(output.read_text()) == {"well-1": [[[10, 0], [11, 1]], [[40, 0], [41, 1]]]}
