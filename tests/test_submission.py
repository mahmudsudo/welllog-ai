import csv, json, zipfile
import pytest
from welllog.submission import build_submission

def test_builds_official_zip_in_sample_order(tmp_path):
    sample=tmp_path/"sample.csv"; sample.write_text("id,curves\n001,[]\n002,[]\n")
    pred=tmp_path/"pred.json"; pred.write_text(json.dumps({"002":[[[1,2],[3,4],None,[5,6]]]}))
    output=tmp_path/"submission.csv.zip"
    assert build_submission(sample,pred,output)=={"rows":2,"wells_with_predictions":1,"empty_wells":1}
    with zipfile.ZipFile(output) as z:
        rows=list(csv.DictReader(z.open("submission.csv").read().decode().splitlines()))
    assert [r["id"] for r in rows]==["001","002"]
    assert json.loads(rows[1]["curves"])==[[[1,2],[3,4],None,[5,6]]]

def test_rejects_unknown_ids(tmp_path):
    sample=tmp_path/"sample.csv"; sample.write_text("id,curves\n001,[]\n")
    pred=tmp_path/"pred.json"; pred.write_text('{"999":[]}')
    with pytest.raises(ValueError,match="not in sample"): build_submission(sample,pred,tmp_path/"out.zip")

def test_rejects_non_integer_points(tmp_path):
    sample=tmp_path/"sample.csv"; sample.write_text("id,curves\n001,[]\n")
    pred=tmp_path/"pred.json"; pred.write_text('{"001":[[[1.5,2]]]}')
    with pytest.raises(ValueError,match="whole pixels"): build_submission(sample,pred,tmp_path/"out.zip")

def test_rejects_curve_longer_than_official_limit(tmp_path):
    sample=tmp_path/"sample.csv"; sample.write_text("id,curves\n001,[]\n")
    pred=tmp_path/"pred.json"; pred.write_text('{"001":[[[0,0],[1000000,0],[0,0],[1000000,0]]]}')
    with pytest.raises(ValueError,match="2 million pixels"):
        build_submission(sample,pred,tmp_path/"out.zip")
