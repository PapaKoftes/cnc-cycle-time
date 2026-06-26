from cycletime import dataset
from helpers import make_dxf


def test_normalize_job():
    assert dataset.normalize_job("Part_A.DXF") == "part_a"
    assert dataset.normalize_job("job1.iso") == "job1"
    assert dataset.normalize_job(r"C:\x\Film_01.dxf") == "film_01"


def test_load_durations_duration_column(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("filename,actual time (mins)\nA.dxf,12.5\nB.dxf,8\n")
    d = dataset.load_durations(str(csv))
    assert d == {"a": 12.5, "b": 8.0}


def test_load_durations_start_end(tmp_path):
    csv = tmp_path / "rtdb.csv"
    csv.write_text("Program,StartTime,EndTime\n"
                   "job1.iso,10:00:00,10:15:00\n"
                   "job2.iso,23:50:00,00:05:00\n")   # crosses midnight
    d = dataset.load_durations(str(csv))
    assert abs(d["job1"] - 15.0) < 1e-6
    assert abs(d["job2"] - 15.0) < 1e-6


def test_load_durations_averages_duplicates(tmp_path):
    csv = tmp_path / "dup.csv"
    csv.write_text("filename,duration\nA.dxf,10\nA.dxf,20\n")
    d = dataset.load_durations(str(csv))
    assert d["a"] == 15.0


def test_build_dataset_matches(tmp_path):
    dxfdir = tmp_path / "dxfs"
    dxfdir.mkdir()
    make_dxf(dxfdir / "A.dxf", squares=1)
    make_dxf(dxfdir / "B.dxf", squares=2)
    make_dxf(dxfdir / "C.dxf", squares=3)   # no label
    csv = tmp_path / "d.csv"
    csv.write_text("filename,duration\nA.dxf,5\nB.dxf,9\nZ.dxf,99\n")
    data = dataset.build_dataset(str(dxfdir), str(csv))
    assert data.matched == 2
    assert data.n_dxf == 3
    assert "C.dxf" in data.unmatched_dxf
    assert "z" in data.unmatched_labels
    assert data.X.shape[0] == 2
