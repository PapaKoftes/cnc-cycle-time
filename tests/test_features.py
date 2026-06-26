from cycletime import features
from helpers import make_dxf


def test_basic_geometry(tmp_path):
    p = make_dxf(tmp_path / "a.dxf", squares=1, size=100, drills=3)
    f = features.extract_features(p)
    # one closed square of side 100 -> perimeter 400, area 10000
    assert abs(f["cut_length"] - 400) < 1e-6
    assert abs(f["enclosed_area"] - 10000) < 1e-6
    assert f["n_closed"] == 1
    assert f["n_point"] == 3
    assert f["n_lwpolyline"] == 1
    assert abs(f["bbox_w"] - 100) < 1e-6


def test_more_squares_more_length(tmp_path):
    one = features.extract_features(make_dxf(tmp_path / "1.dxf", squares=1))
    three = features.extract_features(make_dxf(tmp_path / "3.dxf", squares=3))
    assert three["cut_length"] > one["cut_length"]
    assert three["n_closed"] == 3
    assert three["rapid_length"] > 0


def test_group_features(tmp_path):
    p = make_dxf(tmp_path / "g.dxf", squares=2, layer="OUTER_cut")
    groups = {"perimeter": ["outer"]}
    names = features.feature_names(groups)
    assert "perimeter_length" in names
    f = features.extract_features(p, groups)
    assert f["perimeter_length"] > 0
    assert f["perimeter_area"] > 0
