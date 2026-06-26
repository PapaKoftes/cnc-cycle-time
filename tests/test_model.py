import numpy as np

from cycletime import dataset, model
from helpers import make_dxf


def _labeled_dataset(tmp_path, n=30):
    dxfdir = tmp_path / "dxfs"
    dxfdir.mkdir()
    rows = ["filename,duration"]
    for i in range(1, n + 1):
        make_dxf(dxfdir / f"p{i}.dxf", squares=i, drills=i % 4)
        minutes = 2.0 + 1.5 * i          # strong, learnable signal
        rows.append(f"p{i}.dxf,{minutes}")
    csv = tmp_path / "d.csv"
    csv.write_text("\n".join(rows))
    return dataset.build_dataset(str(dxfdir), str(csv))


def test_train_learns_signal(tmp_path):
    data = _labeled_dataset(tmp_path)
    m = model.CycleTimeModel()
    metrics = m.train(data.X, data.y, data.feature_names)
    assert metrics["cross_validated"] is True
    assert metrics["R2"] > 0.5
    assert metrics["MAE"] < 10
    assert metrics["algorithm"] in ("random_forest", "gradient_boosting")


def test_save_load_roundtrip(tmp_path):
    data = _labeled_dataset(tmp_path)
    m = model.CycleTimeModel()
    m.train(data.X, data.y, data.feature_names)
    before = m.predict(data.X)
    path = tmp_path / "m.joblib"
    m.save(str(path))
    loaded = model.CycleTimeModel.load(str(path))
    after = loaded.predict(data.X)
    assert np.allclose(before, after)
    assert loaded.feature_names == data.feature_names


def test_predict_files(tmp_path):
    data = _labeled_dataset(tmp_path)
    m = model.CycleTimeModel()
    m.train(data.X, data.y, data.feature_names)
    p = make_dxf(tmp_path / "new.dxf", squares=10)
    pred = m.predict_files([p])
    assert len(pred) == 1 and pred[0] > 0


def test_too_few_samples_raises(tmp_path):
    data = _labeled_dataset(tmp_path, n=4)
    m = model.CycleTimeModel()
    try:
        m.train(data.X, data.y, data.feature_names)
        assert False, "should have raised"
    except ValueError:
        pass


def test_baseline(tmp_path):
    data = _labeled_dataset(tmp_path, n=10)
    base = model.baseline_minutes(data.X, data.feature_names)
    assert (base >= 0).all()
