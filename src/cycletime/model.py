"""Train, evaluate, persist and apply the cycle-time model."""
from __future__ import annotations

import warnings
from typing import Optional

import joblib
import numpy as np
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_predict

from . import dataset as _dataset
from . import features as _features

NOMINAL_FEED = 12000.0  # mm/min, used only for the physics baseline


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    abs_err = np.abs(err)
    denom = np.maximum(np.abs(y_true), 1e-9)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "MAE": float(abs_err.mean()),
        "MAPE": float((abs_err / denom).mean() * 100.0),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "R2": float(r2),
    }


def _candidates() -> dict:
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1),
        "gradient_boosting": HistGradientBoostingRegressor(
            random_state=42),
    }


class CycleTimeModel:
    """Wraps a scikit-learn regressor plus the feature spec it was trained on."""

    def __init__(self, estimator=None, feature_names: Optional[list[str]] = None,
                 groups: Optional[dict[str, list[str]]] = None):
        self.estimator = estimator
        self.feature_names = feature_names
        self.groups = groups
        self.metrics: dict = {}
        self.algorithm: Optional[str] = None
        self.importances: dict[str, float] = {}

    # -- training -----------------------------------------------------------
    def train(self, X: np.ndarray, y: np.ndarray, feature_names: list[str],
              *, groups: Optional[dict[str, list[str]]] = None) -> dict:
        """Fit the best candidate (chosen by CV MAE) on all data.

        Returns the cross-validated metrics. With too few samples for k-fold,
        it still fits but reports training-set metrics with a warning.
        """
        n = len(y)
        if n < 5:
            raise ValueError(f"need at least 5 samples to train, got {n}")
        self.feature_names = feature_names
        self.groups = groups
        folds = min(5, n)
        cv_ok = n >= 5 and folds >= 2

        best_name, best_mae, best_metrics = None, np.inf, {}
        for name, est in _candidates().items():
            if cv_ok:
                kf = KFold(n_splits=folds, shuffle=True, random_state=42)
                pred = cross_val_predict(est, X, y, cv=kf)
                m = _metrics(y, pred)
            else:
                est.fit(X, y)
                m = _metrics(y, est.predict(X))
            if m["MAE"] < best_mae:
                best_name, best_mae, best_metrics = name, m["MAE"], m

        self.algorithm = best_name
        self.estimator = _candidates()[best_name]
        self.estimator.fit(X, y)
        self.metrics = best_metrics
        self._compute_importances(X, y)
        if not cv_ok:
            warnings.warn(
                f"only {n} samples — metrics are training-set, not cross-"
                "validated; collect more data for a reliable estimate")
            self.metrics["cross_validated"] = False
        else:
            self.metrics["cross_validated"] = True
        self.metrics["n_samples"] = n
        self.metrics["algorithm"] = best_name
        return self.metrics

    # -- inference ----------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("model is not trained/loaded")
        return self.estimator.predict(X)

    def predict_files(self, paths: list[str]) -> list[float]:
        rows = []
        for p in paths:
            feats = _features.extract_features(p, self.groups)
            rows.append(_dataset.features_to_row(feats, self.feature_names))
        return [float(v) for v in self.predict(np.array(rows, dtype=float))]

    def _compute_importances(self, X: np.ndarray, y: np.ndarray) -> None:
        """Store feature importances — native for trees, permutation otherwise."""
        imp = getattr(self.estimator, "feature_importances_", None)
        if imp is None:
            try:
                imp = permutation_importance(
                    self.estimator, X, y, n_repeats=5,
                    random_state=42).importances_mean
            except Exception:
                self.importances = {}
                return
        self.importances = dict(sorted(
            zip(self.feature_names, (float(i) for i in imp)),
            key=lambda kv: kv[1], reverse=True))

    def feature_importance(self) -> dict[str, float]:
        return self.importances

    # -- persistence --------------------------------------------------------
    def save(self, path: str) -> None:
        joblib.dump({
            "estimator": self.estimator,
            "feature_names": self.feature_names,
            "groups": self.groups,
            "metrics": self.metrics,
            "algorithm": self.algorithm,
            "importances": self.importances,
            "version": 1,
        }, path)

    @classmethod
    def load(cls, path: str) -> "CycleTimeModel":
        blob = joblib.load(path)
        m = cls(blob["estimator"], blob["feature_names"], blob.get("groups"))
        m.metrics = blob.get("metrics", {})
        m.algorithm = blob.get("algorithm")
        m.importances = blob.get("importances", {})
        return m


def baseline_minutes(X: np.ndarray, feature_names: list[str],
                     feed: float = NOMINAL_FEED) -> np.ndarray:
    """Physics baseline: cut_length / nominal feed. For comparison only."""
    idx = feature_names.index("cut_length")
    return X[:, idx] / feed
