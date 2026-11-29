"""Shared paths, features, QWK metric, and the optimized rounder."""
import os
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
OUT_DIR = os.path.join(REPO_ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

BASE_FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]
ENG_FEATURES = ["bound_so2", "alcohol_density", "sulphate_alcohol", "total_acidity"]
ALL_FEATURES = BASE_FEATURES + ENG_FEATURES
TARGET = "quality"
LABELS = [3, 4, 5, 6, 7, 8]


def data_path(name):
    p = os.path.join(DATA_DIR, name)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} not found. Download the competition data from the Kaggle Data tab "
            f"and place train.csv / test.csv / sample_submission.csv in {DATA_DIR}/"
        )
    return p


def add_features(df):
    """Chemistry-informed engineered features (safe monotonic/interaction terms)."""
    d = df.copy()
    eps = 1e-6
    d["bound_so2"] = d["total sulfur dioxide"] - d["free sulfur dioxide"]
    d["alcohol_density"] = d["alcohol"] / (d["density"] + eps)
    d["sulphate_alcohol"] = d["sulphates"] * d["alcohol"]
    d["total_acidity"] = d["fixed acidity"] + d["volatile acidity"] + d["citric acid"]
    return d


def qwk(y_true, y_pred):
    return cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=LABELS)


class OptimizedRounder:
    """Learn cut points on a continuous score that maximize QWK (Nelder-Mead)."""
    def __init__(self, labels=LABELS):
        self.labels = np.asarray(labels)
        self.coef_ = np.arange(labels[0] + 0.5, labels[-1], 1.0)

    def _apply(self, x, coef):
        return self.labels[np.digitize(x, np.sort(coef))]

    def fit(self, x, y):
        res = minimize(lambda c: -qwk(y, self._apply(x, c)), self.coef_,
                       method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 3000})
        self.coef_ = res.x
        return self

    def predict(self, x):
        return self._apply(x, self.coef_)
