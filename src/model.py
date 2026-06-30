# src/model.py
# ScreenDetector: soft-voting ensemble of SVM (RBF) + Logistic Regression.

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model.pkl"


def _svm_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, class_weight="balanced", random_state=42)),
    ])


def _lr_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=2000,
                                   class_weight="balanced", random_state=42)),
    ])


class ScreenDetector:
    """
    Soft-voting ensemble: P(screen) = 0.6 * SVM + 0.4 * LR.

    Usage
    -----
        det = ScreenDetector().fit(X, y)
        score = det.predict_proba(X)        # shape (N,) — P(screen)
        label, score = det.predict_single(feat_vec)
        det.save("model.pkl")
        det = ScreenDetector.load("model.pkl")
    """

    def __init__(self, svm_weight: float = 0.6, lr_weight: float = 0.4):
        self.svm_weight = svm_weight
        self.lr_weight  = lr_weight
        self._svm       = _svm_pipeline()
        self._lr        = _lr_pipeline()
        self._fitted    = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ScreenDetector":
        """Fit both classifiers. y: 0 = real, 1 = screen."""
        self._svm.fit(X, y)
        self._lr.fit(X, y)
        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(screen) for each row in X. Shape: (N,)."""
        self._check_fitted()
        if X.ndim == 1:
            X = X.reshape(1, -1)
        p = (self.svm_weight * self._svm.predict_proba(X)[:, 1] +
             self.lr_weight  * self._lr.predict_proba(X)[:, 1])
        return p / (self.svm_weight + self.lr_weight)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary labels (0 = real, 1 = screen) for each row in X."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def predict_single(self, x: np.ndarray,
                       threshold: float = 0.5) -> tuple[int, float]:
        """Predict one feature vector. Returns (label, score)."""
        score = float(self.predict_proba(x.reshape(1, -1))[0])
        return int(score >= threshold), score

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> None:
        """Save the fitted model to disk."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        print(f"[ScreenDetector] Saved -> {path}  ({path.stat().st_size / 1024:.1f} KB)")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "ScreenDetector":
        """Load a saved ScreenDetector from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No model at {path}. Run: python train.py")
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ScreenDetector, got {type(obj)}")
        return obj

    def benchmark_latency(self, x: np.ndarray, n_runs: int = 200) -> float:
        """Return mean classifier-only inference latency in ms."""
        self._check_fitted()
        x2d = x.reshape(1, -1)
        for _ in range(5):
            self.predict_proba(x2d)
        t = time.perf_counter()
        for _ in range(n_runs):
            self.predict_proba(x2d)
        return (time.perf_counter() - t) * 1000 / n_runs

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() or load() first.")

    def __repr__(self) -> str:
        return (f"ScreenDetector(svm_w={self.svm_weight}, lr_w={self.lr_weight}, "
                f"fitted={self._fitted})")
