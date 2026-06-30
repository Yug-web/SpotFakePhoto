# train.py
# Train the SpotFakePhoto detector and save model.pkl.
#
# Steps:
#   1. Collect image paths from dataset/real/ and dataset/screen/
#   2. Extract 11 features per image
#   3. 5-fold stratified cross-validation → honest accuracy estimate
#   4. Train final model on all data → save model.pkl
#
# Usage:
#   python train.py
#   python train.py --data_dir dataset --model_out model.pkl

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.features import extract_features_batch, FEATURE_NAMES
from src.model import ScreenDetector

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_data(data_dir: Path) -> tuple[list[str], np.ndarray]:
    paths, labels = [], []
    for label, subfolder in [(0, "real"), (1, "screen")]:
        folder = data_dir / subfolder
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")
        found = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
        if not found:
            raise ValueError(f"No images found in {folder}")
        paths.extend(str(p) for p in found)
        labels.extend([label] * len(found))
        print(f"  [{subfolder:>6}]  {len(found)} images")
    return paths, np.array(labels, dtype=int)


def print_feature_table(X: np.ndarray, y: np.ndarray) -> None:
    print("\n  Feature              |    Real  |  Screen  |  Delta")
    print("  " + "-" * 54)
    for i, name in enumerate(FEATURE_NAMES):
        m0, m1 = X[y == 0, i].mean(), X[y == 1, i].mean()
        print(f"  {name:<22} | {m0:8.4f} | {m1:8.4f} | {m1-m0:+.4f}")
    print()


def main(data_dir: str, model_out: str) -> None:
    data_path  = Path(data_dir)
    model_path = Path(model_out)

    print("=" * 55)
    print("  SpotFakePhoto -- Training Pipeline")
    print("=" * 55)

    print(f"\n[1/4] Collecting images from {data_path}/")
    paths, labels = collect_data(data_path)
    print(f"       Total: {len(paths)} images")

    print("\n[2/4] Extracting features ...")
    t0 = time.perf_counter()
    X = extract_features_batch(paths, verbose=True)
    elapsed = time.perf_counter() - t0
    print(f"       {X.shape[0]} x {X.shape[1]} matrix in {elapsed:.1f}s "
          f"({elapsed/len(paths)*1000:.0f} ms/image)")

    bad = ~np.isfinite(X).all(axis=1)
    if bad.any():
        print(f"  [WARNING] {bad.sum()} samples had NaN/Inf — replaced with 0")
        X[bad] = 0.0

    print("\n[3/4] 5-fold cross-validation ...")
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, class_weight="balanced", random_state=42)),
    ])
    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(svm_pipe, X, labels, cv=cv, scoring="accuracy", n_jobs=-1)
    f1  = cross_val_score(svm_pipe, X, labels, cv=cv, scoring="f1",       n_jobs=-1)
    print(f"\n  CV Accuracy : {acc.mean():.4f} +/- {acc.std():.4f}  "
          f"(folds: {[f'{s:.2f}' for s in acc]})")
    print(f"  CV F1       : {f1.mean():.4f} +/- {f1.std():.4f}")

    print_feature_table(X, labels)

    print("[4/4] Training final model and saving ...")
    det = ScreenDetector().fit(X, labels)
    det.save(model_path)

    clf_lat = det.benchmark_latency(X[0], n_runs=200)
    print(f"\n  Classifier-only latency : {clf_lat:.2f} ms")
    print(f"\n{'=' * 55}")
    print(f"  CV Accuracy : {acc.mean()*100:.1f}%  +/-  {acc.std()*100:.1f}%")
    print(f"  CV F1       : {f1.mean()*100:.1f}%")
    print(f"  Model       : {model_path}")
    print(f"{'=' * 55}")
    print("\nNext:  python predict.py dataset/screen/screen001.JPG")
    print("       python evaluate.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",  default="dataset")
    p.add_argument("--model_out", default="model.pkl")
    args = p.parse_args()
    main(args.data_dir, args.model_out)
