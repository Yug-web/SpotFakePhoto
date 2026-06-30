# evaluate.py
# Full evaluation: accuracy, F1, AUC, confusion matrix,
# feature importance, latency benchmark, and cost analysis.
#
# Usage:
#   python evaluate.py
#   python evaluate.py --data_dir dataset --model model.pkl --out_dir results/

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.features import extract_features, extract_features_batch, FEATURE_NAMES
from src.model import ScreenDetector

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_data(data_dir: Path) -> tuple[list[str], np.ndarray]:
    paths, labels = [], []
    for label, folder_name in [(0, "real"), (1, "screen")]:
        folder = data_dir / folder_name
        found = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
        paths.extend(str(p) for p in found)
        labels.extend([label] * len(found))
    return paths, np.array(labels, dtype=int)


def _svm_cv_pipe() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, class_weight="balanced", random_state=42)),
    ])


def plot_confusion_matrix(cm: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Real", "Screen"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix (5-Fold CV)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_roc_curve(y_true: np.ndarray, y_score: np.ndarray, out: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, color="#2563EB", label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curve (5-Fold CV)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_feature_importance(X: np.ndarray, y: np.ndarray, out: Path) -> None:
    from sklearn.feature_selection import mutual_info_classif

    mi = mutual_info_classif(X, y, random_state=42)
    mu0, mu1 = X[y == 0].mean(0), X[y == 1].mean(0)
    pooled_std = (X[y == 0].std(0) + X[y == 1].std(0)) / 2 + 1e-10
    cohens_d = np.abs(mu1 - mu0) / pooled_std

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, values, title, color in [
        (axes[0], mi,       "Mutual Information",       "#2563EB"),
        (axes[1], cohens_d, "Cohen's d (effect size)",  "#16A34A"),
    ]:
        order = np.argsort(values)
        ax.barh([FEATURE_NAMES[i] for i in order], values[order], color=color, alpha=0.8)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        if "Cohen" in title:
            ax.axvline(0.8, color="red", linestyle="--", alpha=0.5, label="d=0.8")
            ax.legend()

    plt.suptitle("SpotFakePhoto — Feature Analysis", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def latency_benchmark(detector: ScreenDetector,
                      sample_feat: np.ndarray,
                      sample_path: str) -> dict:
    clf_ms = detector.benchmark_latency(sample_feat)

    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        f = extract_features(sample_path)
        detector.predict_single(f)
        times.append((time.perf_counter() - t0) * 1000)

    return {
        "classifier_only_ms": round(clf_ms, 3),
        "end_to_end_ms": round(float(np.mean(times[3:])), 2),
        "device": "laptop CPU",
    }


def cost_analysis(e2e_ms: float) -> dict:
    # AWS Lambda 512 MB pricing: $0.0000166667 / GB-s
    warm_ms = e2e_ms * 3
    cost_per_call = 0.0000166667 * 0.5 * (warm_ms / 1000)
    return {
        "on_device": {
            "latency_ms_estimate": round(e2e_ms * 5, 1),
            "cost_per_1k_usd": 0.0,
        },
        "cloud_lambda_512mb": {
            "latency_ms_warm": round(warm_ms, 1),
            "cost_per_1k_usd": round(cost_per_call * 1000, 4),
            "cost_per_1m_usd": round(cost_per_call * 1e6, 2),
        },
    }


def main(data_dir: str, model_path: str, out_dir: str) -> None:
    data_p  = Path(data_dir)
    model_p = Path(model_path)
    out_p   = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("  SpotFakePhoto -- Evaluation Report")
    print("=" * 55)

    print(f"\n[1/5] Loading data ...")
    paths, labels = collect_data(data_p)
    print(f"      {len(paths)} images ({(labels==0).sum()} real, {(labels==1).sum()} screen)")

    print("\n[2/5] Extracting features ...")
    X = extract_features_batch(paths, verbose=True)
    bad = ~np.isfinite(X).all(axis=1)
    if bad.any():
        X[bad] = 0.0

    print("\n[3/5] Computing metrics (5-fold CV) ...")
    pipe = _svm_cv_pipe()
    cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipe, X, labels, cv=cv, method="predict")
    y_prob = cross_val_predict(pipe, X, labels, cv=cv, method="predict_proba")[:, 1]

    acc  = accuracy_score(labels, y_pred)
    f1   = f1_score(labels, y_pred)
    prec = precision_score(labels, y_pred)
    rec  = recall_score(labels, y_pred)
    auc  = roc_auc_score(labels, y_prob)
    cm   = confusion_matrix(labels, y_pred)

    print(f"\n  Accuracy  : {acc*100:.2f}%")
    print(f"  F1 Score  : {f1*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  ROC-AUC   : {auc:.4f}")
    print()
    print(classification_report(labels, y_pred,
                                 target_names=["Real", "Screen"], digits=4))

    print("[4/5] Generating plots ...")
    plot_confusion_matrix(cm,          out_p / "confusion_matrix.png")
    plot_roc_curve(labels, y_prob,     out_p / "roc_curve.png")
    plot_feature_importance(X, labels, out_p / "feature_importance.png")

    print("\n[5/5] Latency & cost ...")
    detector = ScreenDetector.load(model_p)
    lat  = latency_benchmark(detector, X[0], paths[0])
    cost = cost_analysis(lat["end_to_end_ms"])

    print(f"  Classifier-only : {lat['classifier_only_ms']:.2f} ms")
    print(f"  End-to-end      : {lat['end_to_end_ms']:.1f} ms")
    print(f"  On-device est.  : {cost['on_device']['latency_ms_estimate']:.0f} ms  |  $0 / 1k images")
    print(f"  Cloud Lambda    : {cost['cloud_lambda_512mb']['latency_ms_warm']:.0f} ms  |  "
          f"${cost['cloud_lambda_512mb']['cost_per_1k_usd']:.4f} / 1k images")

    report = {
        "accuracy":         round(acc,  6),
        "f1":               round(f1,   6),
        "precision":        round(prec, 6),
        "recall":           round(rec,  6),
        "roc_auc":          round(auc,  6),
        "confusion_matrix": cm.tolist(),
        "n_features":       len(FEATURE_NAMES),
        "feature_names":    FEATURE_NAMES,
        "n_samples":        len(paths),
        "cv_folds":         5,
        "latency":          lat,
        "cost":             cost,
    }
    report_path = out_p / "metrics.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved: {report_path}")

    print(f"\n{'=' * 55}")
    print(f"  FINAL ACCURACY : {acc*100:.2f}%  (5-fold CV, honest)")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="dataset")
    p.add_argument("--model",    default="model.pkl")
    p.add_argument("--out_dir",  default="results")
    args = p.parse_args()
    main(args.data_dir, args.model, args.out_dir)
