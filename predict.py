# predict.py
# Predict whether an image is a real photo or a screen recapture.
#
# Output: a single float in [0, 1]
#   0.0 = definitely real
#   1.0 = definitely screen / recapture
#
# Usage:
#   python predict.py some_image.jpg
#   python predict.py some_image.jpg --verbose
#   python predict.py some_image.jpg --model model.pkl

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.features import extract_features
from src.model import ScreenDetector


def predict(image_path: str, model_path: str = "model.pkl",
            verbose: bool = False) -> float:
    """
    Predict whether an image is a real photo or a screen recapture.

    Parameters
    ----------
    image_path : str  — path to the image file
    model_path : str  — path to the saved model (default: model.pkl)
    verbose    : bool — if True, print a timing breakdown

    Returns
    -------
    float in [0, 1] — P(screen). Threshold at 0.5 for a binary decision.
    """
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    detector = ScreenDetector.load(model_path)
    t_load = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    features = extract_features(image_path)
    t_feat = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    label, score = detector.predict_single(features)
    t_infer = (time.perf_counter() - t0) * 1000

    t_total = (time.perf_counter() - t_start) * 1000

    if verbose:
        label_str = "SCREEN (recapture)" if label == 1 else "REAL photo"
        print(f"\n  Image   : {image_path}")
        print(f"  Score   : {score:.4f}  →  {label_str}")
        print(f"\n  Timing breakdown:")
        print(f"    Model load        : {t_load:6.1f} ms")
        print(f"    Feature extraction: {t_feat:6.1f} ms")
        print(f"    Inference         : {t_infer:6.1f} ms")
        print(f"    ─────────────────────────")
        print(f"    Total             : {t_total:6.1f} ms")
        print()

    return score


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [--verbose] [--model model.pkl]")
        sys.exit(1)

    image_path = sys.argv[1]
    verbose    = "--verbose" in sys.argv or "-v" in sys.argv

    model_path = "model.pkl"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            model_path = sys.argv[idx + 1]

    score = predict(image_path, model_path=model_path, verbose=verbose)
    print(f"{score:.2f}")
