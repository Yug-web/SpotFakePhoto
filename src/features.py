# src/features.py
# 11 physics-grounded features for screen-vs-real classification.
#
# Index  Name                   Justification (one line)
# -----  -------------------    -----------------------------------------------------
# 0      spectral_entropy       Pixel grids create structured FFT peaks → lower entropy
# 1      peak_sharpness         Isolated high-freq FFT spikes from moiré effect
# 2      color_temp_ratio       LED backlights are cool (~6500 K); R/B ratio captures this
# 3      hue_entropy            Screens have diverse UI hues; real photos have cohesive palettes
# 4      val_mean               Dark bezels make screen images darker on average
# 5      highlight_ratio        White-background screens spike near-white pixels
# 6      laplacian_spatial_std  Flat screen = uniform sharpness; real photo = depth-of-field variation
# 7      noise_level            Screen noise + sensor noise = higher total noise
# 8      glcm_contrast          Digital rendering has sharper pixel transitions than natural textures
# 9      lum_uniformity         Engineered backlights are spatially uniform; real lighting is not
# 10     grad_std               Screen gradients cluster at pixel boundaries; natural gradients spread wider

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

IMG_SIZE = (192, 192)

FEATURE_NAMES: list[str] = [
    "spectral_entropy",
    "peak_sharpness",
    "color_temp_ratio",
    "hue_entropy",
    "val_mean",
    "highlight_ratio",
    "laplacian_spatial_std",
    "noise_level",
    "glcm_contrast",
    "lum_uniformity",
    "grad_std",
]


def _entropy(hist: np.ndarray) -> float:
    """Shannon entropy of an unnormalised histogram."""
    p = hist.astype(np.float64)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p /= p.sum()
    return float(-np.dot(p, np.log2(p)))


def _preprocess(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load image, resize to IMG_SIZE, return (bgr uint8, gray uint8)."""
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    bgr = cv2.resize(bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _fft_features(gray: np.ndarray) -> tuple[float, float]:
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))) ** 2

    h, w = power.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = min(cx, cy)

    # Radial power spectrum in 32 ring bins
    bins = np.zeros(32)
    edges = np.linspace(0, max_r, 33)
    for i in range(32):
        bins[i] = power[(dist >= edges[i]) & (dist < edges[i + 1])].sum()
    spectral_entropy = _entropy(bins)

    # Mean of top-20 values in the high-frequency band, normalised by mean power
    mid_r = int(max_r * 0.25)
    high_band = power.copy()
    high_band[dist <= mid_r] = 0
    total = power.sum() + 1e-10
    top20 = np.partition(high_band.ravel(), -20)[-20:]
    peak_sharpness = float(top20.mean() / (total / power.size))

    return spectral_entropy, peak_sharpness


def _color_features(bgr: np.ndarray) -> tuple[float, float, float, float]:
    bgr_f = bgr.astype(np.float32) / 255.0
    b, _, r = cv2.split(bgr_f)
    color_temp_ratio = float(r.mean() / (b.mean() + 1e-10))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    s_norm = s_ch / 255.0
    v_norm = v_ch / 255.0

    # Hue entropy computed only on sufficiently saturated pixels
    sat_mask = s_norm > 0.1
    if sat_mask.sum() > 100:
        hue_hist, _ = np.histogram(h_ch[sat_mask], bins=36, range=(0, 180))
        hue_entropy = _entropy(hue_hist)
    else:
        hue_entropy = 0.0

    val_mean = float(v_norm.mean())
    highlight_ratio = float((v_norm > 0.90).mean())

    return color_temp_ratio, hue_entropy, val_mean, highlight_ratio


def _texture_features(gray: np.ndarray) -> tuple[float, float, float]:
    lap = cv2.Laplacian(gray, cv2.CV_64F)

    # Std of local Laplacian variance across a 4×4 grid (depth-of-field proxy)
    h, w = lap.shape
    bh, bw = h // 4, w // 4
    local_vars = [
        float(np.var(lap[i*bh:(i+1)*bh, j*bw:(j+1)*bw]))
        for i in range(4) for j in range(4)
    ]
    laplacian_spatial_std = float(np.std(local_vars))

    # High-frequency noise: mean absolute difference from a Gaussian-smoothed version
    noise_level = float(
        np.abs(gray.astype(np.float32) -
               cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)).mean()
    )

    # GLCM contrast on a downsampled, quantised patch (fast, scale-invariant)
    g64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    g_q = (g64 // 16).astype(np.uint8)
    glcm = graycomatrix(g_q, distances=[1], angles=[0], levels=16,
                        symmetric=True, normed=True)
    glcm_contrast = float(graycoprops(glcm, "contrast").mean())

    return laplacian_spatial_std, noise_level, glcm_contrast


def _luminance_features(gray: np.ndarray) -> tuple[float, float]:
    # Uniformity: inverse coefficient of variation of mean brightness across 4×4 grid
    h, w = gray.shape
    bh, bw = h // 4, w // 4
    local_means = np.array([
        gray[i*bh:(i+1)*bh, j*bw:(j+1)*bw].mean()
        for i in range(4) for j in range(4)
    ])
    lum_uniformity = float(local_means.mean() / (local_means.std() + 1e-10))

    # Gradient magnitude std (Sobel)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_std = float(np.sqrt(gx**2 + gy**2).std())

    return lum_uniformity, grad_std


def extract_features(image_path: str) -> np.ndarray:
    """
    Extract 11 features from a single image.

    Returns
    -------
    np.ndarray, shape (11,), dtype float32
        Values ordered as FEATURE_NAMES. 0 = real direction, 1 = screen direction.

    Raises
    ------
    FileNotFoundError if the image cannot be read.
    """
    bgr, gray = _preprocess(image_path)

    se, ps         = _fft_features(gray)
    ct, he, vm, hr = _color_features(bgr)
    ls, nl, gc     = _texture_features(gray)
    lu, gs         = _luminance_features(gray)

    return np.array([se, ps, ct, he, vm, hr, ls, nl, gc, lu, gs], dtype=np.float32)


def extract_features_batch(image_paths: list[str],
                           verbose: bool = False) -> np.ndarray:
    """Extract features for a list of images. Returns (N, 11) float32 array."""
    if verbose:
        from tqdm import tqdm
        image_paths = tqdm(image_paths, desc="Extracting features", unit="img")
    return np.stack([extract_features(p) for p in image_paths], axis=0)
