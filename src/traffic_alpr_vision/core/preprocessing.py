"""Adaptive low-light and motion-blur preprocessing for Edge ALPR robustness.

Inspects frame luminance and Laplacian sharpness:
  - Normal bright, sharp daytime frames pass through untouched (zero quality regression).
  - Dark / night frames (`mean_luma < luma_threshold`) receive edge-preserving
    bilateral denoising BEFORE adaptive gamma lifting so sensor noise is suppressed
    rather than amplified before YOLO detection.
  - Motion-blurred frames (`laplacian_var < blur_threshold`) receive mild unsharp
    masking to recover vehicle & plate edge contrast.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessDiagnostics:
    mean_luma: float
    laplacian_var: float
    applied_low_light: bool
    applied_sharpen: bool


def assess_frame_quality(image_bgr: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return mean_luma, lap_var


def enhance_low_light(image_bgr: np.ndarray, target_luma: float = 110.0) -> np.ndarray:
    """Edge-preserving bilateral denoise followed by adaptive gamma lifting."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = max(5.0, float(np.mean(gray)))
    gamma = math.log(target_luma / 255.0) / math.log(min(0.95, mean_luma / 255.0))
    gamma = float(np.clip(gamma, 0.42, 0.78))

    denoised = cv2.bilateralFilter(image_bgr, d=5, sigmaColor=35, sigmaSpace=35)
    lut = np.array(
        [min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(denoised, lut)


def sharpen_unsharp_mask(image_bgr: np.ndarray, sigma: float = 1.4, amount: float = 1.2) -> np.ndarray:
    """Mild unsharp masking to recover horizontal motion-blur edge contrast."""
    blurred = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(image_bgr, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_frame_adaptive(
    image_bgr: np.ndarray,
    *,
    luma_threshold: float = 82.0,
    blur_threshold: float = 220.0,
) -> tuple[np.ndarray, PreprocessDiagnostics]:
    """Adaptively enhance dark or blurred frames while passing clean daytime frames unchanged."""
    mean_luma, lap_var = assess_frame_quality(image_bgr)
    out = image_bgr
    applied_low_light = False
    applied_sharpen = False

    if mean_luma < luma_threshold:
        out = enhance_low_light(out)
        applied_low_light = True
    elif lap_var < blur_threshold:
        out = sharpen_unsharp_mask(out)
        applied_sharpen = True

    diag = PreprocessDiagnostics(
        mean_luma=round(mean_luma, 2),
        laplacian_var=round(lap_var, 2),
        applied_low_light=applied_low_light,
        applied_sharpen=applied_sharpen,
    )
    return out, diag
