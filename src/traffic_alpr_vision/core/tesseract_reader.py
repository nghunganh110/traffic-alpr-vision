"""Tesseract adapter shared by streaming ALPR and the OCR evaluation."""
from __future__ import annotations

import csv
import io
import os
import subprocess
from collections.abc import Sequence

import cv2
import numpy as np


def read_plate(image: np.ndarray) -> tuple[str, float]:
    if not image.size:
        return "", 0.0
    height, width = image.shape[:2]
    scale = min(4.0, max(1.0, 80 / height))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < 100:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = cv2.resize(gray, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.copyMakeBorder(gray, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        return "", 0.0
    args: Sequence[str] = (
        os.environ.get("ALPR_TESSERACT", "tesseract"), "stdin", "stdout", "-l", "eng",
        "--psm", "7" if width / height >= 2.5 else "6", "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-", "tsv",
    )
    result = subprocess.run(args, input=encoded.tobytes(), capture_output=True, check=True, timeout=5,
                            env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    words = [(row["text"].strip(), float(row["conf"])) for row in csv.DictReader(
        io.StringIO(result.stdout.decode()), delimiter="\t"
    ) if row.get("text") and float(row["conf"]) >= 0]
    count = sum(len(word) for word, _ in words)
    if not count:
        return "", 0.0
    # Tesseract 5 TSV occasionally emits conf=0 for valid hyphenated single-line plates;
    # keep a small positive floor so consensus voting does not silently drop non-empty reads.
    raw_conf = sum(len(w) * c for w, c in words) / (100 * count)
    return "".join(word for word, _ in words), max(0.05, raw_conf)
