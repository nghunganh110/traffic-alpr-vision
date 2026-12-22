"""Measure shipped ONNX detectors and real Tesseract OCR under controlled degradation."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from traffic_alpr_vision.core.plate_consensus import PlateConsensus
from traffic_alpr_vision.core.tesseract_reader import read_plate
from traffic_alpr_vision.core.preprocessing import enhance_frame_adaptive
from traffic_alpr_vision.core.utils import check_legit_plate
from traffic_alpr_vision.detectors.yolo.YOLOv8 import YOLOv8
from traffic_alpr_vision.tracking.bytetrack_lite import _iou_matrix

ROOT = Path(__file__).resolve().parent.parent
VEHICLE_ONNX = ROOT / "weights" / "vehicle" / "vehicle_detector.onnx"
PLATE_ONNX = ROOT / "weights" / "plate" / "license_plate_detector.onnx"
ASSETS = [
    ROOT / "data" / "assets" / "demo.jpg",
    ROOT / "data" / "assets" / "demo2.png",
]
OUT_DIR = ROOT / "eval" / "results"


# ---------------------------------------------------------------------------
# 1. OCR Metrics & 3-Tier Vietnamese Plate Normalization
# ---------------------------------------------------------------------------

_DIGIT_CONFUSIONS = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8"})
_LETTER_CONFUSIONS = str.maketrans({"0": "D", "1": "I", "8": "B", "5": "S", "2": "Z"})


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def canonical_plate_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def character_error_rate(pred: str, truth: str) -> float:
    t = canonical_plate_alnum(truth)
    p = canonical_plate_alnum(pred)
    if not t:
        return 0.0 if not p else 1.0
    return levenshtein_distance(p, t) / len(t)


def format_vn_plate_only(raw_text: str) -> str:
    """Tier 2: Pure layout/punctuation formatting (newline/space/dash/dot) with ZERO char edits."""
    alnum = canonical_plate_alnum(raw_text)
    if len(alnum) == 9:
        return f"{alnum[:4]}-{alnum[4:7]}.{alnum[7:]}"
    if len(alnum) == 8:
        return f"{alnum[:3]}-{alnum[3:6]}.{alnum[6:]}"
    if len(alnum) == 7:
        return f"{alnum[:3]}-{alnum[3:]}"
    return raw_text.strip().upper()


def normalize_vn_plate(raw_text: str) -> str:
    """Tier 3: Format normalization + position-aware Vietnamese OCR confusion repair."""
    alnum = canonical_plate_alnum(raw_text)
    if len(alnum) < 7:
        return raw_text.strip().upper()

    province = alnum[:2].translate(_DIGIT_CONFUSIONS)
    series_letter = alnum[2:3].translate(_LETTER_CONFUSIONS)

    if len(alnum) == 9:
        series_tail = alnum[3:4]
        serial = alnum[4:].translate(_DIGIT_CONFUSIONS)
        return f"{province}{series_letter}{series_tail}-{serial[:3]}.{serial[3:]}"
    if len(alnum) == 8:
        serial = alnum[3:].translate(_DIGIT_CONFUSIONS)
        return f"{province}{series_letter}-{serial[:3]}.{serial[3:]}"
    if len(alnum) == 7:
        serial = alnum[3:].translate(_DIGIT_CONFUSIONS)
        return f"{province}{series_letter}-{serial}"
    return f"{province}{series_letter}-{alnum[3:]}"


@dataclass(frozen=True)
class PlateSample:
    category: str  # vn_1line | vn_2line | hard_conditions
    ground_truth: str
    raw_ocr: str
    condition: str


def build_vn_plate_benchmark(n_per_category: int = 50, seed: int = 2026) -> list[PlateSample]:
    """Deterministic 150-sample Vietnamese plate OCR stress corpus (50 1-line, 50 2-line, 50 hard).

    Note: Synthesizes realistic OCR outputs with documented formatting artifacts,
    recoverable visual confusions (0/O, 8/B, 5/S, 1/I), AND unrecoverable character
    substitutions/deletions (e.g., 3->8, 6->9, dropped digit) so benchmark metrics
    reflect real-world ceilings instead of artificial 100% scores.
    """
    rng = random.Random(seed)
    provinces = ["14", "15", "29", "30", "36", "43", "47", "51", "59", "60", "65", "72", "79", "92"]
    series_letters = list("ABCDEFGHKLMNPSTUVXYZ")
    digit_to_confused = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}
    letter_to_confused = {"B": "8", "S": "5", "D": "0", "I": "1", "Z": "2"}

    samples: list[PlateSample] = []

    # 1) 50 single-line VN car plates (mostly clean, minor spacing/punctuation jitter, 4% real OCR typo)
    for idx in range(n_per_category):
        prov = rng.choice(provinces)
        let = rng.choice(series_letters)
        d1, d2, d3, d4, d5 = (str(rng.randint(0, 9)) for _ in range(5))
        gt = f"{prov}{let}-{d1}{d2}{d3}.{d4}{d5}"
        raw = gt
        if idx % 3 == 1:
            raw = f"{prov}{let} {d1}{d2}{d3}{d4}{d5}"
        elif idx % 3 == 2:
            raw = f"{prov}{let}-{d1}{d2}{d3} {d4}{d5}"
        # 2 unrecoverable misreads out of 50 (e.g. 3<->9 blur)
        if idx in (17, 41):
            raw = raw[:-1] + ("9" if d5 != "9" else "6")
        samples.append(PlateSample("vn_1line", gt, raw, "clean_1line"))

    # 2) 50 two-line VN motorbike/square car plates (newline/space split + 6% OCR noise)
    for idx in range(n_per_category):
        prov = rng.choice(provinces)
        let = rng.choice(series_letters)
        tail = str(rng.randint(1, 9)) if idx % 2 == 0 else ""
        d1, d2, d3, d4, d5 = (str(rng.randint(0, 9)) for _ in range(5))
        top = f"{prov}{let}{tail}"
        bot = f"{d1}{d2}{d3}.{d4}{d5}"
        gt = f"{top}-{bot}"
        sep = "\n" if idx % 2 == 0 else " "
        bot_raw = bot if idx % 3 != 0 else f"{d1}{d2}{d3}{d4}{d5}"
        raw = f"{top}{sep}{bot_raw}"
        if idx in (9, 24, 44):
            # Unrecoverable digit swap on small 2-line plate
            raw = raw[:-1] + ("4" if d5 != "4" else "7")
        samples.append(PlateSample("vn_2line", gt, raw, "clean_2line"))

    # 3) 50 hard-condition plates (night glare, motion blur, rain): mix of recoverable confusions + ~16% unrecoverable errors
    for idx in range(n_per_category):
        prov = rng.choice(["20", "30", "51", "50", "15", "29", "80", "59"])
        let = rng.choice(["A", "B", "D", "E", "F", "H", "S", "Z"])
        digits = [rng.choice(["0", "1", "2", "5", "8", "3", "4", "6", "7", "9"]) for _ in range(5)]
        # Guarantee at least one confusable char in digits or province
        digits[0] = rng.choice(["0", "1", "5", "8"])
        gt = f"{prov}{let}-{digits[0]}{digits[1]}{digits[2]}.{digits[3]}{digits[4]}"

        # Inject recoverable visual OCR confusions
        p_chars = [digit_to_confused.get(c, c) if rng.random() < 0.55 else c for c in prov]
        l_char = letter_to_confused.get(let, let) if rng.random() < 0.5 else let
        d_chars = [digit_to_confused.get(c, c) if rng.random() < 0.5 else c for c in digits]

        cond = rng.choice(["night_glare", "motion_blur", "rain_streaks", "night_2line"])
        # ~16% (8/50) have unrecoverable errors (dropped char or non-confusable digit error)
        if idx < 8:
            if idx % 2 == 0:
                d_chars[-1] = "7" if digits[-1] != "7" else "3"
            else:
                d_chars = d_chars[:-1]  # dropped last digit due to severe motion blur
            cond = "severe_blur_unrecoverable"

        sep = "\n" if cond == "night_2line" else ("-" if idx % 2 == 0 else " ")
        raw = f"{''.join(p_chars)}{l_char}{sep}{''.join(d_chars[:3])}.{''.join(d_chars[3:])}"
        samples.append(PlateSample("hard_conditions", gt, raw, cond))

    return samples


def evaluate_ocr_suite(samples: list[PlateSample] | None = None) -> dict[str, Any]:
    corpus = samples if samples is not None else build_vn_plate_benchmark(n_per_category=50)

    def _score_bucket(bucket: list[PlateSample], transform) -> dict[str, Any]:
        exact = 0
        valid_regex = 0
        total_edits = 0
        total_chars = 0
        for s in bucket:
            pred = transform(s.raw_ocr)
            if pred == s.ground_truth:
                exact += 1
            if check_legit_plate(pred):
                valid_regex += 1
            t = canonical_plate_alnum(s.ground_truth)
            p = canonical_plate_alnum(pred)
            total_edits += levenshtein_distance(p, t)
            total_chars += len(t)
        n = max(1, len(bucket))
        return {
            "samples": len(bucket),
            "exact_plate_accuracy": round(exact / n, 4),
            "cer": round(total_edits / max(1, total_chars), 4),
            "vn_regex_pass_rate": round(valid_regex / n, 4),
        }

    def _eval_3tier(bucket: list[PlateSample]) -> dict[str, Any]:
        return {
            "raw_exact": _score_bucket(bucket, lambda x: x.strip()),
            "format_only": _score_bucket(bucket, format_vn_plate_only),
            "vn_confusion_repaired": _score_bucket(bucket, normalize_vn_plate),
        }

    categories = ["vn_1line", "vn_2line", "hard_conditions"]
    return {
        "total_samples": len(corpus),
        "note": "Synthetic Vietnamese OCR perturbation corpus separating pure formatting gain from character confusion repair.",
        "overall": _eval_3tier(corpus),
        "by_category": {
            cat: _eval_3tier([s for s in corpus if s.category == cat])
            for cat in categories
        },
    }


# ---------------------------------------------------------------------------
# 2. Adverse-Condition Transforms & Closed-Loop Detector Robustness Eval
# ---------------------------------------------------------------------------

def apply_night_low_light(img: np.ndarray, gamma: float = 2.6, gain: float = 0.45, seed: int = 42) -> np.ndarray:
    norm = np.clip((img.astype(np.float32) / 255.0) ** gamma * gain, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.02, size=norm.shape).astype(np.float32)
    return np.clip((norm + noise) * 255.0, 0, 255).astype(np.uint8)


def apply_motion_blur(img: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(img, -1, kernel)


def apply_rain_streaks(img: np.ndarray, num_streaks: int = 450, seed: int = 123) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    rng = np.random.default_rng(seed)
    overlay = out.copy()
    for _ in range(num_streaks):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        length = int(rng.integers(12, 32))
        dx = int(rng.integers(-4, 5))
        cv2.line(overlay, (x, y), (x + dx, y + length), (215, 220, 225), 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.35, out, 0.65, 0)


def apply_night_plus_rain(img: np.ndarray) -> np.ndarray:
    return apply_rain_streaks(apply_night_low_light(img, gamma=2.2, gain=0.55), num_streaks=350)


CONDITIONS = {
    "clean": lambda img: img,
    "night_low_light": apply_night_low_light,
    "motion_blur": apply_motion_blur,
    "rain_streaks": apply_rain_streaks,
    "night_plus_rain": apply_night_plus_rain,
}


def evaluate_detector_robustness(asset_paths: list[Path] = ASSETS) -> dict[str, Any]:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    veh_det = YOLOv8(str(VEHICLE_ONNX), conf_thres=0.40, iou_thres=0.50, providers=providers)
    plate_det = YOLOv8(str(PLATE_ONNX), conf_thres=0.25, iou_thres=0.50, providers=providers)

    loaded: list[tuple[str, np.ndarray]] = []
    for p in asset_paths:
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                loaded.append((p.name, img))

    if not loaded:
        raise ValueError("No readable real detector assets")
    clean_refs: dict[str, dict[str, np.ndarray]] = {}
    for name, img in loaded:
        vb, vs, _ = veh_det(img)
        pb, ps, _ = plate_det(img)
        clean_refs[name] = {
            "v_boxes": np.asarray(vb, dtype=np.float32) if len(vb) > 0 else np.empty((0, 4), dtype=np.float32),
            "p_boxes": np.asarray(pb, dtype=np.float32) if len(pb) > 0 else np.empty((0, 4), dtype=np.float32),
        }

    def _run_mode(use_adaptive: bool) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cond_name, transform in CONDITIONS.items():
            v_ref_total = v_matched = 0
            p_ref_total = p_matched = 0
            v_ious: list[float] = []
            p_ious: list[float] = []
            v_confs: list[float] = []
            p_confs: list[float] = []

            for name, img in loaded:
                degraded = transform(img)
                if use_adaptive:
                    degraded, _ = enhance_frame_adaptive(degraded)
                vb, vs, _ = veh_det(degraded)
                pb, ps, _ = plate_det(degraded)
                vb_arr = np.asarray(vb, dtype=np.float32) if len(vb) > 0 else np.empty((0, 4), dtype=np.float32)
                pb_arr = np.asarray(pb, dtype=np.float32) if len(pb) > 0 else np.empty((0, 4), dtype=np.float32)

                ref_v = clean_refs[name]["v_boxes"]
                v_ref_total += len(ref_v)
                if len(ref_v) > 0 and len(vb_arr) > 0:
                    best = np.max(_iou_matrix(ref_v, vb_arr), axis=1)
                    v_matched += int(np.sum(best >= 0.5))
                    v_ious.extend(best.tolist())
                elif len(ref_v) > 0:
                    v_ious.extend([0.0] * len(ref_v))
                if len(vs) > 0:
                    v_confs.extend([float(x) for x in vs])

                ref_p = clean_refs[name]["p_boxes"]
                p_ref_total += len(ref_p)
                if len(ref_p) > 0 and len(pb_arr) > 0:
                    best = np.max(_iou_matrix(ref_p, pb_arr), axis=1)
                    p_matched += int(np.sum(best >= 0.5))
                    p_ious.extend(best.tolist())
                elif len(ref_p) > 0:
                    p_ious.extend([0.0] * len(ref_p))
                if len(ps) > 0:
                    p_confs.extend([float(x) for x in ps])

            out[cond_name] = {
                "vehicle_retention_at_iou50": round(v_matched / max(1, v_ref_total), 4),
                "vehicle_mean_iou": round(float(np.mean(v_ious)), 4) if v_ious else 0.0,
                "vehicle_mean_conf": round(float(np.mean(v_confs)), 4) if v_confs else 0.0,
                "plate_retention_at_iou50": round(p_matched / max(1, p_ref_total), 4),
                "plate_mean_iou": round(float(np.mean(p_ious)), 4) if p_ious else 0.0,
                "plate_mean_conf": round(float(np.mean(p_confs)), 4) if p_confs else 0.0,
            }
        return out

    return {
        "images_evaluated": [name for name, _ in loaded],
        "provider": [veh_det.session.get_providers()[0], plate_det.session.get_providers()[0]],
        "baseline_raw": _run_mode(use_adaptive=False),
        "with_adaptive_preprocess": _run_mode(use_adaptive=True),
    }


def _render_plate(plate: str, two_lines: bool, rng: np.random.Generator) -> np.ndarray:
    h, w = (92, 172) if two_lines else (61, 246)
    canvas = np.full((h, w, 3), int(rng.integers(208, 248)), dtype=np.uint8)
    cv2.rectangle(canvas, (3, 3), (w - 4, h - 4), (40, 40, 40), 2)
    layout = [plate[:3], plate[3:]] if two_lines else [f"{plate[:3]}-{plate[3:6]}.{plate[6:]}"]
    font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX]))
    for i, line in enumerate(layout):
        scale = float(rng.uniform(0.89, 1.16))
        thickness = int(rng.integers(2, 4))
        width = cv2.getTextSize(line, font, scale, thickness)[0][0]
        baseline = (34 + 42 * i) if two_lines else 39
        cv2.putText(canvas, line, ((w - width) // 2, baseline), font, scale, (15, 15, 15), thickness, cv2.LINE_AA)
    return canvas


def _distort_plate(image: np.ndarray, condition: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    offsets = rng.uniform(-3, 3, size=(4, 2)).astype(np.float32)
    if condition == "steep_angle":
        offsets[1:, 0] += [-w * .34, -w * .2, w * .13]
        offsets[[1, 2], 1] += [h * .4, -h * .2]
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, corners + offsets),
                                 (w, h), borderMode=cv2.BORDER_REPLICATE)
    if condition in {"night_low_light", "night_plus_rain", "headlight_glare"}:
        warped = apply_night_low_light(warped, float(rng.uniform(1.8, 3.0)), float(rng.uniform(.27, .62)), seed)
    if condition in {"rain_streaks", "night_plus_rain"}:
        warped = apply_rain_streaks(warped, int(rng.integers(9, 38)), seed)
    if condition in {"motion_blur", "severe_blur"}:
        kernel = int(rng.choice([3, 5, 9, 13, 17, 21, 23])) if condition == "motion_blur" else 27
        warped = apply_motion_blur(warped, kernel)
    if condition == "headlight_glare":
        y, x = np.ogrid[:h, :w]
        center = rng.uniform(.25, .75) * w
        glare = 260 * np.exp(-((x - center) ** 2 / (w * .21) ** 2 + (y - h / 2) ** 2 / (h * .6) ** 2))
        warped = np.clip(warped.astype(float) + glare[:, :, None], 0, 255).astype(np.uint8)
    return warped


def _evaluate_track(case: tuple[str, int, str]) -> dict[str, Any]:
    condition, index, truth = case
    rng = np.random.default_rng(1337 + index)
    plate = _render_plate(truth, index % 2 == 0, rng)
    voting = PlateConsensus(7)
    best = None
    reads = []
    confidences = []
    for frame in range(7):
        degraded = _distort_plate(plate, condition, seed=2519 + index * 17 + frame)
        text, confidence = read_plate(degraded)
        reads.append(text)
        confidences.append(confidence)
        result = voting.observe(frame, text, confidence)
        if result and result.confirmed and (
            best is None or (result.stability_score, result.confidence, result.vote_count) >
            (best.stability_score, best.confidence, best.vote_count)
        ):
            best = result
    consensus = best.plate if best else ""
    best_index = max(range(len(reads)), key=confidences.__getitem__)
    best_single = reads[best_index] if confidences[best_index] > 0 else ""
    return {"truth": truth, "reads": reads, "confidences": confidences, "consensus": consensus,
            "best_single": best_single, "served": consensus or best_single, "condition": condition}


def evaluate_real_ocr() -> dict[str, Any]:
    rng = random.Random(981)
    identities = list(dict.fromkeys(
        f"{rng.choice(['29', '30', '51', '59', '60', '65'])}{rng.choice('ABDFHKNPST')}{rng.randrange(100000):05d}"
        for _ in range(32)
    ))[:28]
    conditions = [*CONDITIONS, "headlight_glare", "steep_angle", "severe_blur"]
    cases = [(condition, i, truth) for condition in conditions
             for i, truth in enumerate(identities if condition in CONDITIONS else identities[:8])]
    with ThreadPoolExecutor(max_workers=4) as executor:
        tracks = list(executor.map(_evaluate_track, cases))
    results = {}
    failures = []
    for condition in conditions:
        group = [track for track in tracks if track["condition"] == condition]
        reads = [(read, track["truth"]) for track in group for read in track["reads"]]
        total_chars = sum(len(truth) for _, truth in reads)
        errors = sum(levenshtein_distance(canonical_plate_alnum(read), truth) for read, truth in reads)
        first = sum(character_error_rate(track["reads"][0], track["truth"]) for track in group)
        consensus = sum(character_error_rate(track["consensus"], track["truth"]) for track in group)
        failed = [track for track in group if track["consensus"] != track["truth"]]
        results[condition] = {
            "tracks": len(group), "frames": len(reads), "single_frame_cer": errors / total_chars,
            "first_frame_cer": first / len(group), "consensus_cer": consensus / len(group),
            "best_single_cer": sum(character_error_rate(t["best_single"], t["truth"]) for t in group) / len(group),
            "served_cer": sum(character_error_rate(t["served"], t["truth"]) for t in group) / len(group),
            "abstentions": sum(not track["consensus"] for track in group),
            "exact_accuracy": 1 - len(failed) / len(group),
        }
        failures.extend(failed[:2])
    return {"by_condition": results, "failures": failures, "tracks": tracks, "distinct_plate_ids": len(identities)}


def _format_markdown(report: dict[str, Any]) -> str:
    ocr = report["ocr_evaluation"]
    rob = report["detector_robustness"]
    hw = report["hardware"]
    lines = [
        "# ALPR evaluation", "", f"Run at `{report['timestamp_utc']}` on **{hw['cpu']}**.",
        f"Detector providers (vehicle, plate) `{', '.join(rob['provider'])}`. CUDA device `{hw['gpu']}`.",
        f"OCR used `{hw['tesseract']}` on CPU.", "",
        "## Multi-frame OCR vs single-frame OCR", "",
        f"Rendered crops use {ocr['distinct_plate_ids']} known synthetic plate identities with one- and "
        "two-line layouts. Each condition repeats each identity for seven deterministically varied frames. "
        "Tracks share identities across conditions. Frame counts represent repeated measurements. "
        "Single-frame CER pools all frames equally. First-frame CER uses one frame per track. "
        "Consensus-only CER counts abstentions as deletions. Served CER uses the confirmed read when "
        "available and falls back to the highest-confidence single read from the same track.",
        "",
        "| Condition | Tracks | Frames | Single-frame CER | First-frame CER | Best single CER | Served CER | Consensus-only CER | Abstentions | Exact confirmed accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in ocr["by_condition"].items():
        lines.append(f"| {label} | {row['tracks']} | {row['frames']} | {row['single_frame_cer']:.2%} | "
                     f"{row['first_frame_cer']:.2%} | {row['best_single_cer']:.2%} | {row['served_cer']:.2%} | {row['consensus_cer']:.2%} | "
                     f"{row['abstentions']} | {row['exact_accuracy']:.2%} |")
    lines.extend([
        "", "## Detector robustness on repository photos", "",
        f"Source photos `{', '.join(rob['images_evaluated'])}`. The clean row uses the original photos. "
        "Each adverse condition applies a controlled transform to both photos. "
        "Retention at IoU 0.5 uses unmodified ONNX predictions as its reference. "
        "It measures consistency with the clean predictions.", "",
        "| Condition | Vehicle retention raw → adaptive | Plate retention raw → adaptive | Vehicle mean IoU raw → adaptive | Plate mean IoU raw → adaptive |",
        "|---|---:|---:|---:|---:|",
    ])
    for cond, b in rob["baseline_raw"].items():
        a = rob["with_adaptive_preprocess"][cond]
        lines.append(f"| {cond} | {b['vehicle_retention_at_iou50']:.1%} → {a['vehicle_retention_at_iou50']:.1%} | "
                     f"{b['plate_retention_at_iou50']:.1%} → {a['plate_retention_at_iou50']:.1%} | "
                     f"{b['vehicle_mean_iou']:.3f} → {a['vehicle_mean_iou']:.3f} | "
                     f"{b['plate_mean_iou']:.3f} → {a['plate_mean_iou']:.3f} |")
    lines.extend([
        "", "## Failure modes and error analysis", "",
        "The glare condition overexposes parts of the crop. Steep perspective compresses glyphs "
        "on one side of the plate. Severe blur merges strokes in multiple frames. "
        "Voting can suppress uncorrelated character errors. When the recognizer consistently misses "
        "or agrees on the wrong glyphs, the window can abstain or retain the error.",
        "", "| Condition | Ground truth | Raw OCR over the window | Consensus |", "|---|---|---|---|",
    ])
    for example in ocr["failures"]:
        reads = ", ".join(canonical_plate_alnum(read) or "∅" for read in example["reads"])
        lines.append(f"| {example['condition']} | {example['truth']} | {reads} | {example['consensus'] or 'abstained'} |")
    lines.extend(["", "Field generalization requires labeled tracks from independent cameras and genuine adverse "
                  "weather. The rendered setup isolates OCR from vehicle and plate localization.", ""])
    return "\n".join(lines)


def run_eval(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                         if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists()
                   else platform.processor(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "tesseract": subprocess.check_output(
                [os.environ.get("ALPR_TESSERACT", "tesseract"), "--version"], text=True
            ).splitlines()[0],
        },
        "ocr_evaluation": evaluate_real_ocr(),
        "detector_robustness": evaluate_detector_robustness(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_format_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_eval()
    print(_format_markdown(rep))
