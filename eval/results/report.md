# ALPR evaluation

Run at `2026-12-22T13:52:28.152067+00:00` on **13th Gen Intel(R) Core(TM) i9-13900HX**.
Detector providers (vehicle, plate) `CUDAExecutionProvider, CUDAExecutionProvider`. CUDA device `NVIDIA GeForce RTX 4060 Laptop GPU`.
OCR used `tesseract 5.2.0` on CPU.

## Multi-frame OCR vs single-frame OCR

Rendered crops use 28 known synthetic plate identities with one- and two-line layouts. Each condition repeats each identity for seven deterministically varied frames. Tracks share identities across conditions. Frame counts represent repeated measurements. Single-frame CER pools all frames equally. First-frame CER uses one frame per track. Consensus-only CER counts abstentions as deletions. Served CER uses the confirmed read when available and falls back to the highest-confidence single read from the same track.

| Condition | Tracks | Frames | Single-frame CER | First-frame CER | Best single CER | Served CER | Consensus-only CER | Abstentions | Exact confirmed accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 28 | 196 | 9.50% | 8.04% | 7.59% | 4.02% | 4.02% | 1 | 92.86% |
| night_low_light | 28 | 196 | 18.75% | 21.43% | 13.84% | 9.82% | 16.52% | 3 | 71.43% |
| motion_blur | 28 | 196 | 72.07% | 85.71% | 29.02% | 29.02% | 78.57% | 22 | 21.43% |
| rain_streaks | 28 | 196 | 9.25% | 8.48% | 6.70% | 4.02% | 4.02% | 1 | 92.86% |
| night_plus_rain | 28 | 196 | 28.51% | 37.05% | 8.04% | 7.59% | 20.09% | 5 | 67.86% |
| headlight_glare | 8 | 56 | 97.54% | 95.31% | 89.06% | 89.06% | 100.00% | 8 | 0.00% |
| steep_angle | 8 | 56 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 8 | 0.00% |
| severe_blur | 8 | 56 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 7 | 0.00% |

## Detector robustness on repository photos

Source photos `demo.jpg, demo2.png`. The clean row uses the original photos. Each adverse condition applies a controlled transform to both photos. Retention at IoU 0.5 uses unmodified ONNX predictions as its reference. It measures consistency with the clean predictions.

| Condition | Vehicle retention raw → adaptive | Plate retention raw → adaptive | Vehicle mean IoU raw → adaptive | Plate mean IoU raw → adaptive |
|---|---:|---:|---:|---:|
| clean | 100.0% → 100.0% | 100.0% → 100.0% | 1.000 → 1.000 | 1.000 → 1.000 |
| night_low_light | 33.3% → 66.7% | 75.0% → 75.0% | 0.316 → 0.567 | 0.634 → 0.683 |
| motion_blur | 66.7% → 66.7% | 25.0% → 25.0% | 0.640 → 0.640 | 0.158 → 0.158 |
| rain_streaks | 100.0% → 100.0% | 100.0% → 100.0% | 0.993 → 0.993 | 0.974 → 0.974 |
| night_plus_rain | 33.3% → 66.7% | 75.0% → 75.0% | 0.320 → 0.620 | 0.640 → 0.671 |

## Failure modes and error analysis

The glare condition overexposes parts of the crop. Steep perspective compresses glyphs on one side of the plate. Severe blur merges strokes in multiple frames. Voting can suppress uncorrelated character errors. When the recognizer consistently misses or agrees on the wrong glyphs, the window can abstain or retain the error.

| Condition | Ground truth | Raw OCR over the window | Consensus |
|---|---|---|---|
| clean | 65N12399 | ∅, ∅, ∅, ∅, ∅, ∅, ∅ | abstained |
| clean | 30N11140 | 3ON11140, 3ON11140, 3ON11140, 30N11140, 3ON11140, 30N11140, SON11140 | 3ON11140 |
| night_low_light | 51K93335 | ∅, ∅, ∅, ∅, ∅, S1K93335, ∅ | abstained |
| night_low_light | 59B99621 | 99621, 99621, 90621, 90621, 99621, 50B99621, 99621 | 99621 |
| motion_blur | 30A18032 | ∅, 18032, ∅, 30A18032, ∅, ∅, ∅ | abstained |
| motion_blur | 51K93335 | ∅, ∅, ∅, ∅, ∅, S1K93335, S3SI | abstained |
| rain_streaks | 65N12399 | ∅, ∅, ∅, ∅, ∅, ∅, ∅ | abstained |
| rain_streaks | 30N11140 | 3ON11140, 3ON11140, 3ON11140, 30N11140, 3ON11140, 30N11140, SON11140 | 3ON11140 |
| night_plus_rain | 51K93335 | ∅, S23338, S1K93335, ∅, S1K93335, 51K93335, K3J | abstained |
| night_plus_rain | 59B99621 | 99621, D, ∅, WP, 99621, ∅, ∅ | abstained |
| headlight_glare | 30A18032 | Y, ∅, ∅, ∅, 310, ∅, ∅ | abstained |
| headlight_glare | 51K93335 | 193, ∅, ∅, S, ∅, ∅, ∅ | abstained |
| steep_angle | 30A18032 | WE, ∅, ∅, ∅, ∅, ∅, ∅ | abstained |
| steep_angle | 51K93335 | ∅, SNSSS, ∅, NSS, ∅, ∅, ∅ | abstained |
| severe_blur | 30A18032 | ∅, ∅, ∅, ∅, ∅, ∅, ∅ | abstained |
| severe_blur | 51K93335 | ∅, ∅, ∅, ∅, ∅, ∅, OO | abstained |

Field generalization requires labeled tracks from independent cameras and genuine adverse weather. The rendered setup isolates OCR from vehicle and plate localization.
