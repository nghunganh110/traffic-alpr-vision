# Multi-Object Tracking & Cross-Camera ReID Evaluation (`traffic-alpr-vision`)

- **Mode:** `fixture` | **Timestamp:** `2026-12-23T03:06:50.852554+00:00`
- **Fixture:** `3` cameras (`cam_north, cam_mid, cam_south`), `60` frames/camera, `8` distinct vehicles (includes trajectory crossings, 3-frame occlusions, low-confidence frames, lighting shifts, a hard similar-color vehicle pair, and ~62.5% confirmed plate availability).

## 1. Per-Camera & Overall MOT Tracking Metrics (`ByteTrackLite`, IoU ≥ 0.5)

| Sequence | Frames | GT Boxes | MOTA | MOTP | IDF1 | IDP | IDR | IDSW | FP | FN | Frag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cam_north` | 60 | 430 | 96.74% | 0.958 | **98.35%** | 99.52% | 97.21% | 0 | 2 | 12 | 4 |
| `cam_mid` | 60 | 430 | 96.74% | 0.960 | **98.35%** | 99.52% | 97.21% | 0 | 2 | 12 | 4 |
| `cam_south` | 60 | 430 | 96.74% | 0.960 | **98.35%** | 99.52% | 97.21% | 0 | 2 | 12 | 4 |
| **Overall** | **180** | **1290** | **96.74%** | **0.960** | **98.35%** | 99.52% | 97.21% | **0** | 6 | 36 | 12 |

## 2. Cross-Camera ReID & Global ID Consistency

- **Appearance Extractor:** `LightweightAppearanceExtractor`
- **Cross-Camera Visual Retrieval (16 probe transits):** Rank-1 = **75.00%**, Rank-5 = **100.00%**, mAP = **75.62%**

| Linking Mode | True IDs | Pred Global IDs | Global ID F1 | Vehicle Consistency | Pairwise Link Prec | Pairwise Link Rec | Pairwise Link F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Appearance + Spatio-Temporal | 8 | 13 | 70.83% | 50.00% | 86.67% | 54.17% | 66.67% |
| **Appearance + Plate Boost** | 8 | 9 | **87.50%** | **75.00%** | 86.36% | 79.17% | **82.61%** |

## 3. Running on Real MOTChallenge Ground-Truth Datasets
```bash
PYTHONPATH=src python eval/eval_tracking.py --mode mot --gt-mot /path/to/gt.txt --pred-mot /path/to/pred.txt
```
