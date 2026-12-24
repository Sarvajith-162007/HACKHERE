# Stage 8A: Model Generalisation and Overfitting Diagnostic Audit

- **Scope:** Read-only diagnostic audit of the completed Stage 8A Western Ghats annotated soundscape benchmark (`datasets/audio/soundscape_data/`).
- **Integrity:** No existing models, datasets, embeddings, splits, configurations, or benchmark results were modified.
- **Machine-readable companion:** [stage8a_diagnostic_audit.json](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/stage8a_diagnostic_audit.json)
- **Learning-curve figure:** [stage8a_diagnostic_learning_curves.png](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/stage8a_diagnostic_learning_curves.png)

---

## 1. Training, Validation, and Test Performance

All metrics below use the winning classifier (`OneVsRestClassifier(LogisticRegression(C=1.0, class_weight="balanced"))`), the exact Stage 8A split manifests, and the same eligible species (`47` for `recording_heldout`, `39` for `site_heldout`), with validation-calibrated global thresholds.

### 1.1 Segment-Level Performance (5.0 s Windows)

| Model | Regime | Split | Items | Thresh | Macro F1 | Micro F1 | Weighted F1 | Macro AP | Micro AP | Macro P / R |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| BirdNET 3.0 | `recording_heldout` | Train | 11,344 | 0.80 | 0.5433 | 0.6125 | 0.6522 | 0.6003 | 0.6904 | 0.4507 / 0.7817 |
| BirdNET 3.0 | `recording_heldout` | Validation | 2,548 | 0.80 | 0.1970 | 0.4190 | 0.4550 | 0.1987 | 0.4334 | 0.1984 / 0.2409 |
| BirdNET 3.0 | `recording_heldout` | Test | 2,689 | 0.80 | 0.1708 | 0.4169 | 0.4700 | 0.1652 | 0.4351 | 0.1762 / 0.1887 |
| Perch v2 | `recording_heldout` | Train | 11,344 | 0.70 | 0.5376 | 0.6111 | 0.6797 | 0.7170 | 0.7785 | 0.4022 / 0.9440 |
| Perch v2 | `recording_heldout` | Validation | 2,548 | 0.70 | 0.1937 | 0.3902 | 0.4652 | 0.2082 | 0.4590 | 0.1708 / 0.2944 |
| Perch v2 | `recording_heldout` | Test | 2,689 | 0.70 | 0.2061 | 0.4172 | 0.5126 | 0.1942 | 0.4822 | 0.1878 / 0.2623 |
| BirdNET 3.0 | `site_heldout` | Train | 13,277 | 0.30 | 0.1748 | 0.2185 | 0.3579 | 0.6122 | 0.6447 | 0.1031 / 0.9966 |
| BirdNET 3.0 | `site_heldout` | Validation | 1,985 | 0.30 | 0.0640 | 0.0814 | 0.1180 | 0.0474 | 0.0455 | 0.0383 / 0.3260 |
| BirdNET 3.0 | `site_heldout` | Test | 1,319 | 0.30 | 0.0497 | 0.0512 | 0.0808 | 0.0473 | 0.0289 | 0.0329 / 0.3087 |
| Perch v2 | `site_heldout` | Train | 13,277 | 0.25 | 0.1991 | 0.2493 | 0.3741 | 0.7330 | 0.7442 | 0.1177 / 0.9989 |
| Perch v2 | `site_heldout` | Validation | 1,985 | 0.25 | 0.0613 | 0.0863 | 0.1157 | 0.0435 | 0.0423 | 0.0378 / 0.2816 |
| Perch v2 | `site_heldout` | Test | 1,319 | 0.25 | 0.0604 | 0.0642 | 0.1036 | 0.0491 | 0.0329 | 0.0420 / 0.2706 |

### 1.2 Recording-Level Performance (Max-Pooled Segment Probabilities)

| Model | Regime | Split | Recs | Thresh | Macro F1 | Micro F1 | Weighted F1 | Macro AP | Micro AP | Macro P / R |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| BirdNET 3.0 | `recording_heldout` | Train | 780 | 0.85 | 0.4609 | 0.4977 | 0.5423 | 0.5683 | 0.5959 | 0.3563 / 0.7529 |
| BirdNET 3.0 | `recording_heldout` | Validation | 167 | 0.85 | 0.2696 | 0.3513 | 0.4083 | 0.3170 | 0.4015 | 0.2268 / 0.3926 |
| BirdNET 3.0 | `recording_heldout` | Test | 167 | 0.85 | 0.2389 | 0.3289 | 0.3889 | 0.2562 | 0.3847 | 0.1976 / 0.3688 |
| Perch v2 | `recording_heldout` | Train | 780 | 0.70 | 0.4057 | 0.4277 | 0.4997 | 0.6666 | 0.6960 | 0.2748 / 0.9474 |
| Perch v2 | `recording_heldout` | Validation | 167 | 0.70 | 0.2309 | 0.2762 | 0.3677 | 0.2865 | 0.4068 | 0.1697 / 0.4765 |
| Perch v2 | `recording_heldout` | Test | 167 | 0.70 | 0.2160 | 0.2600 | 0.3597 | 0.2805 | 0.3921 | 0.1614 / 0.4364 |
| BirdNET 3.0 | `site_heldout` | Train | 852 | 0.70 | 0.2817 | 0.3232 | 0.4103 | 0.5643 | 0.5684 | 0.1767 / 0.9281 |
| BirdNET 3.0 | `site_heldout` | Validation | 147 | 0.70 | 0.1008 | 0.1232 | 0.1412 | 0.1129 | 0.0790 | 0.0670 / 0.2709 |
| BirdNET 3.0 | `site_heldout` | Test | 115 | 0.70 | 0.0969 | 0.0968 | 0.1145 | 0.1277 | 0.0623 | 0.0731 / 0.2613 |
| Perch v2 | `site_heldout` | Train | 852 | 0.55 | 0.2658 | 0.2969 | 0.3762 | 0.6806 | 0.6715 | 0.1615 / 0.9807 |
| Perch v2 | `site_heldout` | Validation | 147 | 0.55 | 0.1008 | 0.1301 | 0.1441 | 0.0916 | 0.0697 | 0.0612 / 0.3616 |
| Perch v2 | `site_heldout` | Test | 115 | 0.55 | 0.1203 | 0.1262 | 0.1531 | 0.1259 | 0.0707 | 0.0806 / 0.3725 |

Per-species precision, recall, F1, AP, and support for all 47/39 eligible species are recorded in [phase8_eval_report.json](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/phase8_eval_report.json) (e.g., `gyhcaf1` F1 `0.9122` BirdNET / `0.9217` Perch v2; `rewbul` `0.7422` / `0.8135`; `insbab1` `0.0927` / `0.1485`).

---

## 2. Diagnosis: Overfitting, Underfitting, Distribution Shift & Imbalance

The evidence points to a **combination of (a) moderate rare-class overfitting in high-dimensional linear heads, (b) severe site-level distribution shift, and (c) extreme long-tail class imbalance** — **not underfitting**:

1. **No Underfitting:** Training Micro AP (`0.6904` BirdNET, `0.7785` Perch v2) and Macro AP (`0.6003` BirdNET, `0.7170` Perch v2) on `recording_heldout` are high, confirming the frozen embeddings + `LogisticRegression` heads have ample capacity to separate training classes.
2. **Moderate Rare-Class Overfitting (`recording_heldout`):**
   - There is a substantial **Train-to-Validation** gap (`Macro F1`: `0.5433 -> 0.1970` BirdNET; `0.5376 -> 0.1937` Perch v2; `Macro AP`: `0.6003 -> 0.1987` BirdNET; `0.7170 -> 0.2082` Perch v2), whereas **Validation-to-Test** is closely aligned (`Micro F1`: `0.4190 -> 0.4169` BirdNET; `0.3902 -> 0.4172` Perch v2).
   - Learning curves ([stage8a_diagnostic_learning_curves.png](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/stage8a_diagnostic_learning_curves.png)) show BirdNET Val Macro F1 rising monotonically from `0.1347` (`20%` / `2,315` segs) to `0.1970` (`100%` / `11,344` segs) while Train Macro F1 declines (`0.5889 -> 0.5433`). Perch v2 Val Macro F1 rises from `0.1286` (`20%`) to `0.2029` (`80%`) and `0.1937` (`100%`). With `1,280`/`1,536` features and `class_weight="balanced"` (`C=1.0` fixed without regularization tuning), rare classes with only 3–10 training recordings overfit.
3. **Severe Site-Level Distribution Shift (`site_heldout`):**
   - Training Macro AP remains high (`0.6122` BirdNET, `0.7330` Perch v2), but held-out site validation and test collapse (`Seg Macro F1`: `0.0640 -> 0.0497` BirdNET; `0.0613 -> 0.0604` Perch v2; `Seg Macro AP`: `0.0474 -> 0.0473` BirdNET; `0.0435 -> 0.0491` Perch v2).
   - Holding out 7 entire sites out of 45 exposes strong acoustic background/habitat shift and site-concentrated species distributions (e.g., site `001` alone contains `284` of `1,115` recordings).
4. **Long-Tail Class Imbalance:**
   - `69` of `116` species are excluded from `recording_heldout` (`77` from `site_heldout`). Even among eligible species, Micro F1 (`0.4169–0.4172`) and Weighted F1 (`0.4700–0.5126`) are more than double Macro F1 (`0.1708–0.2061`).

---

## 3. Audio Input Compatibility Audit

Verified directly against `src/dataset/phase8_soundscape_segments.py`, `src/training/phase8_feature_extraction.py`, and the installed `birdnet` package:

- **Native Audio:** All `1,115` FLAC files are `32,000 Hz`, mono (`1` channel). Segmentation extracted `16,480` exact `5.0 s` windows (`160,000` samples) and `101` trailing `2.0–4.99 s` windows (`64,000–159,680` samples); windows `< 2.0 s` were excluded.
- **Perch v2 (`AcousticModelPerchV2`):** Native window is `5.0 s` at `32,000 Hz` (`160,000` samples), bandpass `0–15,000 Hz`. Resampling is a no-op on `32,000 Hz` FLACs; `5.0 s` segments map 1:1 to a single Perch v2 window (trailing `2.0–4.99 s` segments are padded to `5.0 s`).
- **BirdNET 3.0 (`AcousticModelV3_0`):** Native sample rate is `32,000 Hz` (`96,000` samples per `3.0 s` default window), bandpass `0–15,000 Hz`. Because `encode_arrays()` was called with its default `segment_size_s=3.0`, each `5.0 s` input array was internally split into a `3.0 s` chunk (`0–3 s`) and a padded `2.0 s` chunk (`3–5 s`), then mean-pooled and L2-normalized via `pool_recording_embedding()`.
- **Comparability:** Both models operated on the exact same `16,581` `5.0 s` audio arrays at `32,000 Hz` with `0–15,000 Hz` bandpass, producing aligned segment-level and recording-level evaluation units—with the documented structural difference that BirdNET 3.0 pooled 3 s sub-windows inside each 5 s segment while Perch v2 encoded the full 5 s window natively.

---

## 4. Dataset & Split Audit

- **Why `1,115` recordings became `1,114`:** The single excluded file is `WGH_0282_001_20181204_165000.flac`. All `4` of its rows in `annotation.csv` (`193.0–193.8 s` and `202.3–203.2 s`, duplicated) are labeled `"????"` (unmapped); excluding `"????"` left zero valid annotations for that recording.
- **Leakage & Split Isolation:** Verified `0` cross-dataset SHA-256 duplicates vs Stages 1–7, `0` overlapping recordings across train/val/test in `recording_heldout` (`780/167/167`), and `0` overlapping sites or recordings across train/val/test in `site_heldout` (`31/7/7` sites).
- **Validation-Only Selection:** Verified in `src/training/phase8_multilabel_eval.py` that classifiers are fit only on `train`, model selection and threshold calibration (`0.10–0.85`) use `validation` only, and `test` is evaluated once.
- **Species Coverage:** `recording_heldout`: `47` eligible, `69` excluded (`< 3` train recs or `0` val/test recs). `site_heldout`: `39` eligible, `77` excluded.

---

## 5. Threshold & Class Imbalance Analysis (Validation-Only Per-Species Thresholds)

| Model | Regime | Level | Global Thresh (Macro F1 / Micro F1 / Macro P / Macro R) | Per-Species Val-Calibrated (Macro F1 / Micro F1 / Macro P / Macro R) |
|---|---|---|---|---|
| BirdNET 3.0 | `recording_heldout` | Segment | `0.1708 / 0.4169 / 0.1762 / 0.1887` (`t=0.80`) | `0.1545 / 0.1996 / 0.1429 / 0.3427` |
| BirdNET 3.0 | `recording_heldout` | Recording | `0.2389 / 0.3289 / 0.1976 / 0.3688` (`t=0.85`) | `0.2079 / 0.2023 / 0.1771 / 0.4086` |
| Perch v2 | `recording_heldout` | Segment | `0.2061 / 0.4172 / 0.1878 / 0.2623` (`t=0.70`) | `0.1708 / 0.2379 / 0.1568 / 0.3565` |
| Perch v2 | `recording_heldout` | Recording | `0.2160 / 0.2600 / 0.1614 / 0.4364` (`t=0.70`) | `0.2064 / 0.1967 / 0.1703 / 0.4464` |

**Finding:** Unconstrained per-species threshold optimization on small validation sets **increases Macro Recall** (`+0.09` to `+0.15`) **but degrades both Macro F1 and Micro F1 on test** because rare classes with few validation positives pick overly low thresholds (`median 0.50–0.60` vs global `0.70–0.80`), causing a precision collapse (`Micro P`: `0.4011 -> 0.1216` BirdNET; `0.3388 -> 0.1480` Perch v2).

---

## 6. Ranked Recommendations

1. **Tune L2 Regularization (`C` / `alpha`) on Validation (High Priority):** Sweep `C in {0.01, 0.05, 0.1, 0.5, 1.0}` (and compare `class_weight=None` vs `"balanced"`) to close the large Train–Val gap on `1,280`/`1,536`-dim embeddings.
2. **Use Regularized / Shrunk Per-Species Thresholds (High Priority):** Only deviate from the global threshold when validation positive support `>= 10` (or shrink `t_j` toward `t_global`) instead of unconstrained per-species tuning.
3. **Stratified Site-Group Splitting & Site-Aware Normalization (Medium Priority):** Replace random shuffling of the 45 sites (where site `001` has 284 recordings) with stratified group k-fold / balanced site allocation, and test per-site/per-recording feature centering (PCEN or mean-subtraction) to reduce site shift.
4. **Explicitly Align BirdNET 3.0 Windowing (Low–Medium Priority):** Evaluate `segment_size_s=5.0` (or `overlap_duration_s=1.0`) in BirdNET 3.0 so the trailing `[3–5 s]` sub-window is not zero-padded to 3.0 s.

---

## Test Verification
- Ran `pytest tests/test_phase8_soundscape.py -q` without modifying any existing artifacts: **`6 passed in 4.47s`**.
- Saved diagnostic artifacts: [stage8a_diagnostic_audit.md](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/stage8a_diagnostic_audit.md), [stage8a_diagnostic_audit.json](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/stage8a_diagnostic_audit.json), and [stage8a_diagnostic_learning_curves.png](file:///D:/OotyHacks/HACKHERE/datasets/phase8/reports/stage8a_diagnostic_learning_curves.png).