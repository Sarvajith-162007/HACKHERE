# Stage 8A Western Ghats Soundscape Evaluation Report

- Generated (UTC): `2026-12-24T11:31:27.487088+00:00`
- BirdNET 3.0 embeddings: `16581` valid / `16581` total (`1280` dims)
- Perch v2 embeddings: `16581` valid / `16581` total (`1536` dims)

## Model & Regime Comparison (Held-Out Test)

| Model | Split Regime | Eligible Species | Best Classifier | Seg Macro F1 | Seg Micro F1 | Seg mAP | Rec Macro F1 | Rec Micro F1 | Rec mAP |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `birdnet_v3` | `recording_heldout` | 47 | `logistic_regression` | 0.1708 | 0.4169 | 0.1652 | 0.2389 | 0.3289 | 0.2562 |
| `birdnet_v3` | `site_heldout` | 39 | `logistic_regression` | 0.0497 | 0.0512 | 0.0473 | 0.0969 | 0.0968 | 0.1277 |
| `perch_v2` | `recording_heldout` | 47 | `logistic_regression` | 0.2061 | 0.4172 | 0.1942 | 0.2160 | 0.2600 | 0.2805 |
| `perch_v2` | `site_heldout` | 39 | `logistic_regression` | 0.0604 | 0.0642 | 0.0491 | 0.1203 | 0.1262 | 0.1259 |

## Excluded Insufficient-Sample Species
- Recording-held-out excluded: `69` species (retained in raw dataset for exploratory analysis, excluded from 3-way quantitative test).
- Site-held-out excluded: `77` species.

## Stage 7 Comparison Note
Stage 7 (181 expanded field recordings, 8 single-label species across birds/amphibians/mammals) and Stage 8A (1,114 Western Ghats soundscape recordings / 16,581 5s multilabel segments, 47 recording-held-out & 39 site-held-out bird species across 45 sites) are independent benchmarks and were NOT merged.

## Generated Visualizations
- `stage8_species_distribution.png`
- `stage8_class_imbalance.png`
- `stage8_recording_duration_distribution.png`
- `stage8_split_distribution.png`
- `stage8_birdnet_vs_perch_metrics.png`
- `stage8_per_species_f1_comparison.png`
- `stage8_pr_curves.png`
- `stage8_top_species_confusion_summary.png`
