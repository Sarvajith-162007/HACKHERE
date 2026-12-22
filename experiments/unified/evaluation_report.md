# Evaluation Report — unified_22_biodiversity

- **Architecture:** `efficientnet_b0`
- **Device:** `cuda` | **Epochs:** `10` | **Train time:** `1104.9s`
- **Classes:** `22` | **Test samples:** `639`
- **Top-1 Accuracy:** **`90.92%`**
- **Top-3 Accuracy:** **`96.24%`**
- **Macro F1:** **`90.80%`** | **Weighted F1:** **`90.90%`**

## Open-Set Unknown-Species Rejection (MSP)
- **Known vs Unknown AUROC:** **`0.6869`**
- **Mean MSP (known / unknown):** `0.8440` / `0.6113`
- **Balanced rejection threshold:** `0.82` (balanced acc `71.1%`)
- **FPR (unknown accepted @ 95% known TPR):** `65.0%` (threshold `0.41`)

- **Full metrics JSON:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/unified/metrics.json`
- **Confusion matrix:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/unified/test_confusion_matrix.png`
- **Per-class CSV:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/unified/test_per_class_metrics.csv`
