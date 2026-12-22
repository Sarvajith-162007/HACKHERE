# Evaluation Report — plants_4_species

- **Architecture:** `efficientnet_b0`
- **Device:** `cuda` | **Epochs:** `10` | **Train time:** `77.5s`
- **Classes:** `4` | **Test samples:** `118`
- **Top-1 Accuracy:** **`95.76%`**
- **Top-3 Accuracy:** **`100.00%`**
- **Macro F1:** **`95.73%`** | **Weighted F1:** **`95.75%`**

## Open-Set Unknown-Species Rejection (MSP)
- **Known vs Unknown AUROC:** **`0.8823`**
- **Mean MSP (known / unknown):** `0.8890` / `0.6061`
- **Balanced rejection threshold:** `0.85` (balanced acc `80.2%`)
- **FPR (unknown accepted @ 95% known TPR):** `51.7%` (threshold `0.56`)

- **Full metrics JSON:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/plants/metrics.json`
- **Confusion matrix:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/plants/test_confusion_matrix.png`
- **Per-class CSV:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/plants/test_per_class_metrics.csv`
