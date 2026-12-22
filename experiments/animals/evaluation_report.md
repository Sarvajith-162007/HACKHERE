# Evaluation Report — animals_18_species

- **Architecture:** `efficientnet_b0`
- **Device:** `cuda` | **Epochs:** `10` | **Train time:** `731.7s`
- **Classes:** `18` | **Test samples:** `521`
- **Top-1 Accuracy:** **`89.64%`**
- **Top-3 Accuracy:** **`97.70%`**
- **Macro F1:** **`89.69%`** | **Weighted F1:** **`89.73%`**

## Open-Set Unknown-Species Rejection (MSP)
- **Known vs Unknown AUROC:** **`0.7587`**
- **Mean MSP (known / unknown):** `0.8557` / `0.5800`
- **Balanced rejection threshold:** `0.58` (balanced acc `75.8%`)
- **FPR (unknown accepted @ 95% known TPR):** `61.7%` (threshold `0.44`)

- **Full metrics JSON:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/animals/metrics.json`
- **Confusion matrix:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/animals/test_confusion_matrix.png`
- **Per-class CSV:** `C:/Users/sarva_gkmekek/Desktop/HACKHERE_FILES/experiments/animals/test_per_class_metrics.csv`
