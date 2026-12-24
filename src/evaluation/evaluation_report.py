"""Evaluation report writers (JSON + Markdown) for trained biodiversity models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_eval_summary_md(exp_dir: Path, title: str, metrics: dict[str, Any]) -> Path:
    """Write sprint vision/audio evaluation summary markdown."""
    tm = metrics.get("test_metrics", {})
    os_m = metrics.get("open_set_unknown_rejection", {})
    lines = [
        f"# {title}",
        "",
        f"- **Architecture:** `{metrics.get('backbone', 'n/a')}`",
        f"- **Device:** `{metrics.get('device', 'n/a')}` | **Epochs:** `{metrics.get('epochs', 'n/a')}` | **Train time:** `{metrics.get('train_seconds', 'n/a')}s`",
        f"- **Classes:** `{tm.get('num_classes', 0)}` | **Test samples:** `{tm.get('samples', 0)}`",
        f"- **Top-1 Accuracy:** **`{tm.get('top1_accuracy', 0)*100:.2f}%`**",
        f"- **Top-3 Accuracy:** **`{tm.get('top3_accuracy', 0)*100:.2f}%`**",
        f"- **Macro F1:** **`{tm.get('macro_f1', 0)*100:.2f}%`** | **Weighted F1:** **`{tm.get('weighted_f1', 0)*100:.2f}%`**",
    ]
    if os_m.get("available"):
        lines += [
            "",
            "## Open-Set Unknown-Species Rejection (MSP)",
            f"- **Known vs Unknown AUROC:** **`{os_m['auroc_known_vs_unknown']:.4f}`**",
            f"- **Mean MSP (known / unknown):** `{os_m['known_mean_msp']:.4f}` / `{os_m['unknown_mean_msp']:.4f}`",
            f"- **Balanced rejection threshold:** `{os_m['balanced_threshold']:.2f}` (balanced acc `{os_m['balanced_accuracy']*100:.1f}%`)",
            f"- **FPR (unknown accepted @ 95% known TPR):** `{os_m['fpr_unknown_accepted_at_95tpr']*100:.1f}%` (threshold `{os_m['threshold_at_95pct_known_tpr']:.2f}`)",
        ]
    lines += [
        "",
        f"- **Full metrics JSON:** `{exp_dir.as_posix()}/metrics.json`",
        f"- **Confusion matrix:** `{exp_dir.as_posix()}/{tm.get('confusion_matrix_png', '')}`",
        f"- **Per-class CSV:** `{exp_dir.as_posix()}/{tm.get('per_class_csv', '')}`",
    ]
    out = exp_dir / "evaluation_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def save_evaluation_report(
    report: dict[str, Any],
    json_path: Path,
    md_path: Path | None = None,
    title: str = "Evaluation Report",
) -> None:
    """Persist evaluation metrics to JSON and an optional Markdown summary."""
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if md_path is not None:
        md_path = Path(md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# {title}", ""]
        if "test_metrics" in report:
            tm = report["test_metrics"]
            lines.extend(
                [
                    f"- **Accuracy:** {tm.get('accuracy')}",
                    f"- **Macro F1:** {tm.get('macro_f1')}",
                    f"- **Weighted F1:** {tm.get('weighted_f1')}",
                ]
            )
            if "top3_accuracy" in tm:
                lines.append(f"- **Top-3 Accuracy:** {tm['top3_accuracy']}")
            lines.extend(["", "## Per-Class Test Metrics", "", "| Class | Precision | Recall | F1 | Support |", "| :--- | ---: | ---: | ---: | ---: |"])
            for cls_name, stats in (tm.get("per_class") or {}).items():
                lines.append(
                    f"| {cls_name} | {stats['precision']:.4f} | {stats['recall']:.4f} | {stats['f1']:.4f} | {stats['support']} |"
                )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
