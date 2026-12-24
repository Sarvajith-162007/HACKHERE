"""Reproducible evaluation report writer (JSON + Markdown) for HACKHERE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
