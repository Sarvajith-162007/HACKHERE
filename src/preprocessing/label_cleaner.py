"""Missing-label, invalid-taxonomy, and class-distribution auditing."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable

from src.dataset.taxonomy_mapper import validate_taxonomy


@dataclass
class LabelAuditReport:
    """Audit summary of label completeness, taxonomic validity, and class balance."""

    total_records: int
    valid_records: int
    missing_label_count: int
    invalid_taxonomy_count: int
    issues: list[dict[str, str]]
    class_distribution_by_kingdom: dict[str, dict[str, int]]
    category_distribution: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_labels(records: Iterable[dict[str, str]]) -> LabelAuditReport:
    """Audit metadata records without modifying or discarding any entries."""
    total = 0
    valid = 0
    missing_label = 0
    invalid_tax = 0
    issues: list[dict[str, str]] = []
    by_kingdom: dict[str, Counter[str]] = {"animals": Counter(), "plants": Counter()}
    by_cat: Counter[str] = Counter()

    for rec in records:
        total += 1
        img_id = rec.get("image_id") or rec.get("original_image_id") or f"row_{total}"
        sci = (rec.get("scientific_name") or "").strip()
        kingdom = (rec.get("kingdom") or "").strip()
        category = (rec.get("biological_category") or "").strip()

        if not sci or not kingdom or not category:
            missing_label += 1
            issues.append(
                {
                    "image_id": img_id,
                    "issue_type": "missing_label",
                    "detail": f"scientific_name={sci!r}, kingdom={kingdom!r}, category={category!r}",
                }
            )
            continue

        tax = validate_taxonomy(sci, kingdom, category)
        if not tax.is_valid:
            invalid_tax += 1
            issues.append(
                {
                    "image_id": img_id,
                    "issue_type": tax.status,
                    "detail": f"{sci!r}: {tax.reason}",
                }
            )
            continue

        valid += 1
        by_kingdom.setdefault(tax.kingdom, Counter())[tax.scientific_name] += 1
        by_cat[tax.category] += 1

    return LabelAuditReport(
        total_records=total,
        valid_records=valid,
        missing_label_count=missing_label,
        invalid_taxonomy_count=invalid_tax,
        issues=issues,
        class_distribution_by_kingdom={k: dict(v.most_common()) for k, v in by_kingdom.items()},
        category_distribution=dict(by_cat.most_common()),
    )
