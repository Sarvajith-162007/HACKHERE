"""Exact (SHA-256) and near-duplicate (perceptual dHash) detection.

Reports duplicate groups and pairs without deleting or altering original files.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class NearDuplicatePair:
    """Pair of distinct image IDs whose perceptual hashes fall within threshold."""

    image_id_a: str
    image_id_b: str
    path_a: str
    path_b: str
    hamming_distance: int


@dataclass
class DuplicateReport:
    """Summary of exact and perceptual duplicates detected in a dataset."""

    exact_duplicate_groups: list[list[dict[str, str]]]
    near_duplicate_pairs: list[NearDuplicatePair]

    def to_dict(self) -> dict[str, object]:
        return {
            "exact_duplicate_group_count": len(self.exact_duplicate_groups),
            "exact_duplicate_groups": self.exact_duplicate_groups,
            "near_duplicate_pair_count": len(self.near_duplicate_pairs),
            "near_duplicate_pairs": [asdict(p) for p in self.near_duplicate_pairs],
        }


def hamming_distance_hex(hash_a: str, hash_b: str) -> int:
    """Compute bitwise Hamming distance between two equal-length hex hashes."""
    if not hash_a or not hash_b or len(hash_a) != len(hash_b):
        raise ValueError(f"Incompatible hashes for Hamming distance: {hash_a!r}, {hash_b!r}")
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def find_exact_duplicates(records: Iterable[dict[str, str]]) -> list[list[dict[str, str]]]:
    """Group records that share the exact same non-empty SHA-256 digest."""
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rec in records:
        digest = (rec.get("sha256") or "").strip().lower()
        if digest:
            by_hash[digest].append(rec)
    return [group for group in by_hash.values() if len(group) > 1]


def find_near_duplicates(
    records: Iterable[dict[str, str]],
    hamming_threshold: int = 4,
    same_species_only: bool = False,
) -> list[NearDuplicatePair]:
    """Detect perceptually similar images using dHash Hamming distance.

    Skips exact SHA-256 matches so exact duplicates and near-duplicates are
    reported separately.
    """
    items = [r for r in records if (r.get("dhash") or "").strip()]
    pairs: list[NearDuplicatePair] = []

    for i in range(len(items)):
        a = items[i]
        ha = a["dhash"].strip().lower()
        sa = (a.get("sha256") or "").strip().lower()
        for j in range(i + 1, len(items)):
            b = items[j]
            if same_species_only and a.get("species_id") != b.get("species_id"):
                continue
            sb = (b.get("sha256") or "").strip().lower()
            if sa and sb and sa == sb:
                continue
            hb = b["dhash"].strip().lower()
            if len(ha) != len(hb):
                continue
            dist = hamming_distance_hex(ha, hb)
            if dist <= hamming_threshold:
                pairs.append(
                    NearDuplicatePair(
                        image_id_a=a.get("image_id", ""),
                        image_id_b=b.get("image_id", ""),
                        path_a=a.get("relative_image_path", ""),
                        path_b=b.get("relative_image_path", ""),
                        hamming_distance=dist,
                    )
                )
    return pairs


def build_duplicate_report(
    records: Iterable[dict[str, str]],
    hamming_threshold: int = 4,
    same_species_only: bool = False,
) -> DuplicateReport:
    """Run exact and perceptual duplicate detection on metadata record dicts."""
    materialized = list(records)
    return DuplicateReport(
        exact_duplicate_groups=find_exact_duplicates(materialized),
        near_duplicate_pairs=find_near_duplicates(
            materialized,
            hamming_threshold=hamming_threshold,
            same_species_only=same_species_only,
        ),
    )
