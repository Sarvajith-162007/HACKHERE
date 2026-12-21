"""Portable, Windows-compatible project path resolution for HACKHERE.

No personal directories are hardcoded. The project root is resolved from:
1. An explicit ``root_dir`` argument.
2. The ``HACKHERE_ROOT`` environment variable, if set.
3. Two levels above this file (``<root>/src/utils/path_manager.py``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def resolve_project_root(root_dir: str | Path | None = None) -> Path:
    """Resolve the project root directory without hardcoded personal paths."""
    if root_dir is not None:
        return Path(root_dir).resolve()
    env_root = os.environ.get("HACKHERE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def to_posix_relative(path: str | Path, root: Path) -> str:
    """Return a portable POSIX-style relative path inside ``root``."""
    p = Path(path).resolve()
    try:
        return p.relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Safely load a YAML configuration file and validate that it is a mapping."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level in {path}, got {type(data).__name__}")
    return data


@dataclass(frozen=True)
class PathManager:
    """Manages all standard directory and file paths inside the HACKHERE project."""

    root: Path

    @classmethod
    def from_root(cls, root_dir: str | Path | None = None) -> "PathManager":
        """Create a :class:`PathManager` rooted at ``root_dir`` or auto-detected root."""
        return cls(root=resolve_project_root(root_dir))

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def animals_dir(self) -> Path:
        return self.datasets_dir / "animals"

    @property
    def plants_dir(self) -> Path:
        return self.datasets_dir / "plants"

    @property
    def metadata_dir(self) -> Path:
        return self.datasets_dir / "metadata"

    @property
    def splits_dir(self) -> Path:
        return self.datasets_dir / "splits"

    @property
    def reports_dir(self) -> Path:
        return self.datasets_dir / "reports"

    @property
    def processed_dir(self) -> Path:
        return self.datasets_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    # Standard metadata CSV files
    @property
    def image_records_csv(self) -> Path:
        return self.metadata_dir / "image_records.csv"

    @property
    def species_catalog_csv(self) -> Path:
        return self.metadata_dir / "species_catalog.csv"

    @property
    def dataset_sources_csv(self) -> Path:
        return self.metadata_dir / "dataset_sources.csv"

    @property
    def download_manifest_csv(self) -> Path:
        return self.metadata_dir / "download_manifest.csv"

    @property
    def failed_downloads_csv(self) -> Path:
        return self.metadata_dir / "failed_downloads.csv"

    # Standard report JSON files
    @property
    def dataset_summary_json(self) -> Path:
        return self.reports_dir / "dataset_summary.json"

    @property
    def data_quality_report_json(self) -> Path:
        return self.reports_dir / "data_quality_report.json"

    def ensure_within_root(self, candidate: str | Path) -> Path:
        """Validate that ``candidate`` resolves inside ``self.root`` to prevent path escape."""
        resolved_root = self.root.resolve()
        resolved_target = Path(candidate).resolve()
        try:
            resolved_target.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"Path escapes project root ({resolved_root}): {resolved_target}"
            ) from exc
        return resolved_target

    def species_dir(self, kingdom: str, category: str, species_id: str) -> Path:
        """Return the species-level image directory inside the project root."""
        target = self.datasets_dir / kingdom / category / species_id
        return self.ensure_within_root(target)

    def split_csv(self, kingdom: str, split_name: str) -> Path:
        """Return path for ``datasets/splits/<kingdom>_<split_name>.csv``."""
        if kingdom not in {"animals", "plants"}:
            raise ValueError(f"Unsupported kingdom: {kingdom!r}")
        if split_name not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported split name: {split_name!r}")
        return self.splits_dir / f"{kingdom}_{split_name}.csv"

    def relative_posix(self, path: str | Path) -> str:
        """Convert a path under the project root to POSIX-style relative string."""
        return to_posix_relative(path, self.root)

    def ensure_core_dirs(self) -> None:
        """Create core metadata/splits/reports/logs directories if missing."""
        for directory in (
            self.animals_dir,
            self.plants_dir,
            self.metadata_dir,
            self.splits_dir,
            self.reports_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
