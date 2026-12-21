# Beyond the Canopy — HACKHERE

AI-powered biodiversity discovery platform for **OOTY HACKS 2026, Mission 02: Beyond the Canopy**.

> **Current Stage: Phase 1 — Dataset Management Infrastructure.**
> No datasets have been downloaded and no model training has started.

## Quick Start (Phase 1 Verification)

Run from the project root in Windows PowerShell:

```powershell
# Run unit tests (uses small synthetic fixtures only; zero network calls)
pytest -v
```

Verify metadata registry export:

```powershell
python -c "from src.dataset.dataset_registry import DatasetRegistry; from src.utils.path_manager import PathManager; pm = PathManager.from_root(); DatasetRegistry().export_csv(pm.dataset_sources_csv); print('Exported:', pm.dataset_sources_csv)"
```

## Configuration

- [configs/dataset_config.yaml](configs/dataset_config.yaml) — global paths, safety flags (`allow_downloads: false`, `dry_run: true`), validation thresholds, and split ratios (`70/15/15`).
- [configs/animal_config.yaml](configs/animal_config.yaml) — animal species selection template (all entries `enabled: false`).
- [configs/plant_config.yaml](configs/plant_config.yaml) — plant species selection template (all entries `enabled: false`).
- [configs/training_config.yaml](configs/training_config.yaml) — placeholder hardware/training config (not active in Phase 1).

## Documentation

- [docs/architecture.md](docs/architecture.md) — pipeline architecture and safety guarantees.
- [docs/dataset_guide.md](docs/dataset_guide.md) — supported datasets, licences, restrictions, and selection syntax.
- [docs/development_log.md](docs/development_log.md) — phase-by-phase progress log.

## Safety Guarantees

- Never downloads full large datasets automatically.
- Never invents image URLs or dataset metadata.
- Never silently discards invalid, corrupt, or failed images.
- Uses canonical scientific names and never mixes unrelated species.
- Preserves original downloaded images during validation and splitting.
