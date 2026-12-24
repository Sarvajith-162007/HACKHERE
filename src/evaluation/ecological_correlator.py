"""Late-fusion ecological evidence correlation using curated repository resources.

Correlates an observation's actual location, timestamp, and predicted/observed
species with:
- Canonical taxonomy & species profiles (datasets/text/)
- GloBI biotic interactions (datasets/phase5a/)
- ESA WorldCover 10m AOI clips (datasets/phase5e/)
- Copernicus DEM GLO-90 elevation (datasets/phase5b/)
- NASA POWER monthly climate records (datasets/phase5b/)

Strictly distinguishes direct observation metadata from inferred ecological
context, preserves source provenance on every field, and never fabricates
missing coordinates/timestamps or suppresses unexpected species.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import rasterio

from src.dataset.taxonomy_mapper import make_species_id

WORLDCOVER_LABELS: dict[int, str] = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}


def _parse_float(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


class EcologicalCorrelator:
    """Read-only ecological & geospatial context correlator."""

    def __init__(
        self,
        root_dir: str | Path,
        max_nasa_distance_deg: float = 1.0,
        min_year: int = 2020,
        max_year: int = 2024,
    ) -> None:
        self.root = Path(root_dir)
        self.max_nasa_distance_deg = max_nasa_distance_deg
        self.min_year = min_year
        self.max_year = max_year

        self.taxonomy_by_species: dict[str, dict[str, str]] = {}
        self.profiles_by_species: dict[str, dict[str, str]] = {}
        self.globi_summary: dict[str, dict[str, Any]] = {}
        self.nasa_stations: dict[tuple[float, float], list[dict[str, str]]] = defaultdict(list)
        self.worldcover_paths: list[Path] = []
        self.dem_paths: list[Path] = []

        self._load_resources()

    def _load_resources(self) -> None:
        # 1. Taxonomy
        tax_path = self.root / "datasets/text/taxonomy.csv"
        if tax_path.exists():
            with tax_path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    sci = (row.get("scientific_name") or "").strip()
                    if sci:
                        sp_id = make_species_id(sci)
                        if sp_id not in self.taxonomy_by_species:
                            self.taxonomy_by_species[sp_id] = row

        # 2. Species profiles
        prof_path = self.root / "datasets/text/species_profiles.jsonl"
        if prof_path.exists():
            with prof_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    sci = (obj.get("scientific_name") or "").strip()
                    if sci:
                        sp_id = make_species_id(sci)
                        if sp_id not in self.profiles_by_species:
                            self.profiles_by_species[sp_id] = obj

        # 3. GloBI interactions
        globi_path = self.root / "datasets/phase5a/interactions/DS_GLOBI_INTERACTIONS/globi_22_target_species_interactions.csv"
        if globi_path.exists():
            counts: dict[str, int] = Counter()
            types: dict[str, Counter[str]] = defaultdict(Counter)
            with globi_path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    q_sp = (row.get("queried_target_species") or "").strip()
                    if q_sp:
                        sp_id = make_species_id(q_sp)
                        counts[sp_id] += 1
                        itype = (row.get("interaction_type") or "").strip()
                        if itype:
                            types[sp_id][itype] += 1
            for sp_id, cnt in counts.items():
                self.globi_summary[sp_id] = {
                    "interaction_count": cnt,
                    "top_interaction_types": dict(types[sp_id].most_common(3)),
                }

        # 4. NASA POWER monthly climate
        nasa_path = self.root / "datasets/phase5b/environmental/nasa_power_wg_16stations_monthly_2020_2024.csv"
        if nasa_path.exists():
            with nasa_path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    lat = _parse_float(row.get("latitude"))
                    lon = _parse_float(row.get("longitude"))
                    if lat is not None and lon is not None:
                        self.nasa_stations[(lat, lon)].append(row)

        # 5. Geospatial rasters (WorldCover & Copernicus DEM)
        wc_dir = self.root / "datasets/phase5e/habitat/esa_worldcover"
        if wc_dir.exists():
            self.worldcover_paths = sorted(wc_dir.glob("*.tif"))

        dem_dir = self.root / "datasets/phase5b/terrain"
        if dem_dir.exists():
            self.dem_paths = sorted(dem_dir.glob("*.tif"))

    def _sample_raster(self, paths: list[Path], lat: float, lon: float) -> tuple[float | int | None, str | None]:
        for path in paths:
            try:
                with rasterio.open(path) as src:
                    b = src.bounds
                    if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
                        vals = list(src.sample([(lon, lat)]))
                        if vals and len(vals[0]) > 0:
                            v = vals[0][0]
                            if src.nodata is not None and v == src.nodata:
                                continue
                            return float(v), path.name
            except Exception:
                continue
        return None, None

    def _correlate_nasa_power(self, lat: float, lon: float, obs_date: str | None) -> dict[str, Any] | None:
        if not self.nasa_stations or not obs_date or len(obs_date) < 7:
            return None
        try:
            year = int(obs_date[:4])
            month = int(obs_date[5:7])
        except ValueError:
            return None
        if not (self.min_year <= year <= self.max_year):
            return None

        best_coord = None
        best_dist = float("inf")
        for slat, slon in self.nasa_stations:
            d = math.hypot(lat - slat, lon - slon)
            if d < best_dist:
                best_dist = d
                best_coord = (slat, slon)

        if best_coord is None or best_dist > self.max_nasa_distance_deg:
            return None

        ym = f"{year:04d}{month:02d}"
        for row in self.nasa_stations[best_coord]:
            if row.get("year_month") == ym or (row.get("year") == str(year) and row.get("month") == str(month)):
                return {
                    "station_name": row.get("station_name", ""),
                    "station_distance_deg": round(best_dist, 4),
                    "year_month": ym,
                    "t2m_c": _parse_float(row.get("T2M")),
                    "precip_mm_day": _parse_float(row.get("PRECTOTCORR")),
                    "rh2m_pct": _parse_float(row.get("RH2M")),
                    "provenance": "DS_NASA_POWER_WG_16STATIONS (U.S. Gov Public Domain)",
                }
        return None

    def correlate(
        self,
        species_id: str | None = None,
        latitude: Any = None,
        longitude: Any = None,
        observation_date: str | None = None,
        observation_id: str | None = None,
        modality: str = "visual",
    ) -> dict[str, Any]:
        """Return structured direct metadata + inferred ecological context with provenance."""
        lat = _parse_float(latitude)
        lon = _parse_float(longitude)
        date_str = (observation_date or "").strip() or None

        direct_meta = {
            "observation_id": observation_id or None,
            "modality": modality,
            "latitude": lat,
            "longitude": lon,
            "observation_date": date_str,
            "evidence_type": "direct_observation_metadata",
        }

        context: dict[str, Any] = {}
        if species_id:
            if species_id in self.taxonomy_by_species:
                tx = self.taxonomy_by_species[species_id]
                context["taxonomy"] = {
                    "scientific_name": tx.get("scientific_name", ""),
                    "class": tx.get("class", ""),
                    "order": tx.get("order", ""),
                    "family": tx.get("family", ""),
                    "provenance": tx.get("source", "datasets/text/taxonomy.csv"),
                    "evidence_scope": "species_level",
                    "evidence_type": "inferred_ecological_context",
                }
            if species_id in self.globi_summary:
                context["globi_interactions"] = {
                    **self.globi_summary[species_id],
                    "provenance": "DS_GLOBI_INTERACTIONS (CC-BY 4.0)",
                    "evidence_scope": "species_level",
                    "scope_note": "Species-level biotic interactions across GloBI literature/records; NOT a direct observation at this site.",
                    "evidence_type": "inferred_ecological_context",
                }

        if lat is not None and lon is not None:
            wc_val, wc_file = self._sample_raster(self.worldcover_paths, lat, lon)
            if wc_val is not None:
                wc_code = int(wc_val)
                context["land_cover_worldcover_10m"] = {
                    "class_code": wc_code,
                    "class_label": WORLDCOVER_LABELS.get(wc_code, f"Class {wc_code}"),
                    "provenance": f"ESA WorldCover 10m 2021 ({wc_file}, CC-BY 4.0)",
                    "evidence_scope": "observation_level",
                    "evidence_type": "inferred_ecological_context",
                }

            dem_val, dem_file = self._sample_raster(self.dem_paths, lat, lon)
            if dem_val is not None:
                context["elevation_copernicus_dem_90m"] = {
                    "elevation_m": round(dem_val, 1),
                    "provenance": f"Copernicus DEM GLO-90 ({dem_file}, CC-BY 4.0 equiv.)",
                    "evidence_scope": "observation_level",
                    "evidence_type": "inferred_ecological_context",
                }

            nasa = self._correlate_nasa_power(lat, lon, date_str)
            if nasa is not None:
                context["climate_nasa_power"] = {
                    **nasa,
                    "evidence_scope": "observation_level",
                    "evidence_type": "inferred_ecological_context",
                }

        return {
            "direct_observation_metadata": direct_meta,
            "inferred_ecological_context": context,
            "geo_linked": bool(lat is not None and lon is not None),
            "raster_linked": bool("land_cover_worldcover_10m" in context or "elevation_copernicus_dem_90m" in context),
            "climate_linked": bool("climate_nasa_power" in context),
            "globi_linked": bool("globi_interactions" in context),
        }
