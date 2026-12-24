# Phase 4 — Missing Data Requirements (Beyond the Canopy)

> **Status:** Discovery & Inventory only. No new datasets downloaded.

## 1. Critical Modality Gaps (0% Currently Acquired)
- **Video (Category C):** `0` video files on disk. Verified candidates discovered on LILA (`Desert Lion Conservation` 199 videos, `NZ Thermal` 121,190 thermal clips) — both lack Western Ghats/Indian species. **Need:** Organiser-supplied or India/WG camera-trap video sequences with CC0/CC-BY/CC-BY-SA or hackathon reuse permission.
- **Geospatial / Satellite / DEM (Category E):** `0` rasters or boundary layers on disk. Verified open sources ready for AOI-clipped selective acquisition (`ESA WorldCover 10m`, `NASA SRTM 30m`, `NASA GEDI`, `Copernicus Sentinel-2`, `Hansen GFC`, `HydroSHEDS`).
- **Environmental Measurements (Category F):** `0` climate, soil, water-quality, or air-quality layers on disk. Commercial-safe replacements identified (`ERA5`, `CHIRPS`, `SoilGrids 250m`, `GEMStat` open subset, `OpenAQ` provider-filtered).
- **Habitat & Canopy Structure (Category G):** `0` habitat polygons or canopy-height layers on disk (only tabular species distributions).
- **Temporal / Phenology / Long-Term Monitoring (Category H):** `0` seasonal/flowering/migration/effort-controlled tables on disk (`Bisle Frog Watch`, `EOD eBird GBIF`, `Dryad WG Flowering`, `Dryad WG Reptiles`, `Dryad WG Hornbills` ready).
- **Ecological Relationships & Interactions (Category I):** `0` interaction edges on disk — **GloBI verified live hits for 22/22 target species**, plus `GRIIS India` invasive checklist.
- **Scientific Annotations & Negative Observations (Category J):** `0` bounding boxes, `0` segmentation masks, `0` audio time-frequency boxes, and `0` confirmed empty/negative camera-trap frames on disk.
- **Additional Scientific Data (Category K):** `0` eDNA/barcoding/telemetry/human-wildlife conflict/track/nest datasets on disk. Note: evaluate necessity before acquiring heavy genomic archives.

## 2. Species-Level & Taxonomic Gaps (Existing 22 Target Species)
- **Zero audio (9/18 animal species):** *Jamides celeno*, *Leptosia nina*, *Neptis hylas* (butterflies), *Oreochromis niloticus*, *Ocypode ceratophthalmus*, *Etroplus suratensis* (aquatic), *Calotes versicolor*, *Calotes calotes*, *Varanus bengalensis* (reptiles). Respect **Phase 3E feasibility findings** — do not force acoustic acquisition for non-vocal taxa.
- **Low audio (1–3 clips):** *Hoplobatrachus tigerinus* (1), *Euphlyctis cyanophlyctis* (1), *Axis axis* (2), *Macaca radiata* (2), *Zosterops palpebrosus* (3).
- **Missing text descriptions (2 plants):** *Calotropis gigantea* and *Asystasia gangetica* (Wikipedia REST HTTP 429 during Phase 3).
- **Missing text distribution rows (3 butterflies):** *Jamides celeno*, *Leptosia nina*, *Neptis hylas* (`0` rows in `habitats_and_distribution.csv`).
- **Sparse WG GBIF occurrences (<100):** *Oreochromis niloticus* (`39`), *Ocypode ceratophthalmus* (`62`).
- **Fewer than 150 verified images:** *Etroplus suratensis* (`112`).
- **Taxonomy conflict unresolved:** *Oreochromis niloticus* & *Etroplus suratensis* (`order`: `Cichliformes` in COL vs `Perciformes` in GBIF Backbone).
- **Ecosystem breadth beyond 22 species:** Fungi, bryophytes, lichens, freshwater invertebrates, bats, nocturnal owls, and endemic Western Ghats flora/herpetofauna are **not yet acquired** as images.

## 3. Geographic & Edge-Case Gaps
- **South Asia outside India (`3_South_Asia`):** `0` dedicated Sri Lanka / Nepal / Bhutan / Bangladesh / Pakistan datasets verified in this inventory (even though GBIF holds ~8.0M non-India South Asia occurrences in the 6-country total `65,513,150`).
- **Protected-area boundaries:** `WDPA` is restricted for commercial use; need official open government boundary layers or organiser-supplied AOI polygons for Nilgiris/Ooty.
- **Real-world hard visual conditions:** No infrared/night-time stills, underwater turbidity frames, heavily occluded/blurred bursts, multi-animal scenes, or confirmed empty negatives acquired yet.
- **Human-wildlife conflict, tracks/scats, nests/burrows, conservation interventions:** No verified open CC0/CC-BY/CC-BY-SA Indian datasets identified in this pass — ideal candidates to request from hackathon organisers.