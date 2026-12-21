# Phase 4 — Priority Acquisition Plan (Proposed — Awaiting Approval)

> **Reminder:** Nothing in this plan has been downloaded. Available disk space verified at **44.81 GB free** (`16 GB RAM`, Windows 11). Always acquire **AOI-clipped** or **selective** subsets — never full global archives.

## Tier 1 — Immediate High-Value, Lightweight, Open-Licence (<50 MB total)
| Priority | Dataset ID | Why Acquire First | Size | Licence |
|---|---|---|---|---|
| 1 | `DS_GLOBI_INTERACTIONS` | Verified hits for **22/22** target species; unlocks Category I ecological graph (predation, pollination, food webs) | <5 MB (API selective) | CC-BY 4.0 / source CC0 |
| 2 | `DS_ZENODO_TREEGHATSDATA` | Authoritative Western Ghats tree traits & ecology | 0.79 MB | CC-BY 4.0 |
| 3 | `DS_ZENODO_WG_FLORA` | Working checklist of Western Ghats flora (2023) | 0.92 MB | CC-BY 4.0 |
| 4 | `DS_GBIF_BISLE_FROG` | Long-term Western Ghats amphibian monitoring (254 rows) | <1 MB | CC-BY 4.0 |
| 5 | `DS_GBIF_MANAR_NILGIRIS` | Direct southern **Nilgiris** vegetation survey (1,111 rows) | <1 MB | CC-BY 4.0 |
| 6 | `DS_DRYAD_WG_REPTILES` | WG reptile elevational gradients | 0.05 MB | CC0 1.0 |
| 7 | `DS_DRYAD_WG_FROGS` | WG frog spatio-temporal diversification | 6.21 MB | CC0 1.0 |
| 8 | `DS_DRYAD_WG_HORNBILLS` | WG hornbill conservation survey | 0.05 MB | CC0 1.0 |
| 9 | `DS_DRYAD_WG_FLOWERING` | WG seasonal herbaceous flowering phenology | 0.11 MB | CC0 1.0 |
| 10 | `DS_ZENODO_WG_BUTTERFLIES` | Fills habitat/distribution context for WG butterflies | 1.21 MB | CC-BY 4.0 |
| 11 | `DS_GRIIS_INDIA` | Official Indian invasive species register | <1 MB | CC-BY 4.0 |
| 12 | `DS_WIKIPEDIA_EN_TEXT` (retry 2) | Retry *Calotropis gigantea* & *Asystasia gangetica* (HTTP 429 in Phase 3) | <0.1 MB | CC-BY-SA 4.0 |

## Tier 2 — AOI-Clipped Geospatial, Habitat & Environmental Context (~0.5–3 GB for Western Ghats)
1. `DS_NASA_SRTM_DEM` (30m elevation over Western Ghats bbox, Public Domain, ~50–250 MB).
2. `DS_ESA_WORLDCOVER` (10m land cover — WG tiles only, CC-BY 4.0, ~0.2–1.0 GB).
3. `DS_HYDROSHEDS` (Asia/India river & catchment vectors, free incl. commercial).
4. `DS_CHIRPS_RAINFALL` (0.05° monsoon rainfall AOI subset, Public Domain).
5. `DS_COPERNICUS_ERA5` (monthly temp/humidity/wind/soil moisture AOI subset, Copernicus/CC-BY 4.0).
6. `DS_SOILGRIDS_250M` (soil pH/carbon/texture WCS crop over WG, CC-BY 4.0).
7. `DS_GFW_HANSEN_GFC` (30m tree cover loss WG tiles, CC-BY 4.0).
8. `DS_GLOBAL_MANGROVE_WATCH` (243.9 MB coastal baseline v2.5, CC-BY 4.0 — context for crab/estuarine fish).
9. `DS_NASA_GEDI` (canopy height footprints/grid over WG, NASA Open Data).
10. `DS_GBIF_IBP_PUB` (102,081 India/WG occurrence metadata, CC-BY 4.0) & `DS_GBIF_IFP_HERBARIUM` (25,023 South India flora records, CC-BY 4.0).

## Tier 3 — Selective Expansion / Verification Required
- Verify `DS_SOIB_2026_ZENODO` (25.29 MB, MIT licence vs underlying eBird terms) before ingest.
- Verify `DS_INDIAN_ECOACOUSTICS_IEN` public release DOI & licence (highest-value bioacoustic lead for Western Ghats).
- Query `DS_OBIS_INDOBIS` filtering **strictly** to CC0/CC-BY source datasets (exclude aggregate CC-BY-NC).
- Inspect `DS_LILA_CALTECH_CT` (metadata cached) & `DS_LILA_WCS_CT` JSONs for small IR/negative/camera-trap subsets.
- Check `DS_LILA_DESERT_LION` (199 videos) only if organiser-provided wildlife videos are unavailable.
- **Do NOT download full archives:** `DS_INSECTSET459` (77.9 GB > free disk), `DS_PLANTNET_300K_V2` (39.0 GB), `DS_DRYAD_CAMEROON_AUDIO` (176 GB, wrong region), `DS_FSD50K` (23.0 GB, mixed clip licences).

## Tier 4 — Organiser Data Requests (High Leverage for Mission 02)
Request via [phase4_organiser_data_intake_template.csv](../metadata/phase4_organiser_data_intake_template.csv):
- Local Western Ghats / Nilgiris camera-trap images & **videos** (including night/IR and empty negatives).
- Protected-area / corridor polygons & local water/soil sensor logs (replacing restricted `WDPA` and sparse `GEMStat`).
- Verified local bioacoustic recordings (especially *Ocypode ceratophthalmus*, *Oreochromis niloticus*, and low-count frogs/mammals).
- Any human-wildlife conflict, track/scat, nest/burrow, or unidentified biological observation sets.