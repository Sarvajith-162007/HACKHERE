# Development Log — HACKHERE (Beyond the Canopy)

## Phase 1 — Initial Dataset Infrastructure (2026-12-19)

### Completed
- Created full project directory structure inside workspace root (`HACKHERE_FILES`).
- Created safety-first YAML configurations (`dataset_config.yaml`, `animal_config.yaml`, `plant_config.yaml`, placeholder `training_config.yaml`).
- Initialized CSV schemas in `datasets/metadata/` and `datasets/splits/` and JSON report templates in `datasets/reports/`.
- Implemented `src/utils/logging_config.py` and `src/utils/path_manager.py` (portable, Windows-compatible, no hardcoded user paths).
- Implemented `src/dataset/taxonomy_mapper.py` (canonical scientific names, kingdom/category validation, ambiguous label rejection).
- Implemented `src/dataset/dataset_registry.py` covering all 8 specified datasets with verified official links, licences, and access restrictions.
- Implemented `src/dataset/dataset_inspector.py` with per-source metadata adapters (`iNaturalist_2021`, `IP102`, `CUB_200_2011`, `FishNet`, `Caltech_Camera_Traps`, `PlantNet_300K_v2`, `PlantVillage`, `GBIF`, `GenericCSVAdapter`).
- Implemented `src/dataset/dataset_selector.py` for YAML-driven species selection, optional licence filtering, per-species `max_images` caps, and manifest/catalog generation.
- Implemented `src/dataset/dataset_downloader.py` with `dry_run=True` default, resumable acquisition, validation on ingest, and `failed_downloads.csv` logging.
- Implemented `src/preprocessing/image_validator.py`, `duplicate_detector.py`, `label_cleaner.py`, `dataset_splitter.py`, and non-destructive `image_resizer.py`.
- Created placeholder files for future training and evaluation modules (`src/training/`, `src/evaluation/`).
- Added unit tests using small synthetic fixtures in `tests/`.

### Deferred (Awaiting Approval)
- Fetching real metadata JSON/CSV files from external dataset hosts.
- Selective image downloads.
- Model training and evaluation.
- Backend API / frontend UI.

## Phase 2 — Real Dataset Discovery & Species Selection (2026-12-19)

### Completed
- Implemented [dataset_discovery.py](../src/dataset/dataset_discovery.py) reusing Phase 1 `DatasetRegistry`, `DatasetInspector`, `TaxonomyMapper`, and `PathManager`.
- Extended [dataset_selector.py](../src/dataset/dataset_selector.py) with `SelectionPreview`, `preview_selection()`, dataset-source filtering, and optional preferred resolution filtering.
- Updated `INaturalist2021Adapter` to resolve integer licence IDs via the embedded `licenses` table in `val.json`.
- Updated [pytest.ini](../pytest.ini) with `@pytest.mark.network` marker excluded by default.
- Added offline test suite [test_dataset_discovery.py](../tests/test_dataset_discovery.py) (22 offline tests passing).
- Executed live official metadata-only discovery (57.16 MB metadata cached in `datasets/raw_metadata/`, zero image binaries downloaded):
  - Inspected: `GBIF`, `PlantNet_300K_v2`, `Caltech_Camera_Traps`, `iNaturalist_2021`.
  - Partial: `CUB_200_2011`, `IP102`, `PlantVillage`, `FishNet`.
- Generated [species_catalog.csv](../datasets/metadata/species_catalog.csv) (11,382 rows), [dataset_discovery_report.json](../datasets/reports/dataset_discovery_report.json), and [dataset_discovery_report.md](dataset_discovery_report.md).

### Deferred (Awaiting User Approval)
- Actual selective image downloads (Phase 3).
- Audited taxonomy mapping for `CUB_200_2011`, `IP102`, `Caltech_Camera_Traps`, and `PlantVillage`.
- Model training and evaluation.

## Phase 3 – Step 1: Biodiversity Image Acquisition Preview (2026-12-19)

### Completed
- Implemented [acquisition_preview.py](../src/dataset/acquisition_preview.py) and offline tests [test_acquisition_preview.py](../tests/test_acquisition_preview.py).
- Enforced approved licence policy strictly: `CC0`, `CC-BY`, `CC-BY-SA` only (caught and excluded 282 individual media records with disallowed per-image licences even within GBIF API-filtered responses).
- Fixed GBIF API query parameter compatibility (`CC_BY_SA_4_0` returns HTTP 400 on GBIF Search API; kept client-side support for `CC-BY-SA`).
- Successfully discovered aquatic species (*Oreochromis niloticus*, *Ocypode ceratophthalmus*, *Etroplus suratensis*) alongside birds, insects, mammals, reptiles, amphibians, and plants (22 species total).
- Flagged 2,047 cross-source duplicate observations (GBIF syndicating iNaturalist) and 18 duplicate URLs.
- Ran HTTP `HEAD` accessibility checks on 258 unique candidate URLs (253 accessible, 5 broken GBIF URLs; plus 26 museum-specimen records missing URLs flagged as `non_image`). Zero image binaries downloaded.
- Generated [phase3_candidate_images.csv](../datasets/metadata/phase3_candidate_images.csv), [phase3_acquisition_preview.json](../datasets/reports/phase3_acquisition_preview.json), and [phase3_acquisition_preview.md](../datasets/reports/phase3_acquisition_preview.md).

### Review Corrections Applied (2026-12-20)
- Excluded all GBIF `PRESERVED_SPECIMEN` records (88 total) from primary selection and archived them to [phase3_excluded_specimens.csv](../datasets/metadata/phase3_excluded_specimens.csv).
- Recovered attribution for 242 of 243 approved unique GBIF records lacking media-level attribution from `recordedBy`, `institutionCode`, and `datasetName` (ignoring generic placeholders like `"admin"`). Excluded 1 *Panthera pardus* record missing required attribution; kept `CC0` exempt from required attribution.
- Reconciled the 3-record arithmetic discrepancy: 3 of the 18 exact duplicate URLs were `disallowed` (`15 approved + 3 disallowed = 18`); `7,949 - 2,047 - 15 = 5,887` approved unique candidates.
- Resolved all 3,537 selected iNaturalist URLs from `square` (75×75) to `large` (1024px), preserving `original_observation_url`, `author`, `original_photo_url`, licence, and attribution.
- Verified 126/126 sampled `large` iNaturalist URLs accessible via HTTP `HEAD` (avg **429.7 KB**) and 131 GBIF URLs (avg **1,522.4 KB**), giving a corrected storage estimate of **2,571.12 MB (~2.51 GB)** for **4,268** selected images.

## Phase 3 – Step 2: Actual Biodiversity Image Acquisition (2026-12-20)

### Completed
- Implemented [phase3_downloader.py](../src/dataset/phase3_downloader.py) and offline tests [test_phase3_downloader.py](../tests/test_phase3_downloader.py) (`33 passed, 1 deselected`).
- Downloaded and immediately validated **4,215 / 4,268 (98.76%)** approved images across all 22 species (`2,351.92 MB` / `2.297 GB` actual disk usage; zero orphaned `.part` files).
- Independent audit verified 1:1 match between disk files (`4,215`), [phase3_download_manifest.csv](../datasets/metadata/phase3_download_manifest.csv) (`4,215 valid`), and [image_records.csv](../datasets/metadata/image_records.csv) (`4,215`), with **0** disallowed licences, **0** `PRESERVED_SPECIMEN`, **0** missing required attributions, and **0** `square` thumbnails.
- Logged **34** failed downloads (28 transient `ReadTimeout` — mostly *Varanus bengalensis* — 2 `ConnectionError`, 3 HTTP `404`, 1 non-image Content-Type) and **10** invalid-format images to [phase3_failed_downloads.csv](../datasets/reports/phase3_failed_downloads.csv).
- Skipped **9** exact SHA-256 duplicates and flagged **10** perceptual near-duplicates (dHash ≤ 4, preserved non-destructively on disk).
- Generated [phase3_download_report.json](../datasets/reports/phase3_download_report.json) and [phase3_download_report.md](../datasets/reports/phase3_download_report.md).

### Deferred (Awaiting Explicit Approval)
- Optional targeted retry for the ~30 transient `ReadTimeout`/`ConnectionError` failures (especially *Varanus bengalensis*).
- Phase 4 preprocessing, grouped train/validation/test splitting, and model training.

### Targeted Transient Retry (2026-12-20)
- Added `TRANSIENT_ERROR_TYPES = frozenset({"ReadTimeout", "ConnectionError"})` and strict `retry_error_types` filtering to [phase3_downloader.py](../src/dataset/phase3_downloader.py), plus unit test `test_targeted_retry_only_retries_transient_errors` (`34 passed, 1 deselected`).
- Retried **exactly 30** transient failures (28 *Varanus bengalensis*, 2 *Calotes calotes*; `iNaturalist_API`: 24, `GBIF`: 6) with `max_workers=2`, `read_timeout=45s`, `per_host_delay_seconds=0.25`.
- **Recovered 30 / 30 valid unique images** (`0` still failing, `0` duplicate/invalid on retry). All 14 permanent failures (3× HTTP `404`, 1× `non_image_content_type`, 10× `validation_invalid_format`) and 9 exact duplicates were strictly NOT retried.
- Final verified dataset: **4,245 / 4,268 (99.46%)** unique valid images (`4,245` unique SHA-256 hashes), **`2,372.31 MB` (`2.317 GB`)** actual disk usage, exact 1:1 match across disk, [phase3_download_manifest.csv](../datasets/metadata/phase3_download_manifest.csv), and [image_records.csv](../datasets/metadata/image_records.csv).

## Phase 3 – Audio and Text Data Acquisition (2026-12-20)

### Completed
- Implemented [audio_acquisition.py](../src/dataset/audio_acquisition.py), [text_acquisition.py](../src/dataset/text_acquisition.py), and offline unit tests [test_audio_text_acquisition.py](../tests/test_audio_text_acquisition.py) (`38 passed, 1 deselected`).
- **Audio:** Inspected 133 candidates; downloaded & verified **36** legally usable recordings (`WAV`: 14, `M4A`: 12, `MP3`: 9, `AAC`: 1; `CC-BY`: 28, `CC0`: 6, `CC-BY-SA`: 2; **35.79 MB**) under `datasets/audio/<category>/<species_id>/` (exact 1:1 disk/manifest match, 36 unique SHA-256 hashes, 0 disallowed licences). Logged 41 duplicates, 38 exclusions, 17 stdlib-unsupported WAV headers, and 1 failed download.
- **Text:** Acquired **89** valid source-attributed records (**25** `species_profiles.jsonl` descriptions, **64** `taxonomy.csv` rows, **449** `habitats_and_distribution.csv` rows, **524** `vernacular_and_synonyms.csv` rows, **22** `conservation_status.csv` pointers) and excluded 281 unlicensed/disallowed GBIF checklist descriptions. Flagged 2 real `order` taxonomy conflicts between Catalogue of Life (`Cichliformes`) and GBIF Backbone (`Perciformes`).
- Documented access/licensing blocks without bypassing: Xeno-canto v2 (`HTTP 404`; v3 requires `XC_API_KEY`), Macaulay Library (copyrighted), IUCN Red List API (token + non-commercial terms), and POWO.
- Confirmed existing image dataset (`4,245` files) and image manifests remained completely untouched.
- Generated [phase3_multimodal_acquisition_summary.md](../datasets/reports/phase3_multimodal_acquisition_summary.md) and all required audio/text manifests and reports.

## Phase 3B – Expand & Diversify Biodiversity Audio Dataset (2026-12-20)

### Completed
- Upgraded [audio_acquisition.py](../src/dataset/audio_acquisition.py) with pure-stdlib parsers for IEEE-float WAV (`format 3`), `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`), FLAC `STREAMINFO`, and M4A/MP4 `mvhd` duration extraction (recovered all valid float WAV recordings with zero extra dependencies).
- Implemented [phase3b_audio_expansion.py](../src/dataset/phase3b_audio_expansion.py) and offline tests [test_phase3b_audio_expansion.py](../tests/test_phase3b_audio_expansion.py) (`41 passed, 1 deselected`).
- Preserved all **36** existing Phase 3 validated audio files and all **4,245** image files untouched.
- Expanded valid distinct animal recordings from **36 → 90 (+54 new)** across **8 / 18** animal species, plus **3** separate environmental background recordings under `datasets/audio/environmental_background/` (`93` total files, **`123.16 MB`**, `93` unique SHA-256 hashes, `0` disallowed licences, `0` missing required attributions).
- Measured exact durations on **76 / 93** recordings (`min=1.52s`, `max=228.91s`, `avg=24.81s`, **`31.43` total minutes**).
- Documented real source gaps without bypassing access controls: Xeno-canto v2 (`HTTP 404`; v3 requires `XC_API_KEY`), InsectSet459 (Orthoptera/Cicadidae only — excludes our 3 Lepidoptera butterflies), Macaulay Library (copyrighted).
- Generated [phase3b_audio_candidates.csv](../datasets/metadata/phase3b_audio_candidates.csv), [phase3b_audio_manifest.csv](../datasets/metadata/phase3b_audio_manifest.csv), [phase3b_audio_exclusions.csv](../datasets/reports/phase3b_audio_exclusions.csv), [phase3b_species_audio_coverage.csv](../datasets/metadata/phase3b_species_audio_coverage.csv), [phase3b_audio_expansion_report.json](../datasets/reports/phase3b_audio_expansion_report.json), and [phase3b_audio_expansion_report.md](../datasets/reports/phase3b_audio_expansion_report.md).

## Phase 3C – Alternative Open Audio Discovery & Acquisition (2026-12-20)

### Completed
- Implemented [phase3c_audio_discovery.py](../src/dataset/phase3c_audio_discovery.py) and offline tests [test_phase3c_audio_discovery.py](../tests/test_phase3c_audio_discovery.py) (zero Xeno-canto API calls).
- Audited leads & repositories rigorously:
  - **PeaDetect (`10.1016/j.dib.2026.113038` / Zenodo `18948717`):** **EXCLUDED** — Zenodo metadata lists `cc-by-4.0`, but `Documentation/README.txt` Section 5.1 explicitly declares `CC BY-NC 4.0` and 87% Xeno-Canto `CC-BY-NC` clips (`2,567 / 2,950`). 1.76 GB zip not downloaded.
  - **Dryad `10.5061/dryad.866t1g1rh`:** **EXCLUDED** — `CC0 1.0`, 176 GB Southeast Cameroon rainforest; species CSV returned `HTTP 401` without auth.
  - **Freesound API v2:** **EXCLUDED** — `HTTP 401` (auth required).
  - **Zenodo species audio search:** 0 records attaching audio files in top hits across 9 target species.
  - **Tierstimmenarchiv (TSA) via BioAcoustica / audioBlast:** Exact scientific-name matching + **per-recording detail-page licence verification** (106 pages verified `CC BY-SA 3.0 DE`). Fixed URL deduplication key bug to preserve `?unique_identifier=`.
- Preserved all **93** existing validated audio files (`90` animal + `3` env) and all **4,245** image files untouched.
- Acquired **+16** new verified `CC BY-SA 3.0 DE` *Panthera pardus* museum WAVs (**`197.25 MB`**), taking *Panthera pardus* from `0 → 16`, total animal audio from **`90 → 106`** (all **9** birds/mammals/amphibians now have audio!), and total disk audio to **`109` files (`320.41 MB`, `41.95 min` measured across 92/109 files)**.
- Exact 1:1 disk/manifest audit passed (`109 == 109`, `diff=0/0`, `109` unique SHA-256 hashes, `0` disallowed licences, `0` Xeno-canto API calls, `0` missing required attributions).
- Generated [phase3c_audio_candidates.csv](../datasets/metadata/phase3c_audio_candidates.csv), [phase3c_audio_manifest.csv](../datasets/metadata/phase3c_audio_manifest.csv), [phase3c_audio_exclusions.csv](../datasets/reports/phase3c_audio_exclusions.csv), [phase3c_species_audio_coverage.csv](../datasets/metadata/phase3c_species_audio_coverage.csv), [phase3c_audio_expansion_report.json](../datasets/reports/phase3c_audio_expansion_report.json), and [phase3c_audio_expansion_report.md](../datasets/reports/phase3c_audio_expansion_report.md).

## Phase 3D-1 – Existing Animal Audio to MP3 Conversion (2026-12-20)

### Completed
- Detected already-installed headless VLC encoder (`C:\Program Files\VideoLAN\VLC\vlc.exe`); zero software downloaded or installed.
- Implemented [phase3d_mp3_conversion.py](../src/dataset/phase3d_mp3_conversion.py) (with pure-stdlib MPEG-1/2/2.5 Layer III frame parser and decode-back verification) and offline tests [test_phase3d_mp3_conversion.py](../tests/test_phase3d_mp3_conversion.py) (`47 passed, 1 deselected`).
- Processed all **106** unique existing animal recordings from Phases 3, 3B, and 3C:
  - **16** already-valid MP3s copied verbatim (`direct_copy_no_reencode`)
  - **90** converted (`66` WAV, `23` M4A, `1` AAC) to `128 kbps`, `44.1 kHz` CBR MP3
  - **0** failures, **0** duration mismatches (`>1s` and `>5%`), **106 / 106** decode-verified back to PCM WAV
- Stored under `datasets/audio/mp3/<category>/<Genus_species>/` (`36.10 MB`, `38.27 min`, `106` unique SHA-256 hashes, `0` environmental recordings included).
- Independent SHA-256 audit confirmed **106 / 106** original animal audio files unchanged, **3 / 3** environmental recordings untouched, and **4,245 / 4,245** images untouched.
- Generated [phase3d_mp3_conversion_manifest.csv](../datasets/metadata/phase3d_mp3_conversion_manifest.csv), [phase3d_mp3_conversion_failures.csv](../datasets/reports/phase3d_mp3_conversion_failures.csv), [phase3d_mp3_species_coverage.csv](../datasets/metadata/phase3d_mp3_species_coverage.csv), [phase3d_mp3_conversion_report.json](../datasets/reports/phase3d_mp3_conversion_report.json), and [phase3d_mp3_conversion_report.md](../datasets/reports/phase3d_mp3_conversion_report.md).

## Phase 3D-2 – Complete MP3 Coverage Investigation & Cautious TSA Retry (2026-12-20)

### Completed
- Implemented [phase3d2_complete_audio.py](../src/dataset/phase3d2_complete_audio.py) and offline test [test_phase3d2_complete_audio.py](../tests/test_phase3d2_complete_audio.py) (`48 passed, 1 deselected`).
- Exhaustively searched **7 repositories** (iNaturalist Sounds, GBIF Sound, BioAcoustica/audioBlast non-XC, Wikimedia Commons, Zenodo, Dryad, FishSounds) for all **9 uncovered species** using exact scientific names and verified binomial synonyms from [vernacular_and_synonyms.csv](../datasets/text/vernacular_and_synonyms.csv):
  - **0** genuine, legally reusable biological recordings exist for the 9 species.
  - Caught & excluded: *Oreochromis niloticus* iNat/GBIF obs `229667253` (`CC-BY-NC 4.0`); Wikimedia `File:Fr-Calotes versicolor.ogg` (French spoken pronunciation, non-biological); Zenodo `8157427` (unrelated species — great tit, zitting cisticola, king rat snake).
- Executed cautious single-worker retry (`delay=2.0s`, zero Xeno-canto API) of **only the 40 approved `audioBlast:TSA` `ConnectionError` records** (7 records `>40 MB` strictly not retried): **0 / 40 recovered** (`suche.tierstimmenarchiv.de` returned `ConnectionError` on all 40; 39 before HTTP response, 1 mid-stream after HTTP 200).
- Confirmed complete dataset integrity unchanged: **`4,245`** images, **`106`** original animal audio files, **`3`** environmental background files, **`106`** validated MP3 files (`36.10 MB`, `38.27 min`, `9/18` species covered).
- Generated all 7 required Phase 3D-2 outputs (`phase3d2_audio_candidates.csv`, `phase3d2_audio_manifest.csv`, `phase3d2_audio_exclusions.csv`, `phase3d2_audio_failures.csv`, `phase3d2_species_mp3_coverage.csv`, `phase3d2_audio_expansion_report.json`, `phase3d2_audio_expansion_report.md`).

## Phase 3E – Field Recording Preparation & Feasibility Assessment (2026-12-21)

### Completed
- Assessed peer-reviewed acoustic feasibility for all **9 uncovered animal species** without fabricating data, creating synthetic audio, or downloading new recordings:
  - **Tier 1 (feasible direct observation):** *Ocypode ceratophthalmus* (rapping & stridulation), *Oreochromis niloticus* (daytime territorial swimbladder sounds; hydrophone required).
  - **Tier 2 (rare opportunistic only — never provoke):** *Varanus bengalensis* (unprovoked defensive hiss).
  - **Tier 3 (uncertain / expert advice required):** *Etroplus suratensis*, *Neptis hylas*, *Jamides celeno*.
  - **Tier 4 (impractical / non-vocal):** *Calotes versicolor*, *Calotes calotes*, *Leptosia nina*.
- Created `datasets/audio/field_recordings/` drop-in folder (README only; 0 audio files created).
- Created all 6 required outputs: [phase3e_species_acoustic_feasibility.csv](../datasets/metadata/phase3e_species_acoustic_feasibility.csv), [phase3e_recording_metadata_template.csv](../datasets/metadata/phase3e_recording_metadata_template.csv), [phase3e_field_recording_protocol.md](../datasets/reports/phase3e_field_recording_protocol.md), [phase3e_field_collection_checklist.md](../datasets/reports/phase3e_field_collection_checklist.md), [phase3e_species_recording_plan.md](../datasets/reports/phase3e_species_recording_plan.md), and [phase3e_report.json](../datasets/reports/phase3e_report.json).
- Added ready-to-use ingest helper [phase3e_field_recording_ingest.py](../src/dataset/phase3e_field_recording_ingest.py) and offline tests [test_phase3e_field_recording.py](../tests/test_phase3e_field_recording.py) (`50 passed, 1 deselected`).
- Confirmed all existing datasets unchanged: `4,245` images, `106` original animal audio files, `3` environmental recordings, `106` validated MP3s.

## Phase 4 – Comprehensive Biodiversity Dataset Discovery & Inventory (2026-12-21)

### Completed
- Discovery & inventory ONLY: **`0`** new image/audio/video files downloaded; **`0`** existing Phase 1–3E assets, manifests, or reports modified.
- Ran lightweight live metadata-only API probes (`GBIF`, `Zenodo`, `Dryad`, `OBIS`, `GloBI`) cached at [phase4_metadata_probe.json](../datasets/raw_metadata/phase4_metadata_probe.json) (`33,409` bytes). Verified live totals:
  - GBIF South Asia (`IN/LK/NP/BT/BD/PK`): `65,513,150`; India (`IN`): `57,485,733`; Western Ghats bbox (`8°–21.5°N, 72.5°–77.5°E` in `IN`): `21,518,322`.
  - OBIS Global: `247,069,394`; India EEZ approx bbox: `527,177`.
  - GloBI live biotic-interaction probe: **`22/22`** target species returned interaction hits.
- Implemented [phase4_inventory.py](../src/dataset/phase4_inventory.py) and offline tests [test_phase4_inventory.py](../tests/test_phase4_inventory.py) (**`58 passed, 1 deselected`**).
- Catalogued **`78` distinct biodiversity datasets** across **all 11 categories (A–K)** and all required repositories:
  - `Verified and suitable`: **41**
  - `Potentially suitable; further verification required`: **16**
  - `Relevant but licence restricted`: **13**
  - `Relevant but access restricted`: **3**
  - `Duplicate or substantially overlapping`: **3**
  - `Not relevant to the project`: **2**
- Generated all 11 required deliverables (`phase4_dataset_discovery_master.csv`, `phase4_dataset_category_summary.csv`, `phase4_species_dataset_coverage.csv`, `phase4_geographical_coverage.csv`, `phase4_licence_audit.csv`, `phase4_dataset_overlap_report.csv`, `phase4_organiser_data_intake_template.csv`, `phase4_missing_data_requirements.md`, `phase4_priority_acquisition_plan.md`, `phase4_discovery_report.json`, `phase4_discovery_report.md`).
- Audited dataset-level vs record-level licences (`DS_PEADETECT_EXCLUDED`, `DS_PLANTNET_300K_V2`, `DS_OBIS_INDOBIS`, `DS_FSD50K`), commercial restrictions (`WorldClim`, `WDPA`, `IUCN`, raw `eBird EBD`, `Macaulay`, `IFoundButterflies`, `CUB-200-2011`, `Animal Kingdom CVPR 2022`), and disk constraints (`44.81 GB` free vs `InsectSet459` `77.92 GB`, `Dryad Cameroon` `176 GB`).
- Verified protected assets unchanged on disk: `images=4245`, `orig_animal_audio=106`, `env_audio=3`, `mp3=106`, `field_audio=0`.

## Phase 5A – Priority Biodiversity Dataset Acquisition (2026-12-21)

### Completed
- Implemented [phase5a_acquisition.py](../src/dataset/phase5a_acquisition.py) and offline tests [test_phase5a_acquisition.py](../tests/test_phase5a_acquisition.py) enforcing a **50 MB hard batch cap**, strict **`CC0` / `CC-BY` / `CC-BY-SA`** licence checks, zero video downloads, separate storage under `datasets/phase5a/`, checksum verification, and SHA-256 duplicate auditing.
- Acquired **`10 / 15` datasets (`14` valid unique files, `11.664 MB` total — `23.3%` of the 50 MB budget)** with **`0`** duplicates against existing Phase 1–3E assets:
  - `DS_GLOBI_INTERACTIONS` (`CC-BY 4.0`, **`3,872` interaction rows** across **`22/22`** target species, `7.3668 MB`)
  - `DS_ZENODO_TREEGHATSDATA` (`CC-BY 4.0`, `2,580` rows, `0.7945 MB`, MD5 verified)
  - `DS_ZENODO_WG_FLORA` (`CC-BY 4.0`, `ChecklistOfWGFlora.xlsx`, `0.9221 MB`, MD5 verified)
  - `DS_ZENODO_WG_BUTTERFLIES` (`CC-BY 4.0`, `CheckList_article_18552.pdf`, `1.2119 MB`)
  - `DS_GBIF_BISLE_FROG` (`CC-BY 4.0`, `254` DwCA rows, `0.0091 MB`)
  - `DS_GBIF_MANAR_NILGIRIS` (`CC-BY 4.0`, `1,111` DwCA rows, `0.0475 MB`)
  - `DS_GRIIS_INDIA` (`CC-BY 4.0`, `2,176` DwCA rows, `0.0683 MB`)
  - `DS_GBIF_VALPARAI_SEED_PRED` (`CC-BY 4.0`, `779` DwCA rows, `0.0312 MB`)
  - `DS_CAMTRAPASIA_TABULAR` (`CC-BY 4.0`, `3` CSVs / `5,167` rows, `1.2107 MB`)
  - `DS_WIKIPEDIA_EN_TEXT` (`CC-BY-SA 4.0`, both missing plant summaries recovered — *Calotropis gigantea* & *Asystasia gangetica* → **`22/22`** species now have descriptions!)
- Logged **`5` Dryad datasets (`17` files)** failing with `HTTP 401 Unauthorized` on Dryad API v2 `/files/<id>/download` without bypassing auth (`DS_DRYAD_WG_REPTILES`, `DS_DRYAD_WG_FROGS`, `DS_DRYAD_WG_HORNBILLS`, `DS_DRYAD_WG_FLOWERING`, `DS_DRYAD_TIGERS_INDIA_CT`).
- **Camera-trap image audit:** `0` raw camera-trap images downloaded — `LILA` sets use `CDLA-Permissive-1.0` (held for explicit sign-off); WII Rajaji Tiger dataset is `CC-BY-NC 4.0` (excluded); all `22` CC-BY-SA/CC0 hits in GBIF WG `MACHINE_OBSERVATION` `StillImage` (`168` total) were **Xeno-canto audio spectrogram PNGs** with `CC-BY-NC 4.0` parent occurrences (rejected).
- Generated all 9 required Phase 5A deliverables (`phase5a_acquisition_manifest.csv`, `phase5a_dataset_download_report.csv`, `phase5a_licence_verification.csv`, `phase5a_duplicate_audit.csv`, `phase5a_camera_trap_coverage.csv`, `phase5a_species_coverage_update.csv`, `phase5a_acquisition_failures.csv`, `phase5a_acquisition_report.json`, `phase5a_acquisition_report.md`).

## Phase 5B – Western Ghats Geospatial & Environmental Acquisition (2026-12-21)

### Completed
- Implemented [phase5b_acquisition.py](../src/dataset/phase5b_acquisition.py) (with pure-stdlib TIFF/GeoTIFF header validation) and offline tests [test_phase5b_acquisition.py](../tests/test_phase5b_acquisition.py).
- Acquired **`10 / 10` valid unique files (`41.813 MB` — within `50.00 MB` budget, `0` failures, `0` duplicates)** under separate `datasets/phase5b/` subdirectories (`terrain/`, `forest_habitat/`, `environmental/`, `aquatic/`, `metadata/`):
  - **Terrain (`2` GeoTIFFs):** `Copernicus DEM GLO-90` `N11E076` (Ooty/Nilgiris/Mudumalai/Wayanad, `5.11 MB`) & `N10E076` (Anamalai/Valparai/Silent Valley), `EPSG:4326` / `EGM2008`, `~90 m`, Copernicus Open Access (`CC-BY 4.0` equiv.).
  - **Forest & Habitat (`2` GeoTIFFs):** `Hansen GFC 2023 v1.11` `lossyear` (`17.86 MB`) & `gain` (`13.03 MB`) tile `20N_070E` (`10°–20°N, 70°–80°E` — entire WG), `~30 m`, `EPSG:4326`, `CC-BY 4.0`.
  - **Environmental (`4` GeoTIFFs + `2` tabular/JSON):** `ISRIC SoilGrids v2.0` WCS Nilgiris AOI crops (`76.2°–77.0°E, 11.0°–11.6°N`, `~250 m`, `phh2o`, `soc`, `clay`, `sand`, `CC-BY 4.0`) + `NASA POWER` 16-station WG/Nilgiris monthly climate & soil wetness (`2020-01`–`2024-12`, `1,040` rows, U.S. Gov Public Domain).
- **Held / excluded transparently (0 downloaded):** `ESA WorldCover 10m` `N09E075` (`72.09 MB`), `Hansen treecover2000` (`139.92 MB`), `Copernicus DEM GLO-30` (`42.13` / `43.80 MB`), `JRC Global Surface Water` (`46.87 MB`), `CHIRPS v3.0` (`22.25 MB`), `HydroSHEDS` (`HydroBASINS` `12.28 MB` / `HydroRIVERS` `86.32 MB` custom licence), `OpenTopography SRTM` (`HTTP 401`), `ERA5 CDS` (account required), `WorldClim v2.1` & `WDPA` (non-commercial), `CDLA-Permissive-1.0` (on hold).
- Generated all 9 required Phase 5B deliverables (`phase5b_dataset_manifest.csv`, `phase5b_geospatial_coverage.csv`, `phase5b_environmental_coverage.csv`, `phase5b_licence_audit.csv`, `phase5b_download_report.csv`, `phase5b_duplicate_audit.csv`, `phase5b_acquisition_failures.csv`, `phase5b_acquisition_report.json`, `phase5b_acquisition_report.md`).

## Phase 5C – Camera-Trap Discovery & Habitat Data Pre-Flight (2026-12-21)

### Completed
- Metadata-only pre-flight: **`0`** camera-trap archives or habitat rasters downloaded; all Phase 1–5B assets untouched.
- Cached live metadata/HEAD probe at [phase5c_metadata_probe.json](../datasets/raw_metadata/phase5c_metadata_probe.json) (`23,948` bytes).
- Implemented [phase5c_preflight.py](../src/dataset/phase5c_preflight.py) and offline tests [test_phase5c_preflight.py](../tests/test_phase5c_preflight.py).
- Catalogued **`39` entries** (`16` camera-trap entries + `23` habitat/surface-water layers):
  - **Camera-trap reality check:** Zero public, unauthenticated, Western Ghats raw camera-trap *image* sets under literal `CC0`/`CC-BY`/`CC-BY-SA`. `CT_GBIF_SNAPSHOT_JAPAN_2023` (`CC-BY 4.0`) approved for media check; `CT_WILDLIFE_INSIGHTS_PUBLIC` (per-project `CC0`/`CC-BY` incl. India lead) requires account; `CT_ZENODO_SINHARAJA_SL` (`CC-BY 4.0`, Sri Lanka) is `restricted` (`0` public files); **all 7 `LILA` image sets** use `CDLA-Permissive-1.0` (held pending explicit sign-off); WII Rajaji & WCS Cambodia are `CC-BY-NC 4.0` (unsuitable).
  - **Exact live habitat/water tile sizes verified:** `ESA WorldCover 10m` (7 WG tiles, `CC-BY 4.0`, COG range-request capable) = **`540.41 MB`** (`N09E075` Nilgiris = `72.09 MB`); `JRC Global Surface Water v1.4` (4 layers × 2 tiles, EU Open Data) = **`201.61 MB`** (`occurrence_70E_20N` = `46.87 MB`); `Hansen` remaining (4 layers, `CC-BY 4.0`) = **`222.79 MB`** (`treecover2000_20N_070E` = `139.92 MB`); `RESOLVE Ecoregions 2017` (`CC-BY 4.0`) = **`142.33 MB`**; `CGLS LC100` (`CC-BY 4.0`) = **`1,633.97 MB`** (skip).
- Generated all 10 required Phase 5C deliverables.

## Phase 5D – Controlled Camera-Trap & Habitat Acquisition (2026-12-21)

### Completed
- Implemented [phase5d_acquisition.py](../src/dataset/phase5d_acquisition.py) and offline tests [test_phase5d_acquisition.py](../tests/test_phase5d_acquisition.py) enforcing `<= 50.00 MB`, strict `CC0`/`CC-BY`/`CC-BY-SA` (+ EC JRC EU Open Data), zero `CDLA`, and zero video downloads.
- Acquired **`1` valid file (`46.8666 MB`, `0` duplicates against Phase 1–5C)**:
  - **`HAB_JRC_GSW_OCCURRENCE_70E_20N`** (`datasets/phase5d/water/occurrence_70E_20Nv1_4_2021.tif`, `49,143,172` bytes, `EU Open Data / CC-BY 4.0 equiv.`, `10°–20°N, 70°–80°E`, `1984–2021`).
- Logged **`2` access/size blockers** transparently in [phase5d_access_failures.csv](../datasets/reports/phase5d_access_failures.csv):
  - `CT_WILDLIFE_INSIGHTS_PUBLIC`: `HTTP 401 Unauthorized` on public API (user login required via `https://app.wildlifeinsights.org/`).
  - `CT_GBIF_SNAPSHOT_JAPAN_2023`: Camtrap DP archive check blocked/failed (see `phase5d_access_failures.csv`; GBIF Occurrence API reported `7,620` occurrences with **`0`** `StillImage` media records).
- Kept all `7` `LILA` datasets on hold (`CDLA-Permissive-1.0` not approved) and held `ESA WorldCover 10m` `N09E075` (`72.09 MB`) & `Hansen treecover2000` `20N_070E` (`139.92 MB`) because full tiles exceed `50 MB` and no native COG clipper (`rasterio`/`GDAL`) is installed.
- Generated all 9 required Phase 5D deliverables.

## Phase 5E – AOI-Clipped Habitat Acquisition & Camera-Trap Intake Prep (2026-12-21)

### Completed
- Created project-local `.venv` (`--system-site-packages`, leaving system Python untouched) and installed **`rasterio 1.5.2`** (`GDAL 3.12.2`, `affine 3.0.1`) strictly inside `.venv`. Updated [requirements.txt](../requirements.txt). Verified local GeoTIFF read/write roundtrip (`True`).
- Defined two explicitly documented analytical study polygons in [phase5e_wg_nilgiris_aoi.geojson](../datasets/phase5e/metadata/phase5e_wg_nilgiris_aoi.geojson) (`EPSG:4326`, NOT legal WDPA boundaries): **`AOI_NILGIRIS_CORE`** (`76.25, 11.10, 76.95, 11.75` — Ooty/Nilgiris/Mudumalai/Wayanad/Manar/Silent Valley) and **`AOI_ANAMALAI_VALPARAI_CORE`** (`76.70, 10.20, 77.15, 10.55` — Valparai/Anamalai).
- Implemented [phase5e_cog_clipping.py](../src/dataset/phase5e_cog_clipping.py) and offline test [test_phase5e_cog_clipping.py](../tests/test_phase5e_cog_clipping.py). Clipped remote COGs via HTTP range requests (`/vsicurl/`) with **zero resampling, zero reprojection, zero reclassification**:
  - **4 valid lossless `DEFLATE` GeoTIFFs (`7.6454 MB` combined — vs `212.01 MB` full tiles, `96.4%` savings!)** — `ESA WorldCover 10m` (`N09E075`, `CC-BY 4.0`) × 2 AOIs + `Hansen GFC 2023 treecover2000` (`20N_070E`, `CC-BY 4.0`) × 2 AOIs.
- Created Wildlife Insights intake directory `datasets/phase5e/camera_trap/incoming/` (`README.md` only; `0` packages received yet) and [phase5e_camera_trap_intake_readme.md](../datasets/reports/phase5e_camera_trap_intake_readme.md). Zero `CDLA`, zero video downloads.
- Generated all 7 required Phase 5E deliverables.

## Phase 5F – Camera-Trap Image Extraction & Acquisition Prep (2026-12-21)

### Completed
- Inspected `datasets/phase5e/camera_trap/incoming/`: **`README.md` (`500` bytes) only — `0` real dataset packages present**. Zero images fabricated, substituted, or downloaded; auth not bypassed.
- Implemented ready-to-run safe extractor & validator [phase5f_camera_trap_ingest.py](../src/dataset/phase5f_camera_trap_ingest.py) (path-traversal/symlink/executable/zip-bomb checks, strict `CC0`/`CC-BY`/`CC-BY-SA` licence gate rejecting NC/ND/`CDLA`, Pillow image validation, SHA-256 deduplication, dHash near-duplicate flagging, separate `accepted/`/`unlabelled/`/`excluded/`/`quarantine/` routing, coordinate masking flag, video skipping).
- Added thorough offline unit tests [test_phase5f_camera_trap_ingest.py](../tests/test_phase5f_camera_trap_ingest.py) covering archive safety, licence rejection, unlabelled preservation, corrupt quarantine, exact duplicates, and waiting-state honesty.
- Generated all 9 required Phase 5F deliverables reporting **`waiting_for_user_package`** with step-by-step Wildlife Insights export checklist.

### Poomale Project Package Extracted & Audited (2026-12-21)
- Inspected user-supplied `datasets/phase5e/camera_trap/incoming/poomale_export.zip` (`624,959` bytes): **`PASS`** safety check (`0` path traversal, `0` symlinks, `0` executables, `0` videos, `0` corrupt members).
- Confirmed **single project**: **`2006208` — `Poomale`** (`Kolipaka Wildlife Consulting`, `IND`, Kodagu/Coorg Western Ghats **`~12.2°N, 75.6°E`**, exact coordinates masked; `14/19` deployments & `1,460/1,650` rows `fuzzed=true`), **`embargo=0`**.
- Verified **100% `CC0`**: `metadata_license=CC0`, `image_license=CC0`, and all **`1,650 / 1,650`** individual rows in `images.csv` declare `license=CC0`.
- **Critical finding:** ZIP contained **metadata & docs ONLY (`4` CSVs + `3` PDFs = `1.2253 MB` uncompressed; `0` embedded JPEG/PNG image binaries)**. `1,642/1,650` rows link to Wildlife Insights Next.js HTML viewer pages (`HTTP 200 text/html`), NOT direct JPEG binaries; `8` `Human-Hunter` rows have empty `location`/`image_id` (excluded).
- Extracted safely via [phase5f_poomale_extract.py](../src/dataset/phase5f_poomale_extract.py) into `datasets/phase5f/camera_trap/metadata/poomale_2006208/`, updated all 9 Phase 5F deliverables, reconciled **`1,650` rows** (`1,615` wildlife/domestic metadata, `25` `Blank`, `2` `No CV Result` unlabelled, `8` `Human-Hunter` excluded), verified Phase 3 target overlap (*Panthera pardus*: `12`, *Macaca radiata*: `8`).

## Phase 5G – Alternative Camera-Trap Image Dataset Discovery (2026-12-21)

### Completed
- Discovery & pre-flight ONLY: **`0`** large archives downloaded; **`0`** existing Phase 1–5F assets modified; zero auth/TLS bypasses.
- Cached live metadata-only API probes at [phase5g_metadata_probe.json](../datasets/raw_metadata/phase5g_metadata_probe.json) and [phase5g_deep_probe.json](../datasets/raw_metadata/phase5g_deep_probe.json).
- Executed [phase5g_camera_trap_discovery.py](../src/dataset/phase5g_camera_trap_discovery.py) and offline test [test_phase5g_camera_trap_discovery.py](../tests/test_phase5g_camera_trap_discovery.py) (**`73 passed, 1 deselected`** in `1.98s`).
- Catalogued **`14` camera-trap sources** across Hugging Face, Zenodo, Figshare (Monash Bridges), GBIF/Agouti, and Mendeley Data:
  - **`5` verified `CC0` / `CC-BY 4.0` Hugging Face repos with direct `HTTP 200 image/jpeg` binaries** (`zero` auth, `readme_nc_conflict=false`), with **2 overlapping duplicate pairs** caught and flagged (`ictpr1d1` overlaps `wildintelcamtrapdp`; `dona_24` overlaps `iberiancamtraprevision0001`).
  - **`5` non-overlapping approved candidates:** `CT5G_HF_WILDINTEL_CAMTRAPDP` (`CC-BY 4.0`, `999` JPEGs, Camtrap DP), `CT5G_FIGSHARE_TRAIT_32737458` (`CC-BY 4.0`, `27.41 MB` insect trajectories), `CT5G_ZENODO_BORNEO_6627707` (`CC-BY 4.0`, Borneo rainforest, `68.86 MB` XLSX + `4,060.71 MB` downsized ZIP), `CT5G_HF_WILDINTEL_IBERIAN_REV0001` (`CC-BY 4.0`, `19,616` JPEGs), and `CT5G_HF_IMAGEOMICS_THEWILDS` (`CC0 1.0`, `15,081` JPGs; skip `4,932` videos; managed Ohio safari park).
  - **Blocked / rejected / held transparently:** `CT5G_GBIF_MICA_INBO` (dataset `CC0` vs media `CC-BY 4.0` conflict + `agouti.eu` TLS `SSL: CERTIFICATE_VERIFY_FAILED`), `CT5G_GBIF_PENEDA_GERES` (`agouti.eu` TLS failure — not bypassed), `3` `CC-BY-NC 4.0` repos rejected (`donadataset`/`donanetdataset`, `iberiancamtrapr1`, `PUUM-koa-restoration-camera-trap-dataset`), `CDLA-Permissive-1.0` HF mirrors held, and `CT5G_MENDELEY_KENYA_6MHRHN7RXC` (`HTTP 401`).
- Generated all 6 required Phase 5G deliverables (`phase5g_camera_trap_source_inventory.csv`, `phase5g_licence_verification.csv`, `phase5g_image_availability_report.csv`, `phase5g_species_geography_coverage.csv`, `phase5g_acquisition_recommendation.md`, `phase5g_report.json`).
- Confirmed all protected assets unchanged on disk: `4,245` images, `106` original animal audio files, `3` environmental recordings, `106` validated MP3s, `0` field audio files, `14` Phase 5A files, `10` Phase 5B files, `1` Phase 5D file, `4` Phase 5E GeoTIFFs (`43.85 GB` free disk).

### Deferred (Awaiting Explicit Approval)
- Selective acquisition starting with `CT5G_HF_WILDINTEL_CAMTRAPDP` (50–100 image sample + Camtrap DP metadata) and/or `CT5G_FIGSHARE_TRAIT_32737458` (`27.41 MB`), and budget decision for `CT5G_ZENODO_BORNEO_6627707` (`68.86 MB` XLSX / `4.06 GB` ZIP).

## Phase 5H – Controlled WildINTEL Camera-Trap Acquisition (2026-12-21)

### Completed
- Reinspecting `wildintelproject/wildintelcamtrapdp` pinned at commit **`00444b77babb17c6255e4d3d3fa3b8df08d5524a`**: verified **`CC-BY 4.0`** for **both** `data` and `media` scopes (`datapackage.json`, `LICENSE`, `CITATION.cff`, `metadata.json`, HF card). All `8/8` listed metadata files matched upstream `checksums-sha256.txt`.
- Confirmed `999` public JPEGs (`filePublic=true`, `fileMediatype=image/jpeg`, `0` videos) joined **1:1** across `media.csv`, `observations.csv`, and `deployments.csv` (single deployment `r0001-dona_0006`, project `DONA_24` / Trapper ID `34`, Doñana National Park, Spain).
- Implemented [phase5h_wildintel_acquisition.py](../src/dataset/phase5h_wildintel_acquisition.py) and offline tests [test_phase5h_wildintel_acquisition.py](../tests/test_phase5h_wildintel_acquisition.py) (**`77 passed, 1 deselected`** in `2.14s`).
- Acquired a reproducible, event-diverse, stratified sample (seed **`20261221`**) of **`100 / 100` valid `2400×1350` JPEGs** (`0` failures, `0` invalid, **`100 / 100` upstream SHA-256 verified**, `0` exact duplicates within batch, `0` cross-Phase 3 duplicates, `70` distinct camera-trap `eventID`s across `2020-10-24` to `2020-11-15`).
- Stored strictly isolated from India/Western Ghats and Poomale under `datasets/phase5h/camera_trap/wildintel_camtrapdp/` (`images/`, `metadata/`, `manifests/`, `reports/`): **`45.21 MB`** images + **`0.57 MB`** metadata = **`45.79 MB`** total.
- Captured real lighting/pixel diversity: **`28` RGB color** vs **`72` likely IR/monochrome** (`UTC` estimate: `20` daytime, `11` twilight, `69` night). Covered `6` species-level taxa (*Oryctolagus cuniculus* `15`, *Sus scrofa* `14`, *Cervus elaphus* `12`, *Lepus granatensis* `3`, *Dama dama* `2`, *Herpestes ichneumon* `1`), `2` family-level taxa (*Leporidae* `16`, *Cervidae* `12`), plus `5` unidentified `animal`, `10` `blank`, and `10` `unknown` frames.
- Flagged `1,638` coarse dHash (`≤ 6`) near-duplicate pairs across `87` images non-destructively (`0` deleted) — expected from stationary single-camera (`r0001-dona_0006`) background foliage across night IR frames.
- Generated all 7 required Phase 5H deliverables under `manifests/` and `reports/`.
- Verified protected Phase 1–5G assets unchanged (`4,245` images, `106` orig animal audio, `3` env audio, `106` MP3s, `0` field audio, `14` Phase 5A files, `10` Phase 5B files, `1` Phase 5D file, `4` Phase 5E GeoTIFFs, `7` Poomale metadata files; `43.81 GB` free disk).

### Deferred (Awaiting Explicit Approval)
- Next controlled camera-trap acquisition (`CT5G_FIGSHARE_TRAIT_32737458` `27.41 MB`, `CT5G_ZENODO_BORNEO_6627707` metadata XLSX `68.86 MB`, or additional WildINTEL batches).
- Preprocessing, dataset splitting, model training, or UI development.

## Phase 5J – Comprehensive Baseline Dataset Readiness Audit (2026-12-21)

### Completed
- Strictly **read-only** audit (`0` existing datasets modified, `0` downloads, `0` preprocessing/splitting/training, `0` AI model recommendations). **Phase 5I** checked and confirmed **NOT PRESENT / NOT EXECUTED** in workspace.
- Implemented [phase5j_readiness_audit.py](../src/dataset/phase5j_readiness_audit.py) and offline tests [test_phase5j_readiness_audit.py](../tests/test_phase5j_readiness_audit.py) (**`79 passed, 1 deselected`** in `5.09s`).
- Byte-level read-only inspection completed across: `4,245` Phase 3 images (exact reconciliation excluding `9` `skipped_duplicate` manifest rows), `100` WildINTEL Spain camera-trap JPEGs, `1,650` Poomale metadata rows (`0` binaries), `66/66` original WAVs (sample rate, channels, bit depth, clipping), `106` derived MP3s (verified NOT double-counted as independent), `3` environmental OGGs, `13/13` GeoTIFF rasters via `rasterio`, and `1,040` NASA POWER climate rows (`0` missing/sentinel cells).
- Generated all **11 required deliverables** under `datasets/phase5j/`: `phase5j_master_dataset_inventory.csv`, `phase5j_modality_coverage.csv`, `phase5j_species_coverage.csv`, `phase5j_geographic_coverage.csv`, `phase5j_licence_and_attribution_audit.csv`, `phase5j_duplicate_and_leakage_audit.csv`, `phase5j_data_quality_report.json`, `phase5j_readiness_matrix.csv`, `phase5j_critical_gaps.md`, `phase5j_recommendations.md`, `phase5j_final_report.md`.
- Key verdict: **`PARTIAL_READY_FOR_BASELINE_PREP_WITH_CRITICAL_CAMERA_TRAP_AND_AUDIO_GAPS`** — `READY WITH LIMITATIONS` for general 22-species images (watch *Etroplus suratensis* `112` imgs / `65.2%` top-5 authors, *Calotes calotes* `178` imgs, *Hibiscus rosa-sinensis* 100% GBIF, `9` same-species & `3` cross-species dHash ≤ 4 pairs, `6` images `<256 px`, `84` multi-image obs groups), text/taxonomy/GloBI, and geospatial context; `BLOCKED` for India/WG raw camera-trap images (`0` binaries); `GAP` for `9/18` audio species, environmental audio (`3` OGGs), and IUCN conservation status (`0/22` usable).
- Confirmed all protected assets untouched on disk (`4,245` images, `106` orig animal audio, `3` env audio, `106` MP3s, `0` field audio, `14` Phase 5A files, `10` Phase 5B files, `1` Phase 5D file, `4` Phase 5E GeoTIFFs, `7` Poomale metadata files, `100` WildINTEL JPEGs; `43.83 GB` free disk).

### Stopped After Audit
- Awaiting explicit user direction before any further acquisition or Stage 1 split/preparation work.

## Phase 6A – Accelerated Multi-Modality Dataset Acquisition (2026-12-21)

### Completed
- Created separate workspace `datasets/phase6_acquisition/` (`images/`, `camera_trap/`, `animal_audio/`, `environmental_audio/`, `videos/`, `text/`, `ecological/`, `geospatial/`, `metadata/`, `manifests/`, `reports/`, `teammate_packages/`).
- Implemented reusable utilities [phase6a_utils.py](../src/dataset/phase6a_utils.py) (strict token-based licence validator fixing all Phase 5J review edge cases, atomic resumable downloads with `Retry-After` and permanent-HTTP fail-fast, cross-phase SHA-256 baseline dedup index), acquisition engine [phase6a_acquisition.py](../src/dataset/phase6a_acquisition.py), and offline tests [test_phase6a_acquisition.py](../tests/test_phase6a_acquisition.py) (**`82 passed, 1 deselected`** in `2.79s`).
- Acquired and integrity-verified **`46` brand-new unique files (`200.70 MB`, `0` duplicates against Phase 1–5J hashes)**:
  - **Camera-trap (`7` files, `96.31 MB`):** `Figshare TRAIT 32737458` (`CC-BY 4.0`, all `5` files MD5-verified, insect/non-insect trajectories) + `Zenodo 6627707` Borneo tropical rainforest (`CC-BY 4.0`, `CT_image_data_info2.xlsx` `68.86 MB` + code ZIP MD5-verified; `4.06 GB` image ZIP deferred to Member 1).
  - **Environmental audio (`11` files):** Western Ghats & India soundscapes (`Valparai / Selaliparai` dawn chorus, *Malabar Whistling-thrush*, *Indian Scimitar-Babbler*, *Forest Wagtail*, stream ambience, India soundscape — `CC0`/`CC-BY`/`CC-BY-SA`, separated from species-labelled animal vocalisations).
  - **Text (`22` files):** Full Wikipedia plaintext ecology/habitat/diet/behaviour/threats extracts (`CC-BY-SA 4.0`) for **all `22/22` target species**.
  - **Ecological (`1` file):** Authoritative **Catalogue of Life (`3LR`) vs GBIF Backbone** reconciliation JSON for the 2 `order` conflicts (*Oreochromis niloticus*, *Etroplus suratensis*: `Cichliformes` vs `Perciformes`).
  - **Geospatial (`5` GeoTIFFs, zero overlap with 5B/5D/5E):** `JRC Global Surface Water v1.4` (`70E_20N`: `seasonality`, `recurrence`, `transitions`), `Copernicus DEM GLO-90 N12E075` (Kodagu/Coorg/Poomale), and lossless remote COG-clipped **`ESA WorldCover 10m 2021` Kodagu/Coorg** (`7800×6600`, `DEFLATE`, `CC-BY 4.0`).
- Recorded **`12` Wikimedia `HTTP 429` rate-limited failures** (`4` env audio + `8` target-species WebM videos) honestly in `phase6a_download_failures.csv` without bypassing rate limits, plus **`8` pending manual/restricted items** in `phase6a_pending_and_restricted.csv`.
- Produced all central/per-modality manifests, licence register, SHA-256 ledger, species/geographic coverage updates, and **4 standardized teammate task packages** (`member1`–`member4`).
- Verified all Phase 1–5J protected assets untouched (`4,245` images, `106` orig + `106` derived MP3 audio, `3` baseline env OGGs, `14` Phase 5A files, `10` Phase 5B files, `1` Phase 5D file, `4` Phase 5E GeoTIFFs, `7` Poomale metadata files, `100` WildINTEL JPEGs; **`39.35 GB` free disk**).

## Sprint End-to-End Training, Evaluation & Demo (2026-12-22)

### Completed
- Installed native Windows **`torch 2.11.0+cu128`**, **`torchvision 0.26.0+cu128`**, and **`torchaudio 2.11.0+cu128`** inside `.venv` (`Python 3.14.3`) and verified CUDA execution on **`NVIDIA GeForce RTX 5050 Laptop GPU`**.
- Built leakage-safe grouped splits via [build_sprint_splits.py](../src/preprocessing/build_sprint_splits.py) (`datasets/splits/sprint_split_summary.json`):
  - `animals`: `2,420 / 520 / 521` (`18` spp, `leakage_check_passed: true`)
  - `plants`: `548 / 118 / 118` (`4` spp, `leakage_check_passed: true`)
  - `unified`: `2,968 / 638 / 639` (`22` spp, `0` cross-split group overlap)
  - `audio`: `87 / 17 / 16` (`10` classes: `9` animal spp + `background_environment`)
- Added non-destructive `256px` JPEG thumbnail caching in `experiments/.thumb_cache/` (gitignored; raw `datasets/` untouched) inside [vision_trainer.py](../src/training/vision_trainer.py) and parallel headless VLC decoding (`--no-video`, 4 workers) inside [audio_training.py](../src/training/audio_training.py).
- Trained and evaluated **all 4 models on RTX 5050 CUDA** (`experiments/sprint_training_summary.json`; total `2,112.6s`):
  - **`unified_22_biodiversity`** (`EfficientNet-B0`, `10` ep, `15.67 MB`): val **`87.62%`**, test Top-1 **`90.92%`**, Top-3 **`96.24%`**, Macro-F1 **`90.80%`** (every species F1 ≥ `81.97%`), MSP Open-Set AUROC **`0.6869`** (`known_mean_msp=0.8440`, `unknown_mean_msp=0.6113`, `balanced_threshold=0.82`).
  - **`animals_18_species`** (`EfficientNet-B0`, `10` ep, `15.64 MB`): val **`87.31%`**, test Top-1 **`89.64%`**, Top-3 **`97.70%`**, Macro-F1 **`89.69%`**, MSP Open-Set AUROC **`0.7587`**.
  - **`plants_4_species`** (`EfficientNet-B0`, `10` ep, `15.57 MB`): val **`96.61%`**, test Top-1 **`95.76%`**, Top-3 **`100.00%`**, Macro-F1 **`95.73%`**, MSP Open-Set AUROC **`0.8823`**.
  - **`audio_10_classes`** (`SmallBioacousticCNN_LogMel`, `35` ep, `1.22 MB`): val **`70.59%`**, test Top-1 **`50.00%`**, Top-3 **`75.00%`**, Macro-F1 **`38.98%`** (honest small-data baseline: `87` train clips across `10` classes, `5` classes have test support).
- Built unified inference engine [inference.py](../app/backend/inference.py) (vision + audio + Wikipedia/taxonomy/GloBI ecological context) and Streamlit UI [app.py](../app/frontend/app.py).
- Verified end-to-end smoke test [smoke_test_e2e.py](../src/evaluation/smoke_test_e2e.py) (`experiments/smoke_test_results.json`):
  - Known test image (`Axis axis`) → `KNOWN_SPECIES: Chital` (`95.49%`).
  - Known test audio (`Duttaphrynus melanostictus`) → `DETECTED_SOUND` (`74.85%`).
  - Unseen Spanish night-IR camera-trap image (`R0001-DONA_0006__20201024_421.JPEG`) → overconfident `Pavo cristatus` (`89.49%`), concretely illustrating why MSP baseline needs stronger OOD scoring (e.g., energy/Mahalanobis/foundation embeddings) in future work.
- Fixed UTF-8 BOM reading (`utf-8-sig`) in [test_phase6a_acquisition.py](../tests/test_phase6a_acquisition.py) without modifying raw Phase 6A CSVs.

## Stage 1 – Environment Alignment & Leakage-Resistant Splits (2026-12-23)

### Completed
- Aligned [configs/training_config.yaml](../configs/training_config.yaml) and [requirements.txt](../requirements.txt) with verified local hardware (`NVIDIA GeForce RTX 2050`, `4 GB VRAM`, `16 GB RAM`, `Windows 11`, `batch_size: 16`, `mixed_precision: true`).
- Installed `rasterio 1.5.2` (`affine 3.0.1`) in the active Python 3.13.5 environment so `tests/test_phase5j_readiness_audit.py` passes (`82 passed, 1 deselected` across all 22 test files).
- Attempted CUDA 12.6 PyTorch upgrade (`torch 2.14.1+cu126`, 2.6 GB wheel); aborted with `[Errno 28] No space left on device` because `C:` has only `1.31 GB` free (`D:` has `225.86 GB` free). Active environment retains `torch 2.14.1+cpu` (`cuda_available: False`); Stage 2 GPU acceleration requires a project-local `.venv` on `D:`.
- Implemented [stage1_split_pipeline.py](../src/preprocessing/stage1_split_pipeline.py) and [test_stage1_split_pipeline.py](../tests/test_stage1_split_pipeline.py) to generate leakage-resistant 70/15/15 grouped splits:
  - **Animals images (`3,461`):** `train=2,420`, `validation=521`, `test=520` (`leakage_check_passed=True`, `0` insufficient species, Spain WildINTEL strictly excluded).
  - **Plants images (`784`):** `train=548`, `validation=118`, `test=118` (`leakage_check_passed=True`, `0` insufficient species).
  - **Animal audio (`106` unique originals, `106/106` 1:1 linked to Phase 3D-1 derived MP3s):** `train=76`, `validation=16`, `test=14` (`leakage_check_passed=True`; 5 low-sample species with 1–3 recordings flagged in `insufficient_species`).
- Generated `datasets/splits/{animals,plants,audio}_{train,validation,test}.csv` and [stage1_split_report.json](../datasets/reports/stage1_split_report.json).

### Deferred (Awaiting Explicit Approval)
- Stage 2: DINOv2 frozen visual embedding baseline and BirdNET 3.0 audio baseline pipelines.

## Stage 2 – Environment, DINOv2 Visual Baseline & BirdNET 3.0 Audio Baseline (2026-12-23)

### Completed
- **Phase A (D: `.venv` & CUDA GPU):** Created `D:\OotyHacks\HACKHERE\.venv` using `D:` temp/cache, installed `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `torchaudio 2.11.0+cu126`, `timm 1.0.32`, `scikit-learn 1.10.0`, `birdnet 1.8.0`, `rasterio 1.5.2`, and `pytest 9.2.0` without modifying system Python. Verified CUDA execution on `NVIDIA GeForce RTX 2050`.
- **Phase B (DINOv2 `vit_small` Baseline):** Implemented [classification_metrics.py](../src/evaluation/classification_metrics.py), [evaluation_report.py](../src/evaluation/evaluation_report.py), [dinov2_baseline.py](../src/training/dinov2_baseline.py), [animal_training.py](../src/training/animal_training.py), [plant_training.py](../src/training/plant_training.py), and [test_dinov2_baseline.py](../tests/test_dinov2_baseline.py).
  - **Animals Test (18 spp, 520 images):** Accuracy `0.9038`, Macro F1 `0.9049`, Weighted F1 `0.9035`, Top-3 `0.9731` (peak VRAM `154.03 MB`).
  - **Plants Test (4 spp, 118 images):** Accuracy `0.9831`, Macro F1 `0.9830`, Weighted F1 `0.9832`, Top-3 `0.9915` (peak VRAM `154.09 MB`).
- **Phase C (BirdNET 3.0 Baseline):** Implemented [birdnet_baseline.py](../src/training/birdnet_baseline.py) and [test_birdnet_baseline.py](../tests/test_birdnet_baseline.py). Extracted 1,280-dim embeddings (`106/106` valid encoded) and `1,535` segment predictions (`model_version: 3.0`), with quality/silence checks (`1/106` flagged) and chunked recovery for `inat_snd_275571971_1418795.mp3`.
  - **Evaluated 4 sufficient-sample species (14 test clips):** Accuracy `0.5714`, Macro F1 `0.3974`, Top-3 `1.0000` (*Halcyon smyrnensis* F1 `0.9231`, *Panthera pardus* F1 `0.6667`; 5 low-sample species excluded from 3-way evaluation).

### Deferred (Awaiting Explicit Approval)
- Stage 3: Late fusion, quality-gated novelty scoring, and HDBSCAN clustering.

## Stage 3 – Quality-Gated Novelty Discovery & Ecological Correlation (2026-12-23)

### Completed
- Created [novelty_config.yaml](../configs/novelty_config.yaml) with empirically calibrated quality, novelty, HDBSCAN, and ecological correlation thresholds.
- Implemented [quality_gates.py](../src/evaluation/quality_gates.py) (visual resolution, Laplacian blur variance, embedding norm/NaN; audio duration, RMS, clipping, SNR proxy, segment validity), [novelty_scorer.py](../src/evaluation/novelty_scorer.py) (TRAIN-only prototypes + Ledoit-Wolf Mahalanobis + VALIDATION-calibrated 4-state triage), [novelty_clustering.py](../src/evaluation/novelty_clustering.py) (independent-modality HDBSCAN on L2-normalized embeddings), [ecological_correlator.py](../src/evaluation/ecological_correlator.py) (provenance-preserving GloBI, ESA WorldCover 10m, Copernicus DEM 90m, NASA POWER, taxonomy), and [stage3_pipeline.py](../src/evaluation/stage3_pipeline.py).
- Generated Stage 3 outputs: `datasets/reports/stage3_{animals,plants,audio}_novelty_results.csv`, `datasets/reports/stage3_novelty_report.{json,md}`, and PCA/distribution plots (`stage3_{animals,plants,audio}_embeddings_pca.png`, `stage3_novelty_score_distributions.png`).
- Added offline tests in [test_stage3_novelty_pipeline.py](../tests/test_stage3_novelty_pipeline.py).

### Deferred (Awaiting Explicit Approval)
- Stage 4: Application/API/UI integration or Perch v2 comparative audio experiment.

## Stage 4 – Biodiversity Investigation Dashboard & API (2026-12-23)

### Completed
- **Scientific Integrity Audits:** Clarified `frame_rms_dynamic_range_db` in [quality_gates.py](../src/evaluation/quality_gates.py) as an uncalibrated 90th-vs-10th-percentile 50ms frame RMS dynamic range (not a calibrated SNR), and explicitly tagged GloBI & taxonomy in [ecological_correlator.py](../src/evaluation/ecological_correlator.py) as `evidence_scope: "species_level"` vs `observation_level` for WorldCover/DEM/NASA POWER.
- **Backend & Assistant:** Implemented [data_service.py](../app/backend/data_service.py) (cached read-only Stage 3 loader), [explanation_assistant.py](../app/backend/explanation_assistant.py) (evidence-cited, non-hallucinating explainer), and [api.py](../app/backend/api.py) (FastAPI REST endpoints).
- **Dashboard UI:** Implemented [dashboard.py](../app/frontend/dashboard.py) (5 tabs: Overview, Visual Investigation, Audio Investigation with playback & spectrogram, Cluster Explorer with PCA plot, and Ecological Evidence) and [dashboard_guide.md](dashboard_guide.md).
- **Tests:** Added [test_stage4_dashboard_api.py](../tests/test_stage4_dashboard_api.py) covering API endpoints, 404 handling, missing media/ecology, and GloBI species-level provenance.

### Deferred (Awaiting Explicit Approval)
- Perch v2 comparative audio experiment / Stage 5 field integration.

## Stage 5 – Perch v2 Comparative Bioacoustic Experiment (2026-12-23)

### Completed
- **Perch v2 Setup:** Installed `tensorflow 2.22.1` into `D:\OotyHacks\HACKHERE\.venv` and cached the Perch v2 SavedModel (`379 MB`, `1,536-dim`, `32 kHz`, `5.0 s` segments, `14,795` iNat2024+FSD50K classes) on `D:\OotyHacks\.birdnet_appdata` via `birdnet.load_perch_v2(device="CPU")`.
- **Extraction & Classification:** Implemented [perch_v2_baseline.py](../src/training/perch_v2_baseline.py) (`106/106` recordings encoded cleanly) and [audio_model_comparison.py](../src/evaluation/audio_model_comparison.py).
  - **Perch v2 Test (4 evaluated spp, 14 clips):** Accuracy `0.6429`, Macro F1 `0.5750`, Weighted F1 `0.5929`, Top-3 `1.0000` (*Panthera pardus* F1 `1.0000`, *Duttaphrynus melanostictus* F1 `0.5000`, *Halcyon smyrnensis* F1 `0.8000`, *Pavo cristatus* `0.0000`).
  - **BirdNET 3.0 Test (same splits):** Accuracy `0.5714`, Macro F1 `0.3974`, Weighted F1 `0.4908`, Top-3 `1.0000` (*Halcyon smyrnensis* F1 `0.9231`, *Panthera pardus* F1 `0.6667`).
- **Dashboard & Tests:** Added `/audio/comparison` in [api.py](../app/backend/api.py), model comparison table & PCA plot in [dashboard.py](../app/frontend/dashboard.py), and [test_perch_v2_comparison.py](../tests/test_perch_v2_comparison.py).

### Deferred (Awaiting Explicit Approval)
- Stage 6: Field recording / camera-trap acquisition or production packaging.

## Stage 6 – Western Ghats Field Data Expansion & Multimodal Acquisition (2026-12-23)

### Completed
- **Acquisition Pipeline & Audit:** Audited Phase 3E, 5F, 5G, and 5H pipelines; confirmed `0` legally reusable (`CC0`/`CC-BY`/`CC-BY-SA`), unauthenticated Indian/WG raw camera-trap JPEG binaries exist (Poomale metadata-only, GBIF `IN` `MACHINE_OBSERVATION` returns Smithsonian museum specimens or Xeno-canto NC spectrograms, LILA held `CDLA`, WII `CC-BY-NC`).
- **Western Ghats Field & Multimodal Acquisition:** Implemented [stage6_wg_acquisition.py](../src/dataset/stage6_wg_acquisition.py) and [test_stage6_wg_acquisition.py](../tests/test_stage6_wg_acquisition.py), acquiring verified `CC0`/`CC-BY`/`CC-BY-SA` Western Ghats (`8.0–21.5°N, 72.5–77.5°E`) Amphibia, Mammalia, Insecta, and paired photo+sound observations into `datasets/phase6/` without modifying Stage 1/2 splits or BirdNET/Perch v2 outputs.
- **Reports:** Generated `datasets/phase6/multimodal_observations.{csv,jsonl}` and `datasets/reports/stage6_coverage_report.{json,md}`.

### Deferred (Awaiting Explicit Approval)
- Stage 7: Re-splitting / retraining / dual-model audio routing with Stage 6 expanded corpus.

## Stage 7 – Expanded Dataset Integration, Dual-Model Evaluation & Multimodal Dashboard (2026-12-23)

### Completed
- **Leakage-Safe Expanded Splits:** Implemented [stage7_expanded_splits.py](../src/preprocessing/stage7_expanded_splits.py) integrating `106` Stage 1 + `75` Stage 6 Western Ghats recordings (`181` total across `44` species; `train=142`, `validation=21`, `test=18`; `8` species eligible for 3-way evaluation; `36` low-sample species flagged in `insufficient_species`; Stage 1 held-out test set preserved untouched).
- **Dual-Model Expanded Audio Evaluation & Novelty:** Implemented [stage7_dual_audio_eval.py](../src/training/stage7_dual_audio_eval.py) evaluating BirdNET 3.0 (`1,280-dim`) and Perch v2 (`1,536-dim`) independently on the expanded splits, plus independent novelty scoring & HDBSCAN clustering (`datasets/reports/stage7_*`).
- **Multimodal Paired Dashboard:** Added `list_paired_multimodal()` in [data_service.py](../app/backend/data_service.py), `/multimodal/paired` endpoints in [api.py](../app/backend/api.py), Tab `F. Multimodal Paired (23)` in [dashboard.py](../app/frontend/dashboard.py) (late evidence correlation only), and [test_stage7_multimodal.py](../tests/test_stage7_multimodal.py).

### Deferred (Awaiting Explicit Approval)
- Stage 8: Production deployment / dual-model audio routing / field camera-trap integration.

## Stage 8A – Western Ghats Annotated Soundscape Training & Evaluation (2026-12-24)

### Completed
- **Phase A (Soundscape Audit):** Audited all `1,115` `.flac` files (`8.84 GB`, `79.07` hours, `32,000 Hz` mono, `240.0–299.99 s`, `0` corrupt, `0` SHA-256 duplicates, `45` site codes `001`–`045`) and `30,324` annotations across `116` bird species (`datasets/phase8/reports/soundscape_dataset_audit.{json,md}`, `soundscape_species_distribution.csv`).
- **Phase B (Multilabel Segmentation & QC):** Implemented [phase8_soundscape_segments.py](../src/dataset/phase8_soundscape_segments.py) generating `16,581` valid 5.0 s windows (`2,244` multilabel) across `1,114` recordings while excluding `761` zero/negative-duration rows and `22` unmapped `"????"` rows (`datasets/phase8/segments/soundscape_segments.csv`, `soundscape_segmentation_qc.json`).
- **Phase C (Leakage-Safe Splits):** Implemented [phase8_soundscape_splits.py](../src/preprocessing/phase8_soundscape_splits.py) creating `recording_heldout` (`780/167/167` recordings, `47` eligible species, `69` excluded) and `site_heldout` (`31/7/7` sites, `39` eligible species, `77` excluded), with `0` cross-dataset SHA-256 duplicates vs Stages 1–7 (`datasets/phase8/reports/phase8_split_leakage_report.json`).
- **Phases D–E (Separate Feature Extraction):** Implemented [phase8_feature_extraction.py](../src/training/phase8_feature_extraction.py) and extracted `16,581 / 16,581` valid embeddings independently for **BirdNET 3.0** (`1,280` dims, `521.96 s` on GPU) and **Perch v2** (`1,536` dims, `3,162.76 s` on CPU).
- **Phases F–I (Multilabel Evaluation & Visualizations):** Implemented [phase8_multilabel_eval.py](../src/training/phase8_multilabel_eval.py) comparing `logistic_regression`, `random_forest`, and `svm_calibrated` with validation-only threshold calibration. `logistic_regression` won on validation Macro F1 in all 4 `(model, regime)` settings. On `recording_heldout` test (`167` recordings, `2,689` segments), Perch v2 led segment-level (`Macro F1 0.2061`, `mAP 0.1942` vs BirdNET `0.1708`, `0.1652`) and recording-level `mAP` (`0.2805` vs `0.2562`), while BirdNET led recording-level `Macro F1` (`0.2389` vs `0.2160`). Both dropped sharply on `site_heldout` (`Seg Macro F1`: `0.0497` BirdNET / `0.0604` Perch v2). Generated `phase8_eval_report.{json,md}` and 8 PNG charts under `datasets/phase8/reports/`.
- **Phase J (Tests):** Added [test_phase8_soundscape.py](../tests/test_phase8_soundscape.py).
