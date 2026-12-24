# Phase 3 – Multimodal Biodiversity Acquisition Summary

Generated: `2026-12-20T04:38:00+00:00`

> **Licence policy enforced across all modalities:** `CC0`, `CC-BY`, `CC-BY-SA` only.  
> **Approved 22-species shortlist:** unchanged across images, audio, and text.  
> **Image dataset status:** untouched (`4,245` verified unique images on disk, `2,372.31 MB`).

---

## Cross-Modal Inventory

| Modality | Valid Records / Files | Storage | Primary Sources | Manifest |
|---|---:|---:|---|---|
| Images *(untouched)* | **4,245** | 2,372.31 MB | `iNaturalist_API` (3,528), `GBIF` (717) | `datasets/metadata/phase3_download_manifest.csv` |
| Audio *(new)* | **36** | 35.79 MB | `iNaturalist_Sound` (36) | `datasets/metadata/phase3_audio_manifest.csv` |
| Text *(new)* | **89** valid manifest records (25 descriptions, 64 taxonomy, 449 distributions, 524 vernacular/synonym rows, 22 conservation pointers) | lightweight JSONL/CSV | `Catalogue_of_Life`, `GBIF_Backbone`, `iNaturalist_Taxa`, `Wikipedia_EN`, `GBIF_Description` | `datasets/metadata/phase3_text_manifest.csv` |

---

## 1. Audio Candidates Inspected
- **133** candidate audio records inspected across `iNaturalist_Sound` and `GBIF_Sound`.

## 2. Audio Recordings Successfully Downloaded
- **36** legally usable recordings downloaded, hash-checked, and verified on disk under `datasets/audio/<category>/<species_id>/` (exact 1:1 match: `36` manifest valid == `36` disk files == `36` unique SHA-256 hashes; `0` disallowed licences).

## 3. Failed, Excluded & Duplicate Audio Records
- **Skipped duplicates:** **41** (`37` duplicate URLs + `4` cross-source iNaturalist observations syndicated through GBIF)
- **Excluded:** **38** (`18` `CC-BY-NC-SA`, `6` `CC-BY-NC`, `14` exceeding per-species cap of 10)
- **Rejected as `invalid_audio` by stdlib validator:** **17** (`16` IEEE float WAV format code `3` and `1` extended WAV header `000` — valid WAVE containers unsupported by Python stdlib `wave`, not necessarily corrupt)
- **Failed downloads:** **1** (`non_audio_content_type:text/html`)
- All non-downloaded rows are logged in `datasets/reports/phase3_audio_failed_downloads.csv`.

## 4. Audio Counts per Species & Category
- **Birds (21):** *Pavo cristatus* (**10**), *Halcyon smyrnensis* (**9**), *Zosterops palpebrosus* (**2**)
- **Amphibians (12):** *Duttaphrynus melanostictus* (**10**), *Hoplobatrachus tigerinus* (**1**), *Euphlyctis cyanophlyctis* (**1**)
- **Mammals (3):** *Axis axis* (**2**), *Macaca radiata* (**1**), *Panthera pardus* (**0**)
- **Insects (0), Aquatic (0), Reptiles (0), Plants (0):** zero approved downloadable recordings available in open `CC0`/`CC-BY`/`CC-BY-SA` queries.

## 5. Audio Formats & Total Storage
- **Formats (valid):** `WAV`: **14**, `M4A`: **12**, `MP3`: **9**, `AAC`: **1**
- **Total audio storage:** **35.79 MB**

## 6. Text Records Acquired
- **370** total text manifest rows evaluated: **89 valid** attributed records, **281 excluded** (GBIF checklist descriptions lacking approved per-description licences).
- Structured outputs saved under `datasets/text/`:
  - `species_profiles.jsonl` (**25** source-separated descriptions)
  - `taxonomy.csv` (**64** rows across 3 taxonomic sources)
  - `habitats_and_distribution.csv` (**449** rows)
  - `vernacular_and_synonyms.csv` (**524** rows)
  - `conservation_status.csv` (**22** pointer rows; restricted IUCN data explicitly flagged)

## 7. Text Records per Species & Information Category
- **Taxonomy (`64`):** `Catalogue_of_Life`: 22/22, `GBIF_Backbone`: 21/22, `iNaturalist_Taxa`: 21/22
- **Descriptions (`25`):** `Wikipedia_EN` (`CC-BY-SA`): 20/22, `GBIF_Description` (`CC-BY`): 5 (*WRiMS*, *Tay Yen Tu*, *Can Gio Mangrove*)
- **Distributions (`449`):** 19/22 species covered (`Jamides celeno`, `Leptosia nina`, `Neptis hylas` returned 0 GBIF distribution entries)
- **Taxonomy conflicts flagged (NOT silently resolved):** **2**
  - *Oreochromis niloticus*: `order` = `Cichliformes` (Catalogue of Life) vs `Perciformes` (GBIF Backbone)
  - *Etroplus suratensis*: `order` = `Cichliformes` (Catalogue of Life) vs `Perciformes` (GBIF Backbone)

## 8. Sources & Licence Distribution
- **Audio (36 valid):** `iNaturalist_Sound`: 36 (`CC-BY`: **28**, `CC0`: **6**, `CC-BY-SA`: **2**)
- **Text (89 valid):** `CC-BY`: **69** (`Catalogue_of_Life`: 22, `GBIF_Backbone`: 21, `iNaturalist_Taxa`: 21, `GBIF_Description`: 5), `CC-BY-SA`: **20** (`Wikipedia_EN`: 20)

## 9. Missing Information & Species Without Audio
- **Species without audio (14 / 22):** *Jamides celeno*, *Leptosia nina*, *Neptis hylas*, *Panthera pardus*, *Oreochromis niloticus*, *Ocypode ceratophthalmus*, *Etroplus suratensis*, *Calotes versicolor*, *Calotes calotes*, *Varanus bengalensis*, *Mallotus philippensis*, *Calotropis gigantea*, *Hibiscus rosa-sinensis*, *Asystasia gangetica*.
- **Species missing approved text descriptions (2 / 22):** *Calotropis gigantea*, *Asystasia gangetica*.
- **Ecological fields (`diet`, `behaviour`, `reproduction`):** Not uniformly exposed as structured CC0/CC-BY/CC-BY-SA API fields in GBIF/COL/iNat without fetching restricted checklists; left blank rather than fabricated.

## 10. Access, Licensing & Technical Limitations
- **Xeno-canto:** Legacy v2 API returned `HTTP 404`; API v3 requires a registered `XC_API_KEY`. Not bypassed.
- **Macaulay Library:** Excluded — contributors retain copyright; bulk/personal downloads require Cornell Lab agreement.
- **IUCN Red List API:** Excluded — requires API token and non-commercial terms apply.
- **Plants of the World Online (POWO):** Excluded — no verified `CC0`/`CC-BY`/`CC-BY-SA` commercial-safe API.
- **Audio duration/codec limitation:** `ffprobe`/`ffmpeg`/`mutagen`/`soundfile` are not installed. Integer-PCM WAV durations are read via stdlib `wave` (e.g., `12.2s–39.1s`); compressed formats (`M4A`/`MP3`/`AAC`) leave duration blank; IEEE-float WAVs (format code `3`, 16 recordings) and 1 extended WAV header were conservatively excluded by stdlib `wave`.

---

**STOP — Phase 3 audio and text acquisition is complete.** No preprocessing, dataset splitting, training, or application development has been started.
