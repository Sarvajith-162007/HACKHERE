# Phase 3C – Alternative Open Audio Discovery & Acquisition Report

Generated: `2026-12-20T05:57:17+00:00`

## Summary

- **Existing preserved recordings (Phase 3 + 3B):** 93 (90 animal + 3 env)
- **New Phase 3C candidates inspected:** 664
- **New valid animal recordings acquired:** **+16**
- **Total valid distinct animal recordings:** **106**
- **Environmental background recordings (separate dir):** 3
- **Total valid audio files on disk:** **109**
- **Total audio storage:** **320.41 MB**
- **Xeno-canto API used:** **No**
- **Status breakdown:** `{'existing_preserved': 93, 'downloaded_valid': 16, 'excluded': 516, 'failed': 47, 'skipped_duplicate': 85}`
- **Sources (all valid):** `{'iNaturalist_Sound': 86, 'GBIF_Sound': 4, 'audioBlast:TSA': 16, 'Wikimedia_Commons': 3}`
- **Licences (all valid):** `{'CC-BY': 71, 'CC-BY-SA': 26, 'CC0': 12}`
- **Formats (all valid):** `{'M4A': 23, 'WAV': 66, 'MP3': 16, 'AAC': 1, 'OGG': 3}`
- **Measured durations:** `{'measured_count': 92, 'unmeasured_count': 17, 'min_sec': 1.52, 'max_sec': 228.91, 'avg_sec': 27.36, 'total_minutes': 41.95}`
- **Species without audio:** 9 / 18
- **Species below 50-recording minimum:** 18 / 18

## Discovery Leads & Alternative Sources Audited

- **`Dryad_10.5061_dryad.866t1g1rh`:** EXCLUDED — CC0 1.0, 176 GB Southeast Cameroon rainforest (not India/WG); Identification CSV returned HTTP 401 without Dryad auth. Not downloaded.
- **`PeaDetect_10.1016_j.dib.2026.113038_Zenodo_18948717`:** EXCLUDED — CONFLICTS WITH LICENCE POLICY. Zenodo API metadata lists cc-by-4.0, HOWEVER Documentation/README.txt Section 5.1 explicitly states CC BY-NC 4.0 and 87% Xeno-Canto CC-BY-NC clips (2,567/2,950). 1.76 GB audio archive NOT downloaded.
- **`Tierstimmenarchiv_via_audioBlast`:** USED WITH PER-RECORDING LICENCE VERIFICATION — checked each individual TSA detail page on suche.tierstimmenarchiv.de before downloading CC BY-SA recordings.
- **`Freesound_API_v2`:** EXCLUDED — HTTP 401 (authentication credentials required). Not bypassed.
- **`Zenodo_species_audio_search`:** 0 records attaching audio files (.wav/.mp3/.flac/.ogg/.m4a) in top 10 hits across 9 target species.
- **`InsectSet459`:** Orthoptera & Cicadidae only (excludes our 3 Lepidoptera butterfly species).
- **`Xeno_canto_API`:** NOT USED per explicit policy (no API key available).

## Per-Species Animal Audio Coverage

| Category | Scientific Name | Common Name | Inspected | Preserved | New 3C | Total Valid | ≥50 | Formats | MB |
|---|---|---|---:|---:|---:|---:|---|---|---:|
| birds | *Pavo cristatus* | Indian Peafowl | 144 | 18 | 0 | **18** | no | M4A:3;MP3:6;WAV:9 | 11.04 |
| birds | *Halcyon smyrnensis* | White-throated Kingfisher | 217 | 42 | 0 | **42** | no | M4A:9;MP3:4;WAV:29 | 49.81 |
| birds | *Zosterops palpebrosus* | Indian White-eye | 43 | 3 | 0 | **3** | no | MP3:2;WAV:1 | 2.18 |
| insects | *Jamides celeno* | Common Caerulean | 0 | 0 | 0 | **0** | no | none | 0.00 |
| insects | *Leptosia nina* | Psyche | 0 | 0 | 0 | **0** | no | none | 0.00 |
| insects | *Neptis hylas* | Common Sailor | 0 | 0 | 0 | **0** | no | none | 0.00 |
| mammals | *Panthera pardus* | Leopard | 102 | 0 | 16 | **16** | no | WAV:16 | 197.25 |
| mammals | *Axis axis* | Chital | 19 | 2 | 0 | **2** | no | M4A:2 | 1.04 |
| mammals | *Macaca radiata* | Bonnet Macaque | 9 | 2 | 0 | **2** | no | WAV:2 | 11.20 |
| aquatic | *Oreochromis niloticus* | Nile Tilapia | 1 | 0 | 0 | **0** | no | none | 0.00 |
| aquatic | *Ocypode ceratophthalmus* | Horned Ghost Crab | 0 | 0 | 0 | **0** | no | none | 0.00 |
| aquatic | *Etroplus suratensis* | Pearlspot | 0 | 0 | 0 | **0** | no | none | 0.00 |
| reptiles | *Calotes versicolor* | Oriental Garden Lizard | 0 | 0 | 0 | **0** | no | none | 0.00 |
| reptiles | *Calotes calotes* | Common Green Forest Lizard | 0 | 0 | 0 | **0** | no | none | 0.00 |
| reptiles | *Varanus bengalensis* | Bengal Monitor | 0 | 0 | 0 | **0** | no | none | 0.00 |
| amphibians | *Duttaphrynus melanostictus* | Common Indian Toad | 203 | 21 | 0 | **21** | no | AAC:1;M4A:9;MP3:3;WAV:8 | 38.60 |
| amphibians | *Hoplobatrachus tigerinus* | Indian Bullfrog | 12 | 1 | 0 | **1** | no | WAV:1 | 1.79 |
| amphibians | *Euphlyctis cyanophlyctis* | Indian Skipper Frog | 4 | 1 | 0 | **1** | no | MP3:1 | 0.17 |

STOP — awaiting instructions before preprocessing, splitting, or application work.