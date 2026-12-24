# Phase 3 – Biodiversity Audio Acquisition Report

Generated: `2026-12-20T04:37:53+00:00`

## Summary

- **Audio candidates inspected:** 133
- **Successfully downloaded & validated:** **36**
- **Status breakdown:** `{'downloaded_valid': 36, 'invalid_audio': 17, 'excluded': 38, 'failed': 1, 'skipped_duplicate': 41}`
- **Formats (valid):** `{'M4A': 12, 'WAV': 14, 'MP3': 9, 'AAC': 1}`
- **Sources (valid):** `{'iNaturalist_Sound': 36}`
- **Licences (valid):** `{'CC-BY': 28, 'CC-BY-SA': 2, 'CC0': 6}`
- **Total audio storage:** **35.79 MB**
- **Species without approved downloadable audio:** 14 / 22

## Source Access & Licensing Notes

- **Xeno-canto:** `auth_required_or_unavailable` — Xeno-canto v2 returned HTTP 404; API v3 requires a registered XC_API_KEY. Not bypassed.
- **Macaulay Library:** `excluded_copyrighted` — not downloaded (explicit Cornell Lab licence required).
- **iNaturalist Sounds & GBIF Sound:** queried with strict `CC0`/`CC-BY`/`CC-BY-SA` filters.

## Per-Species Audio Counts

| Category | Scientific Name | Common Name | Downloaded Valid | iNat Total (Any Lic) | GBIF Total (Any Lic) |
|---|---|---|---:|---:|---:|
| birds | *Pavo cristatus* | Indian Peafowl | **10** | 236 | 547 |
| birds | *Halcyon smyrnensis* | White-throated Kingfisher | **9** | 300 | 486 |
| birds | *Zosterops palpebrosus* | Indian White-eye | **2** | 33 | 27 |
| insects | *Jamides celeno* | Common Caerulean | **0** | 0 | 0 |
| insects | *Leptosia nina* | Psyche | **0** | 0 | 0 |
| insects | *Neptis hylas* | Common Sailor | **0** | 0 | 0 |
| mammals | *Panthera pardus* | Leopard | **0** | 8 | 69 |
| mammals | *Axis axis* | Chital | **2** | 11 | 11 |
| mammals | *Macaca radiata* | Bonnet Macaque | **1** | 5 | 3 |
| aquatic | *Oreochromis niloticus* | Nile Tilapia | **0** | 1 | 1 |
| aquatic | *Ocypode ceratophthalmus* | Horned Ghost Crab | **0** | 0 | 0 |
| aquatic | *Etroplus suratensis* | Pearlspot | **0** | 0 | 0 |
| reptiles | *Calotes versicolor* | Oriental Garden Lizard | **0** | 0 | 0 |
| reptiles | *Calotes calotes* | Common Green Forest Lizard | **0** | 0 | 0 |
| reptiles | *Varanus bengalensis* | Bengal Monitor | **0** | 0 | 0 |
| amphibians | *Duttaphrynus melanostictus* | Common Indian Toad | **10** | 174 | 128 |
| amphibians | *Hoplobatrachus tigerinus* | Indian Bullfrog | **1** | 12 | 12 |
| amphibians | *Euphlyctis cyanophlyctis* | Indian Skipper Frog | **1** | 3 | 7 |
| trees | *Mallotus philippensis* | Kamala Tree | **0** | 0 | 0 |
| shrubs | *Calotropis gigantea* | Giant Milkweed | **0** | 0 | 0 |
| flowers | *Hibiscus rosa-sinensis* | Chinese Hibiscus | **0** | 0 | 0 |
| herbs | *Asystasia gangetica* | Coromandel | **0** | 0 | 0 |

## Limitations

- WAV durations are measured via Python stdlib 'wave'. Compressed formats (MP3/M4A/OGG/FLAC/WEBM) are validated via magic-byte headers; duration is left blank because ffprobe/mutagen are not installed.