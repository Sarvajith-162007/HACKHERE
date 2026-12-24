# Phase 3D-2 – Complete MP3 Audio Coverage Report

Generated: `2026-12-20T09:36:03+00:00`

## Summary

- **Existing Phase 3D-1 MP3s preserved untouched:** 106
- **TSA `ConnectionError` retry attempted (single-worker, 2s delay):** 40
- **TSA >40 MB strictly NOT retried:** 7
- **TSA retry outcomes:** `{'failed_download': 40}`
- **New recordings recovered & converted to validated MP3:** **+0**
- **Total validated MP3 files:** **106** (`unique MP3 SHA-256: 106`, `decode_verified: 106/106`)
- **Total original animal audio storage:** 313.09 MB
- **Total MP3 storage:** 36.10 MB
- **Total MP3 duration:** 38.27 minutes
- **Species with MP3 coverage:** **9 / 18**
- **Species still without MP3 coverage:** **9 / 18**
- **Xeno-canto API used:** **No**
- **Sources (valid):** `{'iNaturalist_Sound': 86, 'GBIF_Sound': 4, 'audioBlast:TSA': 16}`
- **Licences (valid):** `{'CC-BY': 69, 'CC-BY-SA': 25, 'CC0': 12}`

## Final 18-Species MP3 Coverage Table

| Category | Scientific Name | Existing MP3 | New 3D-2 | Total MP3 | Covered | Duration (min) | MP3 MB | Note |
|---|---|---:|---:|---:|---|---:|---:|---|
| birds | *Pavo cristatus* | 18 | 0 | **18** | yes | 2.98 | 2.76 | covered |
| birds | *Halcyon smyrnensis* | 42 | 0 | **42** | yes | 11.29 | 11.01 | covered |
| birds | *Zosterops palpebrosus* | 3 | 0 | **3** | yes | 0.54 | 0.51 | covered |
| insects | *Jamides celeno* | 0 | 0 | **0** | no | 0.00 | 0.00 | No biological audio in iNat/GBIF/audioBlast/Wikimedia/Zenodo/Dryad (non-vocal Lepidoptera butterfly). |
| insects | *Leptosia nina* | 0 | 0 | **0** | no | 0.00 | 0.00 | No biological audio in iNat/GBIF/audioBlast/Wikimedia/Zenodo/Dryad (non-vocal Lepidoptera butterfly). |
| insects | *Neptis hylas* | 0 | 0 | **0** | no | 0.00 | 0.00 | No biological audio in iNat/GBIF/audioBlast/Wikimedia/Zenodo/Dryad (non-vocal Lepidoptera butterfly). |
| mammals | *Panthera pardus* | 16 | 0 | **16** | yes | 10.51 | 9.62 | covered |
| mammals | *Axis axis* | 2 | 0 | **2** | yes | 1.77 | 1.62 | covered |
| mammals | *Macaca radiata* | 2 | 0 | **2** | yes | 0.82 | 0.75 | covered |
| aquatic | *Oreochromis niloticus* | 0 | 0 | **0** | no | 0.00 | 0.00 | Only 1 iNat/GBIF sound exists (obs 229667253), excluded as CC-BY-NC 4.0. |
| aquatic | *Ocypode ceratophthalmus* | 0 | 0 | **0** | no | 0.00 | 0.00 | No open-licence biological audio found across checked repos & verified synonyms. |
| aquatic | *Etroplus suratensis* | 0 | 0 | **0** | no | 0.00 | 0.00 | No open-licence biological audio found across checked repos & verified synonyms. |
| reptiles | *Calotes versicolor* | 0 | 0 | **0** | no | 0.00 | 0.00 | Only Wikimedia hit was French spoken pronunciation (File:Fr-Calotes versicolor.ogg), rejected. |
| reptiles | *Calotes calotes* | 0 | 0 | **0** | no | 0.00 | 0.00 | No open-licence biological audio found across checked repos & verified synonyms. |
| reptiles | *Varanus bengalensis* | 0 | 0 | **0** | no | 0.00 | 0.00 | No open-licence biological audio found across checked repos & verified synonyms. |
| amphibians | *Duttaphrynus melanostictus* | 21 | 0 | **21** | yes | 10.12 | 9.50 | covered |
| amphibians | *Hoplobatrachus tigerinus* | 1 | 0 | **1** | yes | 0.16 | 0.15 | covered |
| amphibians | *Euphlyctis cyanophlyctis* | 1 | 0 | **1** | yes | 0.08 | 0.17 | covered |

STOP — awaiting instructions before preprocessing, splitting, training, or UI development.