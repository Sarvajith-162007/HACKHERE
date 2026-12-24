# Phase 3 – Biodiversity Text Acquisition Report

Generated: `2026-12-20T04:37:55+00:00`

## Summary

- **Species covered:** 22
- **Valid attributed manifest records:** **89** (excluded by licence check: 281)
- **Species profile descriptions (`species_profiles.jsonl`):** 25
- **Taxonomy records (`taxonomy.csv`):** 64
- **Habitat/distribution rows (`habitats_and_distribution.csv`):** 449
- **Vernacular/synonym rows (`vernacular_and_synonyms.csv`):** 524
- **Conservation pointer rows (`conservation_status.csv`):** 22
- **Taxonomy conflicts flagged (not silently resolved):** 2
- **Sources (valid):** `{'GBIF_Backbone': 21, 'Catalogue_of_Life': 22, 'iNaturalist_Taxa': 21, 'Wikipedia_EN': 20, 'GBIF_Description:Butterflies (Lepidoptera) of the Can Gio Mangrove Biosphere Reserve, Vietnam': 1, 'GBIF_Description:WRiMS': 2, 'GBIF_Description:New records and an updated checklist of the herpetofauna from Tay Yen Tu Nature Reserve, north-eastern Vietnam': 2}`
- **Licences (valid):** `{'CC-BY': 69, 'CC-BY-SA': 20}`

## Per-Species Coverage

| Scientific Name | Taxonomy Sources | Approved Descriptions | Distributions |
|---|---:|---:|---:|
| *Pavo cristatus* | 3 | 1 | 50 |
| *Halcyon smyrnensis* | 3 | 1 | 9 |
| *Zosterops palpebrosus* | 3 | 1 | 11 |
| *Jamides celeno* | 3 | 1 | 0 |
| *Leptosia nina* | 2 | 1 | 0 |
| *Neptis hylas* | 3 | 2 | 0 |
| *Panthera pardus* | 3 | 1 | 19 |
| *Axis axis* | 3 | 1 | 40 |
| *Macaca radiata* | 3 | 1 | 3 |
| *Oreochromis niloticus* | 3 | 3 | 27 |
| *Ocypode ceratophthalmus* | 3 | 1 | 37 |
| *Etroplus suratensis* | 3 | 1 | 9 |
| *Calotes versicolor* | 3 | 1 | 11 |
| *Calotes calotes* | 3 | 1 | 3 |
| *Varanus bengalensis* | 3 | 1 | 4 |
| *Duttaphrynus melanostictus* | 3 | 3 | 28 |
| *Hoplobatrachus tigerinus* | 3 | 1 | 9 |
| *Euphlyctis cyanophlyctis* | 3 | 1 | 1 |
| *Mallotus philippensis* | 3 | 1 | 42 |
| *Calotropis gigantea* | 3 | 0 | 49 |
| *Hibiscus rosa-sinensis* | 2 | 1 | 50 |
| *Asystasia gangetica* | 3 | 0 | 47 |

## Source Restrictions & Limitations

- **IUCN Red List API:** Excluded — requires API token and non-commercial terms apply.
- **POWO:** Excluded — no verified CC0/CC-BY/CC-BY-SA bulk/API access.
- **GBIF Descriptions:** Per-description licences missing or disallowed are explicitly excluded in `phase3_text_manifest.csv`.

## Flagged Taxonomy Conflicts

- `oreochromis_niloticus`: order_mismatch:[('Catalogue_of_Life', 'cichliformes'), ('GBIF_Backbone', 'perciformes')]
- `etroplus_suratensis`: order_mismatch:[('Catalogue_of_Life', 'cichliformes'), ('GBIF_Backbone', 'perciformes')]