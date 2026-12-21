# Dataset Discovery Report — HACKHERE (Phase 2)

Generated: `2026-12-19T14:39:30+00:00`

## Summary

- **Datasets checked:** 8
- **Fully inspected (metadata):** 4
- **Partially inspected (metadata-limited):** 4
- **Unavailable / access restricted:** 0
- **Total metadata downloaded:** 57.16 MB (zero image binaries)
- **Overlapping canonical species across datasets:** 513

## Per-Dataset Findings

| Dataset | Status | Species Identified | Image Records | Missing Scientific Names | Metadata Size (MB) |
|---|---|---:|---:|---:|---:|
| `GBIF` | `inspected` | 562 | 1,634 | 22 | 12.61 |
| `PlantNet_300K_v2` | `inspected` | 1,000 | 306,087 | 2,954 | 26.57 |
| `Caltech_Camera_Traps` | `inspected` | 22 | 243,100 | 243,100 | 8.60 |
| `iNaturalist_2021` | `inspected` | 9,658 | 100,000 | 3,420 | 9.34 |
| `CUB_200_2011` | `partial` | 200 | 11,788 | 11,788 | 0.01 |
| `IP102` | `partial` | 102 | 0 | 102 | 0.01 |
| `PlantVillage` | `partial` | 38 | 0 | 38 | 0.04 |
| `FishNet` | `partial` | 0 | 0 | 0 | 0.00 |

### GBIF
- **Provider:** Global Biodiversity Information Facility (GBIF)
- **Metadata source:** https://api.gbif.org/v1/occurrence/search
- **Status:** `inspected`
- **Image retrieval mechanism:** GBIF Occurrence API returns external publisher URLs in media[].identifier (GBIF does not host image binaries; external link rot possible).
- **Access restrictions:** CC0, CC BY, or CC BY-NC per record/publisher. Must cite GBIF download DOI.
- **Categories:** `{'other_plants': 290, 'birds': 134, 'insects': 85, 'other_animals': 36, 'mammals': 12, 'aquatic': 3, 'amphibians': 2}`
- **Licence summary (top):** `{'http://creativecommons.org/licenses/by-nc/4.0/legalcode': 1362, 'http://creativecommons.org/licenses/by/4.0/legalcode': 204, 'http://creativecommons.org/publicdomain/zero/1.0/legalcode': 68}`
- **Geographical coverage:** `{'global': 953, 'india': 953, 'western_ghats': 600}`
- **Notes / errors / limitations:**
  - Query 'western_ghats_animals' matched 761,116 StillImage occurrence records on GBIF (sampled 300).
  - Query 'western_ghats_plants' matched 170,657 StillImage occurrence records on GBIF (sampled 300).
  - Query 'india_animals' matched 1,635,866 StillImage occurrence records on GBIF (sampled 300).
  - Query 'india_plants' matched 406,688 StillImage occurrence records on GBIF (sampled 300).
  - GBIF results represent a bounded metadata sample (up to 300 occurrences per regional query), not exhaustive full-GBIF counts. Image URLs are externally hosted and were not downloaded or probed.

### PlantNet_300K_v2
- **Provider:** Pl@ntNet / Zenodo (DOI: 10.5281/zenodo.10419064)
- **Metadata source:** https://zenodo.org/api/records/10419064
- **Status:** `inspected`
- **Image retrieval mechanism:** Zenodo archive download (per-species selective extraction after full archive fetch; no direct per-image URLs in CSV)
- **Access restrictions:** Per-image licences (cc-by-sa, cc-by-nc, cc-by-nc-sa); group splits by PN_observation_id.
- **Categories:** `{'other_plants': 1000}`
- **Licence summary (top):** `{'cc-by-sa': 305614, 'cc-by-nc': 376, 'cc-by-nc-sa': 97}`
- **Geographical coverage:** `{'unknown': 306087}`
- **Notes / errors / limitations:**
  - Image archive(s) detected on Zenodo (NOT downloaded): {'images.zip': 41819638938}
  - species_metadata.csv does not provide botanical growth form (tree/shrub/herb/flower), so species default to 'other_plants' until curated.
  - plantnet300K_metadata.csv does not include GPS coordinates; geographical coverage is marked 'unknown'.

### Caltech_Camera_Traps
- **Provider:** LILA BC / Caltech
- **Metadata source:** https://lilawildlife.blob.core.windows.net/lila-wildlife/caltechcameratraps/labels/caltech_camera_traps.json.zip
- **Status:** `inspected`
- **Image retrieval mechanism:** Public cloud object storage (LILA BC Azure/GCP/AWS); relative file_name in JSON maps to bucket path
- **Access restrictions:** CDLA-Permissive-1.0. Mandatory grouped splitting by camera location and seq_id.
- **Categories:** `{'mammals_and_other_labels': 22}`
- **Licence summary (top):** `{'CDLA-Permissive-1.0': 243100}`
- **Geographical coverage:** `{'global': 243100}`
- **Notes / errors / limitations:**
  - Labels use common/category names (including 'empty', 'car', etc.) rather than scientific binomials; 243100/243100 records include location/seq_id grouping metadata. Dataset covers Southwestern US, not India/Western Ghats.

### iNaturalist_2021
- **Provider:** iNaturalist / Visipedia (FGVC8 2021)
- **Metadata source:** https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.json.tar.gz
- **Status:** `inspected`
- **Image retrieval mechanism:** AWS S3 Requester Pays archives (ml-inat-competition-datasets); raw public metadata/images with per-image CC licences exist on s3://inaturalist-open-data
- **Access restrictions:** Competition S3 bucket is Requester Pays / large archives (~2.7M train, ~500k mini). Mixed per-image Creative Commons licences.
- **Categories:** `{'other_plants': 42700, 'insects': 25260, 'birds': 14860, 'other_animals': 3720, 'reptiles': 3130, 'aquatic': 2750, 'mammals': 2460, 'amphibians': 1700}`
- **Licence summary (top):** `{'http://creativecommons.org/licenses/by-nc/4.0/': 89150, 'http://creativecommons.org/licenses/by/4.0/': 5227, 'http://creativecommons.org/publicdomain/zero/1.0/': 1866, 'http://creativecommons.org/licenses/by-nc-nd/4.0/': 1591, 'http://creativecommons.org/licenses/by-nc-sa/4.0/': 1365, 'http://creativecommons.org/licenses/by-sa/4.0/': 700, 'http://creativecommons.org/licenses/by-nd/4.0/': 101}`
- **Geographical coverage:** `{'global': 99677, 'western_ghats': 532, 'india': 532, 'unknown': 323}`
- **Notes / errors / limitations:**
  - val.json contains 341 Fungi species (3,410 images) outside HACKHERE's Animal/Plant scope, plus 1 non-matching taxon; these are flagged and excluded from valid Animal/Plant species counts.

### CUB_200_2011
- **Provider:** Caltech Vision Lab / CaltechDATA
- **Metadata source:** https://data.caltech.edu/api/records/65de6-vp158
- **Status:** `partial`
- **Image retrieval mechanism:** Single archive download (~1.1 GB TGZ) from CaltechDATA; no per-image public URLs
- **Access restrictions:** Restricted to non-commercial research and educational use only. Caltech warns of overlap with ImageNet/Flickr.
- **Categories:** `{'birds': 200}`
- **Licence summary (top):** `{'non_commercial_research_education_only': 11788}`
- **Geographical coverage:** `{'unknown': 11788}`
- **Notes / errors / limitations:**
  - CaltechDATA hosts archive file(s) only (NOT downloaded): {'CUB_200_2011.tgz': 1150585339}. Per-species counts require extracting the archive; CUB-200-2011 metadata uses common names only and requires audited mapping to scientific names.

### IP102
- **Provider:** Wu et al. / GitHub (xpwu95/IP102)
- **Metadata source:** https://api.github.com/repos/xpwu95/IP102/contents
- **Status:** `partial`
- **Image retrieval mechanism:** Manual download from external archive links in repository README (no direct per-image URLs)
- **Access restrictions:** Academic research dataset; verify external mirror terms and original image copyrights.
- **Categories:** `{'insects': 102}`
- **Licence summary (top):** `{}`
- **Geographical coverage:** `{}`
- **Notes / errors / limitations:**
  - classes.txt retrieved; per-species image counts require manually downloaded IP102 archive/split files.

### PlantVillage
- **Provider:** Mohanty et al. / GitHub (spMohanty/PlantVillage-Dataset)
- **Metadata source:** https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color
- **Status:** `partial`
- **Image retrieval mechanism:** Git repository / Hugging Face / Mendeley Data mirrors (lab-captured leaf images)
- **Access restrictions:** Typically CC0 or CC BY-SA depending on mirror; strong lab-leaf domain gap vs field photos.
- **Categories:** `{'other_plants': 38}`
- **Licence summary (top):** `{}`
- **Geographical coverage:** `{}`
- **Notes / errors / limitations:**
  - Retrieved official class-condition folder names only (zero images downloaded). Per-class counts require local repo/mirror metadata; folder names include disease labels and common crop names.

### FishNet
- **Provider:** The Nature Conservancy / Fishnet.AI
- **Metadata source:** https://www.fishnet.ai/download
- **Status:** `partial`
- **Image retrieval mechanism:** Direct archive download from FishNet portal (no public unauthenticated REST species API verified)
- **Access restrictions:** CC BY-SA 4.0 (attribution + share-alike). Confirm variant (fisheries monitoring vs ICCV 2023 taxonomy).
- **Categories:** `{}`
- **Licence summary (top):** `{}`
- **Geographical coverage:** `{}`
- **Notes / errors / limitations:**
  - HEAD https://www.fishnet.ai/download returned HTTP 200 (cached check). No public JSON species-count API verified; manual metadata inspection or variant selection required before download.
