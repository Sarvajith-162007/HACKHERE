# Dataset Guide — HACKHERE (Phase 1)

## Supported Dataset Sources

| Canonical Name | Kingdom | Categories | Metadata Format | Licence Summary | Key Restrictions |
|---|---|---|---|---|---|
| `iNaturalist_2021` | Both | All animal & plant categories | COCO-style JSON (`train.json`, `val.json`) | Mixed per-image CC licences (CC0, CC-BY, CC-BY-NC, etc.) | Very large archives (~2.7M train; ~500k mini). Inspect metadata JSON first; verify per-image licence. |
| `IP102` | Animals | `insects` | `classes.txt` + split `.txt` or CSV | Academic research; verify mirrors | Manual download via repository links; scientific names require audited mapping. |
| `CUB_200_2011` | Animals | `birds` | `images.txt`, `classes.txt`, `image_class_labels.txt` | Non-commercial research & educational use only | Overlaps with ImageNet/Flickr (leakage risk); metadata has common names only. |
| `FishNet` | Animals | `aquatic` | CSV/JSON annotations | CC BY-SA 4.0 (attribution + share-alike) | Confirm variant (ICCV 2023 taxonomy vs Fishnet.AI fisheries imagery). |
| `Caltech_Camera_Traps` | Animals | `mammals`, `birds`, `reptiles`, `other_animals` | LILA COCO-style JSON | CDLA-Permissive-1.0 | Must group splits by `location` / `seq_id`; many empty/nocturnal frames. |
| `PlantNet_300K_v2` | Plants | All plant categories | `plantnet300K_metadata.csv` + `species_metadata.csv` | Per-image CC (`cc-by-sa`, `cc-by-nc`, `cc-by-nc-sa`) | Respect author attribution and non-commercial tags; group by `PN_observation_id`. |
| `PlantVillage` | Plants | `herbs`, `shrubs`, `trees`, `other_plants` | Folder hierarchy (`Crop___Condition`) or CSV | Typically CC0 or CC BY-SA (verify mirror) | Lab single-leaf domain gap; disease labels preserved; requires scientific-name mapping. |
| `GBIF` | Both | All animal & plant categories | Darwin Core Archive CSV/TSV or API JSON | CC0, CC BY, or CC BY-NC per record/dataset | Aggregator only (external publisher URLs may break); cite minted download DOI. |

## Selecting Species & Setting Per-Species Image Limits

Edit `configs/animal_config.yaml` or `configs/plant_config.yaml` — no Python code edits required:

```yaml
selections:
  - enabled: false  # Set to true only after inspecting metadata and approving downloads
    dataset_name: iNaturalist_2021
    kingdom: animals
    category: birds
    metadata_path: "datasets/raw_metadata/inat2021/val.json"
    require_licence_in: ["CC0", "CC-BY"]  # Optional licence filter
    species:
      - scientific_name: "Pavo cristatus"
        common_name: "Indian Peafowl"
        max_images: 500
      - scientific_name: "Corvus splendens"
        common_name: "House Crow"
        max_images: 200
```

- `max_images`: Caps the number of images selected per species (deterministic random sample when more exist).
- `hard_max_images_per_species` in `configs/dataset_config.yaml`: Safety ceiling (default `5000`) preventing accidental massive pulls.

## Folder Organization

```text
datasets/
├── animals/
│   └── birds/
│       └── pavo_cristatus/
│           ├── image_000001.jpg
│           └── image_000002.jpg
└── plants/
    └── flowers/
        └── hibiscus_rosa_sinensis/
            ├── image_000001.jpg
            └── image_000002.jpg
```

## Leakage Prevention

`src/preprocessing/dataset_splitter.py` keeps related images together using the first available group key in priority order:

1. `collection_or_recording_id` (e.g., camera-trap `loc:X|seq:Y`, `PN_observation_id`)
2. `location_id`
3. `original_observation_id`
4. `dataset_source` (coarse fallback)

Species below `min_images_per_species_for_split` (default `10`) or `min_train_images_per_species` (default `7`) are reported in `SplitReport.insufficient_species` rather than silently removed.
