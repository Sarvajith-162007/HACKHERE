# Field Recordings Drop-In Directory (Phase 3E)

Place **genuine, ethically recorded, rights-holder-authorized** original field recordings here — **no synthetic audio, no placeholder files, no playback-provoked or restrained-animal recordings**.

Expected layout before running ingestion:

```text
datasets/audio/field_recordings/
├── insects/<Genus_species>/<recording_id>.wav
├── aquatic/<Genus_species>/<recording_id>.wav
└── reptiles/<Genus_species>/<recording_id>.wav
```

Fill one row per recording in `datasets/metadata/phase3e_recording_metadata_template.csv` (or a working copy). Only recordings with explicit `CC0`, `CC-BY`, or `CC-BY-SA` permission from the rights holder may enter the approved reusable dataset.
