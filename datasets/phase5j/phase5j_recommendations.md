# Phase 5J — Data Acquisition & Evaluation-Preparation Recommendations

> Purely data-centric recommendations. **No AI models selected or recommended.**

1. **Before creating any splits (Phase 6 preparation):**
   - Enforce **group-aware splitting** by `(dataset_source, occurrence_or_observation_id)` and check `author` / `date` / coarse location leakage on Phase 3 images.
   - Audit the `3` cross-species dHash ≤ 4 pairs manually before trusting labels.
   - Keep **`COL_P3D_ANIMAL_AUDIO_MP3` linked 1:1 to `COL_P3_P3C_ANIMAL_AUDIO_ORIG`** so originals and MP3 derivatives never straddle splits.
   - Keep **`WildINTEL` (`Spain`) strictly separated** from India/WG datasets; group strictly by `eventID` and reserve for cross-camera/workflow validation only.
2. **Highest-value targeted data additions (only if approved):**
   - Resolve **real raw Indian/WG camera-trap binaries** (e.g., direct researcher share of `Poomale` JPEGs, or explicit policy decision on `CDLA-Permissive-1.0` for `LILA`).
   - Acquire **`CT5G_ZENODO_BORNEO_6627707` metadata XLSX (`68.86 MB`)** to assess tropical-rainforest camera-trap diversity before deciding on the `4.06 GB` ZIP.
   - Acquire **`CT5G_FIGSHARE_TRAIT_32737458` (`27.41 MB`)** if insect camera-trap imagery is prioritized.
   - Collect authorised Western Ghats field recordings for Phase 3E Tier 1/2 species (*Ocypode ceratophthalmus*, *Oreochromis niloticus*, opportunistic *Varanus bengalensis*) plus local environmental background audio.
   - Download remaining ESA WorldCover 10m tiles covering Anamalai/Kodagu/Coorg if Poomale coordinates (coarse) or field sites expand.
   - Resolve the `2` documented `order` taxonomy conflicts (*Cichliformes* vs *Perciformes*) explicitly via a documented authoritative reference.
