# Stage 3 — Quality-Gated Novelty Discovery & Ecological Correlation Report

- **Generated (UTC):** `2026-12-23T04:32:57+00:00`
- **Constraint:** No labelled unknown-species ground truth exists; flagged candidates are for expert review, never automated species-discovery claims.

## Modality Summary (Held-Out Test)

| Modality | Dim | Known | Uncertain Known | Poor Quality | Potentially Unfamiliar | False Unfamiliar Rate | HDBSCAN Clusters (Noise) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| visual_animals | 384 | 454 | 49 | 3 | 14 | 0.0269 | 13 (123 noise) |
| visual_plants | 384 | 106 | 9 | 0 | 3 | 0.0254 | 4 (5 noise) |
| audio_birdnet_v3 | 1280 | 0 | 14 | 0 | 0 | 0.0000 | 2 (0 noise) |
