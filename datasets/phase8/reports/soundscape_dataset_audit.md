# Stage 8A — Western Ghats Soundscape Dataset Audit (Phase A)

- **Audio Directory:** `datasets/audio/soundscape_data/`
- **Status:** **`READY FOR PHASE B (WITH DOCUMENTED ANNOTATION FILTERS)`**
- **Source & Provenance:** Ramesh et al. (Project Dhvani / K. Lisa Yang Center for Conservation Bioacoustics, Cornell / IISER Tirupati) — *A collection of fully-annotated soundscape recordings from the Western Ghats in India* (parts featured in BirdCLEF 2024).
- **Location:** Kodaikanal (Palani Hills) & Valparai (Anamalai Hills), Tamil Nadu, Western Ghats, India (approx. `Lat 10.3, Lon 77.2`; `2018-11-28` to `2021-01-14`).

## 1. Audio Inventory & Technical Audit
| Metric | Verified Value |
| :--- | :--- |
| **Total Audio Files on Disk** | **1,115** `.flac` files (`8.84 GB`) |
| **Unreadable / Corrupt Files** | **0** (`1,115 / 1,115` readable via `soundfile`) |
| **Sample Rate & Channels** | **32,000 Hz**, **Mono (`1` channel)** (`1,115 / 1,115`) |
| **Total Audio Duration** | **79.07 hours** (`min=240.0 s`, `median=240.0 s`, `max=299.99 s`) |
| **Filename Schema** | `1,115 / 1,115` match `WGH_<recording_id>_<site_code>_<YYYYMMDD>_<HHMMSS>.flac` |
| **Unique Site Codes** | **45** (`001`–`045`) |
| **Exact SHA-256 Duplicates** | **0** (`1,115` unique SHA-256 hashes) |

## 2. Annotation & Species Audit
| Metric | Verified Value |
| :--- | :--- |
| **Metadata Files Present** | `annotation.csv`, `species.csv`, `recording_location.txt`, `description.pdf` (all 4 verified) |
| **Total Annotations (`annotation.csv`)** | **30,324** time-frequency bounding boxes (`Start Time (s)`, `End Time (s)`, `Low/High Freq (Hz)`) |
| **Annotated Recordings** | **1,115 / 1,115** (`0` unannotated recordings, `0` missing audio files) |
| **Species in `species.csv`** | **116** bird species (`116 / 116` have annotations) |
| **Unmapped Species Codes** | **`["????"]`** (must be excluded in Phase B) |
| **Invalid / Zero-Duration Timestamps** | **761** rows where `End Time (s) <= Start Time (s)` (must be rejected in Phase B) |
| **Annotation Duration (`end - start`)** | `min=0.0 s`, `median=0.6 s`, `max=12.0 s` |
| **Overlapping Calls** | **238** files with overlapping annotations; **197** files with **1,449** cross-species overlapping pairs |
| **Species Recording Support** | **54** species with `>= 5` recordings (`49` with `>= 10`), **62** species with `< 5` recordings |

See [soundscape_species_distribution.csv](soundscape_species_distribution.csv) for all 116 species counts.

## 3. Phase B–F Design Implications (Awaiting Approval)
1. **Multilabel Windowing:** Because median call duration is `0.6 s` and `197` files contain `1,449` cross-species overlaps inside 3–5 s windows, Phase B should extract fixed windows (or call-centered windows) with **multilabel targets** rather than forcing single-label assumptions.
2. **Quality Filtering:** Reject the `761` zero-duration rows (`end <= start`) and `"????"` unmapped labels during Phase B segmentation.
3. **Leakage-Safe Splitting:** Group strictly by **recording filename** AND **site code (`001`–`045`)** where possible, excluding the `62` rare (`< 5` recordings) species from quantitative 3-way evaluation.
