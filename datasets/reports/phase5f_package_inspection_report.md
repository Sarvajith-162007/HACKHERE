# Phase 5F — Poomale Camera-Trap Package Inspection Report

- **Archive:** `datasets/phase5e/camera_trap/incoming/poomale_export.zip` (`624,959` bytes, SHA-256: `98e34ad83b074ccf72daf9b2edb88b3cf47fee7bc8e468d456f462eb37accfdb`)
- **Safety audit:** `PASS` (`0` path traversal, `0` symlinks, `0` executables, `0` videos, `0` corrupt members)
- **Single project confirmed:** **`2006208` — `Poomale`** (`Kolipaka Wildlife Consulting`, `country_code=IND`, `embargo=0`)
- **Licence verified:** `metadata_license = CC0`, `image_license = CC0`; **`1,650 / 1,650`** individual rows in `images.csv` declare **`license = CC0`**
- **Archive contents:** **`4` CSVs + `3` PDFs (`1,284,841` bytes uncompressed)** — **`0` embedded JPEG/PNG image binaries!**

## Critical Finding: Metadata-Only Export
- `poomale_export.zip` contains metadata and documentation **only** (`projects.csv`, `cameras.csv`, `deployments.csv`, `images.csv`, plus 3 Wildlife Insights PDFs).
- **`1,642 / 1,650` rows** point to `https://app.wildlifeinsights.org/download/2038107/project/2006208/data-files/<uuid>`.
- Live probe of a sample link returned **`HTTP 200 text/html; charset=utf-8`** (`Public Image | Wildlife Insights` Next.js web app shell, **NOT** a direct `image/jpeg` file!).
- **`8 / 1,650` rows** (`IMGGHUNTERS_0032 (20–27).JPG`, `Human-Hunter`) have **empty `location` URLs and empty `image_id`s** → placed in `phase5f_excluded_records.csv`.

## Next Step to Obtain Actual JPEG Binaries
- Check your Wildlife Insights download notification/portal for the **image binaries** package (if Wildlife Insights provides bulk/project image download separately from metadata CSVs), OR confirm whether images are only accessible individually via browser. Do **NOT** bypass authentication or scrape the Next.js SPA.
- Meanwhile, all **`4` CSVs + `3` PDFs** are safely extracted to `datasets/phase5f/camera_trap/metadata/poomale_2006208/`.
