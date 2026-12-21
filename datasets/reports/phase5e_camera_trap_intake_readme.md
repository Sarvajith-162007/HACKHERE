# Phase 5E — Wildlife Insights Camera-Trap Data Intake Guide

> **Policy Reminder:** Do **NOT** bypass authentication. Do **NOT** upload `CDLA-Permissive-1.0`, `CC-BY-NC`, `CC-BY-ND`, copyrighted, or unclear-licence projects. Only **`CC0`**, **`CC-BY`**, and **`CC-BY-SA`** camera-trap projects are eligible for ingestion.

## 1. Intake Directory
Place manually exported Wildlife Insights data packages inside:

`datasets/phase5e/camera_trap/incoming/`

(Each exported project should live in its own subfolder, e.g., `incoming/<project_id_or_slug>/`.)

## 2. How to Obtain an Approved Package Legally
1. Register or log in to a free account at `https://app.wildlifeinsights.org/`.
2. Open **Explore Data**.
3. Filter by **Country = India** (priority: Western Ghats / Nilgiris / Karnataka / Kerala / Tamil Nadu).
4. Inspect **each project's licence individually** — public visibility or account registration is **NOT** proof of commercial reuse rights!
5. Export **only** projects whose declared licence for **both images and metadata** is strictly **`CC0`**, **`CC-BY 4.0`**, or **`CC-BY-SA 4.0`**.
6. Exclude any project marked `CC-BY-NC`, `CC-BY-ND`, `All Rights Reserved`, or `unclear`.

## 3. Required Files & Metadata Per Exported Project
Preserve original exported files without renaming:
- `projects.csv` — project ID, title, objectives, methodology, **licence fields**, citation / ARK link
- `cameras.csv` — camera make/model/ID
- `deployments.csv` — deployment IDs, coordinates (check whether endangered-species locations are fuzzed!), start/end dates, habitat notes
- `images.csv` and/or `sequences.csv` — image IDs, URLs/filenames, **timestamps**, **species labels**, counts, **bounding boxes**, **empty/blank flags**, quality flags
- Downloaded raw image files (only if permitted by project licence; no video files)
- `README` or screenshot/copy of the project licence page verifying commercial reuse permission

## 4. Validation Checklist Before Any Future Ingestion
- [ ] Licence verified as **`CC0`**, **`CC-BY`**, or **`CC-BY-SA`** (both images & metadata)
- [ ] Attribution/citation string recorded from `projects.csv`
- [ ] No endangered-species unmasked coordinates accidentally exposed
- [ ] Geographic labels preserved separately (India vs non-India)
- [ ] SHA-256 checksums computed and checked against Phase 1–5D assets
- [ ] Original camera/deployment/sequence IDs preserved for leak-free grouped splitting
- [ ] Empty/blank frames and night/IR frames tagged separately rather than silently dropped
