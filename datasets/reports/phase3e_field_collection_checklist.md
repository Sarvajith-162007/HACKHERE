# Phase 3E – Field Collection & Licensing Checklist

## Before Going to the Field
- [ ] Written permission obtained for private property or protected area / forest reserve.
- [ ] Confirmed compliance with India's Wildlife (Protection) Act, 1972 (no protected-species disturbance, handling, or capture).
- [ ] Recorder configured to uncompressed `WAV` (`48 kHz / 24-bit` preferred; `44.1 kHz / 16-bit` minimum).
- [ ] Wind protection, shock mount, tripod (and calibrated hydrophone if targeting *O. niloticus*) tested.
- [ ] Spare batteries, formatted SD cards, and accurate local date/time clock verified.
- [ ] Contributor/observer has agreed in writing to an approved open licence (`CC0`, `CC-BY 4.0`, or `CC-BY-SA 4.0`) before dataset ingestion.

## During Recording
- [ ] Target animal is **NOT** captured, restrained, chased, cornered, touched, fed, or provoked.
- [ ] **NO** artificial playback used.
- [ ] Target animal directly observed (photo or synchronized video captured for species verification).
- [ ] Distance stays non-invasive (`0.5–1.5 m` burrow mic for ghost crab with observer `>= 3 m` back; `>= 3–5 m` for Bengal monitor).
- [ ] Background noise (surf, wind, traffic, other species, observer movement) logged accurately.
- [ ] Voice slate recorded separately (do not talk over target sound).

## After Recording (Before Ingestion)
- [ ] Original `WAV` file copied unchanged into `datasets/audio/field_recordings/<category>/<Genus_species>/`.
- [ ] One complete row entered in a working copy of `phase3e_recording_metadata_template.csv` — zero invented fields.
- [ ] `rights_holder`, `licence_permitted` (`CC0`/`CC-BY`/`CC-BY-SA`), `permission_confirmed = yes`, and `attribution_text` verified.
- [ ] Uncertain identifications explicitly marked `validation_status = unverified` (excluded from species-labeled training/eval sets).
- [ ] Audio validated (format + duration + SHA-256) and separate MP3 (`128 kbps`, `44.1 kHz`) generated via existing VLC workflow into `datasets/audio/mp3/<category>/<Genus_species>/`.
- [ ] Confirm original `WAV` SHA-256 hash matches post-conversion.
