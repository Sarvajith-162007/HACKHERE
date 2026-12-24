# Phase 3E – Ethical Field-Recording Protocol (9 Uncovered Animal Species)

> **Core ethical rule:** Never capture, restrain, net, dig out, corner, chase, poke, provoke, or handle any wildlife to elicit sound. Never use artificial playback. Only passive, non-invasive, authorized field recording is permitted.

## 1. Equipment Baseline

- **Airborne recordings (coastal/terrestrial):** Portable digital recorder capable of uncompressed `WAV` (`48 kHz`, `24-bit` preferred; minimum `44.1 kHz`, `16-bit`), directional shotgun or cardioid condenser microphone, furry windjammer/blimp, shock mount, lightweight tripod, headphones for live monitoring, and camera/phone for simultaneous identification evidence.
- **Underwater recordings (aquatic fish):** Calibrated hydrophone (`20 Hz – 20 kHz` flat response minimum) connected to a low-noise digital `WAV` recorder, paired with clear-water visual confirmation (surface video or stationary underwater camera).
- **Substrate vibration (specialist only):** Contact microphone/piezo or geophone (and laser vibrometer for lycaenid larvae) used only under specialist bioacoustics guidance.
- **Keep original uncompressed WAV files intact**; MP3 conversion (`128 kbps`, `44.1 kHz`) happens only during validated ingest via the existing VLC workflow.

## 2. Species-Specific Protocols (Feasible / Opportunistic Species)

### A. *Ocypode ceratophthalmus* (Horned Ghost Crab) — **Best Field Candidate**
- **Habitat:** Upper intertidal sandy beaches (Indian coastline / coastal Karnataka, Kerala, Goa, Tamil Nadu).
- **Timing & conditions:** Dusk through night during low tide, light wind (`< 10 km/h`), minimal human foot traffic.
- **Distance:** Place tripod-mounted mic `0.5 – 1.5 m` from an active burrow entrance; observer stands `>= 3 m` back and stays still (no bright white beam/flash; use dim red light only if needed).
- **Target acoustic events:** Percussive sand **rapping trains** (`< 4 kHz`) and **stridulation/rasping** during natural burrow-defense or neighbor interactions.
- **Duration:** `2 – 5 minutes` continuous per burrow session (allows quiet gaps + complete rap trains).
- **Independence:** Separate burrows at least `10 m` apart or different tidal nights = independent observations.
- **Background noise notes:** Record distance to surf line; log wave noise, wind, vehicles, and neighboring crabs.
- **ID verification:** Confirm horn-like eyestalk extensions in a red-light/dusk photograph alongside the recording.

### B. *Oreochromis niloticus* (Nile Tilapia) — **Feasible with Hydrophone**
- **Habitat:** Clear, calm freshwater ponds, reservoirs, or slow backwaters with known free-swimming populations (obtain landowner/water-body permission).
- **Timing & conditions:** Daylight hours (when territorial sound production occurs), calm surface (no rain or heavy wind), zero nearby boat traffic.
- **Distance:** Suspend hydrophone statically `0.5 – 2.0 m` from an observed nesting/territorial fish without disturbing the substrate or entering the nesting zone.
- **Target acoustic events:** Low-frequency pulsed territorial grunts/drumming accompanying visual fin/girdle displays (note: *O. niloticus* does not typically call during courtship).
- **Duration:** `5 – 10 minutes` per stationary observation.
- **Independence:** Distinct ponds/bays or distinct observed individuals on separate days.
- **ID verification:** Synchronized video showing the calling fish displaying next to the hydrophone. If another fish species is in view and sound origin is ambiguous, mark `unverified`.

### C. *Varanus bengalensis* (Bengal Monitor) — **Opportunistic Passive Only**
- **Habitat:** Forest edges, agricultural bunds, scrubland, rocky outcrops (protected-area permits required where applicable; legally protected under India's Wildlife Protection Act).
- **Strict safety/ethics rule:** **NEVER** corner, approach closely, chase, or provoke a hiss. Record **only** if an animal naturally vocalizes/hisses during an unprovoked encounter (e.g., natural interaction with another animal) while you are already at a safe distance (`>= 3 – 5 m`).
- **Duration:** `30 – 120 seconds` (do not linger if the animal shows stress).
- **Background noise notes:** Clearly distinguish breathy hiss from wind, leaf rustling, and observer footsteps.

### D. *Etroplus suratensis* (Pearlspot), *Neptis hylas* (Common Sailor), *Jamides celeno* (Common Caerulean) — **Specialist Consultation Required**
- ***Etroplus suratensis*:** Acoustic repertoire is sparsely documented; consult ichthyology/bioacoustics researchers before deploying hydrophones in clear brackish estuaries. Do not label ambient estuary noise as *E. suratensis*.
- ***Neptis hylas*:** Only historical notes of rare perched foreleg clicking exist. Attempt only with close-range low-noise mic (`10 – 20 cm` while perched naturally, zero touching) paired with synchronized macro video in windless conditions.
- ***Jamides celeno*:** No airborne adult vocalization; larval/pupal myrmecophilous vibration studies require specialized contact/vibrometry gear and entomologist supervision without disturbing host plants or ant nests.

### E. *Calotes versicolor*, *Calotes calotes*, *Leptosia nina* — **Not Recommended for Active Field Audio Collection**
- Routine field audio collection is **not biologically practical** for these three species (agamids lack vocal cords; *Leptosia nina* has no documented acoustic signaling). Do **not** induce distress sounds or record leaf rustling/ambient wind as species audio. Rely on verified visual/ecological modalities for these species unless an authorized specialist contributes an unprovoked verified recording.

## 3. Recording Multiple Independent Observations

1. Each independent observation gets a **unique `recording_id`** (e.g., `FIELD_OC_20261221_001`).
2. Never count multiple trimmed segments from one continuous recording as independent recordings.
3. Log exact `observation_date`, `recording_start_time_local`, `timezone`, GPS (or protected-area safe coarse location), habitat, distance, and whether the target animal was **directly visually observed** during the sound event.
4. Immediately record a short **voice slate** *in a separate memo file* (never inside the target audio clip) noting site, species, distance, weather, and permission reference.
5. If species identity is uncertain at any point, set `identification_confidence = low` and `validation_status = unverified` — **never force a species label**.
