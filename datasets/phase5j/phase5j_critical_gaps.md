# Phase 5J — Critical Data Gaps

1. **BLOCKED — Zero India / Western Ghats raw camera-trap image binaries:**
   - `Poomale` (`2006208`, `CC0`) contains `1,650` metadata rows but **`0` JPEG binaries**.
   - `Wildlife Insights` public API returns `HTTP 401`; `LILA` sets use `CDLA-Permissive-1.0` (held); `WII Rajaji` is `CC-BY-NC 4.0` (rejected).
2. **HIGH — Single-camera & European domain shift in Phase 5H (`WildINTEL`):**
   - All `100` verified camera-trap JPEGs come from **1 deployment (`r0001-dona_0006`)** in **Spain** — zero Indian species overlap and severe camera-background leakage if split naively.
3. **HIGH — 9 / 18 animal species have 0 legally usable audio recordings:**
   - Uncovered: *Jamides celeno*, *Leptosia nina*, *Neptis hylas*, *Oreochromis niloticus*, *Ocypode ceratophthalmus*, *Etroplus suratensis*, *Calotes versicolor*, *Calotes calotes*, *Varanus bengalensis*.
   - *Important:* absence of public recordings does **not** prove acoustic silence (see Phase 3E feasibility assessment).
4. **MEDIUM — Only `3` environmental background audio recordings** (`0` Western Ghats field submissions yet).
5. **MEDIUM — Unavailable commercial-usable conservation status (`0/22` IUCN rows):** API token & non-commercial terms exclude IUCN Red List.
6. **MEDIUM — `5` Dryad `CC0` Western Ghats datasets blocked (`HTTP 401` on API v2).**
7. **LOW/MEDIUM — Missing sensor/water-quality metadata:** no water pH/DO/turbidity rasters, no camera model/EXIF in WildINTEL, only `2` AOI polygons of ESA WorldCover 10m clipped.
8. **NOTE — Phase 5I not present:** no Phase 5I folder, manifest, or report exists in workspace.
