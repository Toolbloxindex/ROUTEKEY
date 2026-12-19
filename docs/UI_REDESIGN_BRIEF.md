# DRIFTGEIST v2 — Serious Geospatial Research Workbench UI Brief (for Claude Opus)

## Mandate
Redesign `/root/driftgeist/driftgeist/web/index.html`, `styles.css`, and `app.js` from the ground up into a **serious, understated, institutional-grade geospatial analysis & telemetry workbench**.

### Explicit Anti-Slop Rules (STRICTLY ENFORCED)
1. **NO AI-slop aesthetics:** Remove glowing buttons (`btn-glow`), animated neon borders, spinning radar rings, glassmorphic floating cards over the map, cyan/magenta sci-fi palettes, gradient text, and gimmicky terminology ("Tactical Geolocation Console", "2D GHOST SNAKE", "Glowing Privacy-Blur Toggle").
2. **NO decorative Unicode/emoji glyphs** (`⚡`, `⬡`, `◈`, `◎`, `▤`) — use crisp 1.5px stroke inline SVGs (14–16px) or clean uppercase typographic labels.
3. **Institutional design language:** Inspired by Mapbox Studio, Palantir Gotham, QGIS dark pro, Swiss cartography, and aerospace ground-control instruments:
   - Matte obsidian/graphite surfaces (`#0B0D10` canvas, `#111418` panels, `#171B21` elevated controls, `#1E242D` hover), crisp `1px solid #262D38` hairline borders, `2px`–`4px` tight corner radii (no bubbly `16px` pills!).
   - Typography: `Inter` for clean UI labels; `JetBrains Mono` with `font-variant-numeric: tabular-nums` for ALL coordinates, angles, probabilities, MB sizes, timings, and telemetry.
   - Restrained functional accents ONLY:
     - Primary interactive: steel blue `#3B82F6` / `#60A5FA`
     - Verified Lock / GT Match: muted instrument green `#2EA043`
     - Converging / Multi-Modal Symmetry / Privacy Active: muted amber `#D29922`
     - Out-of-Map / Error / Rejection: muted crimson `#F85149`
4. **NEVER hardcode hardware names** like `"Apple Silicon"` — display the real `system.chip` / `system.gpu` / `system.cores` returned by `GET /api/status`.

## Backend API Contract (Already Implemented in `driftgeist/server.py` — READ IT FIRST!)
Always read `/root/driftgeist/driftgeist/server.py` completely before editing `web/` so every field name matches 100%.

Key endpoints & workflows to support cleanly:
1. **`GET /api/status`**:
   - Populates header: `version`, `system.chip`, `system.cores`, `map_summary`, `storage` (`total_mb`, `budget_mb`, `usage_pct`), `cached_maps`, `compiled_shards`, `fov_presets`, `inference_modes`, `speed_estimators`, `depth_gpu_ready`, `rust_compiler_ready`.
2. **Smart Pre-Search Clue Intake (`GET /api/clues/search?q=...&driving_side=...&radius_km=...` & `POST /api/map/load`):**
   - Users should be able to localize footage **anywhere in the world** WITHOUT downloading gigabytes!
   - Provide a clear **"Geographic Scope & Clues"** section at the top of the left rail:
     - Text input: `"City, country, region, or lat, lon"` + debounced/submit lookup calling `GET /api/clues/search`.
     - **"Pick on Map"** toggle button: lets user click anywhere on the MapLibre world map to drop coordinates (`lat, lon`) directly into the clue box and show the radius circle preview!
     - **Driving Side Clue** segmented control (`Auto` | `RHT` | `LHT`) and **City Radius** slider (`1.5–15 km`).
     - **Transparent Download Footprint Preview** (from `/api/clues/search`):
       - Shows the **Local City Extract** option (`~X.X MB`, instant Overpass fetch around geocoded point) with a `"Load City"` button.
       - Shows matching **Regional / Country Shards** (from 554 Geofabrik regions) with badges for `RHT`/`LHT`, `Installed · XX MB` or `~XX MB download → ~XX MB shard`, and a `"Load / Compile Shard"` button (`POST /api/map/load` with `mode: "region_shard"`).
     - Compact **"Installed Maps & Shards"** quick-switcher (instant 0-download switching) + **Storage Meter** (`XX MB / 2048 MB`) with a `"Prune Cache"` button (`POST /api/storage/prune`).
3. **Analysis Input (`Video Geolocation` | `Blind Route Benchmark` tabs):**
   - **Video Geolocation (`POST /api/locate-video`):**
     - Drag-and-drop / click file selector (`.mp4, .mov, .webm, .mkv`).
     - **Privacy Blur (Fail-Closed)** toggle (checked by default!): explains concisely *"35×35 blur before optical flow; raw upload deleted immediately; fail-closed preview."*
     - Compact 2×2 settings grid:
       - `Inference Mode`: `Offline (Full MAP)` | `Live (Strict Causal)` | `Fixed Lag`
       - `Speed Estimator`: `Ground Plane` | `Fused (GP + Depth)` | `Metric Depth` (disable depth options gracefully if `!depth_gpu_ready`)
       - `Camera FOV`: populated from `/api/status` `fov_presets`
       - `Max Duration`: `45s / 60s / 90s / 120s / 180s / 240s`
     - Synchronized blurred video preview player (`<video id="syncedVideo">`) showing timestamp & `PRIVACY BLURRED · RAW DELETED` stamp when `privacy_blur` is true.
   - **Blind Route Benchmark (`POST /api/stress-test`):**
     - Sliders: Speed Scale Error (`0.75×–1.40×`), Yaw Noise (`0–12 °/s`), Min Turns (`2–6`), Inference Mode (`offline` / `live`), Prefer Roundabout checkbox.
     - Displays strict symmetric ground-truth scorecard (`Endpoint Err`, `Symmetric Err`, `Bi-Overlap %`, `Rank`, `Strict Pass`).
4. **Calibrated Posterior & Telemetry Diagnostics:**
   - **Honest Status Badge** (top bar + map HUD) supporting ALL v2 states:
     - `PINPOINT_LOCK` (green), `ROAD_IDENTIFIED` (blue), `REGION_IDENTIFIED` (blue), `MULTI_MODAL_SYMMETRY` (amber — explicitly informs user that multiple symmetric corridors match!), `SEARCHING` (neutral), `OUT_OF_MAP` (crimson — explicitly states trajectory does not match active region / incomplete coverage!).
   - **Calibrated Posterior Strip**: `P_25`, `P_100`, `P_1000`, `P_null`, `N_eff Modes`, `Coverage %`, `Entropy (bits)` (from `result.calibration` and `result.entropy`).
   - **Relative Odometry Canvas** (`"RELATIVE ODOMETRY (LOCAL ENU)"` — clean millimeter-grid engineering plot showing reconstructed 2D path, scale bar, speed/yaw readout, maneuver ticks).
   - **Detected Maneuvers List** + **Anonymity Cutoff Bar** (exact timestamp posterior collapses).
   - **Retrieval Metadata Strip** (when `result.retrieval_meta.used_3channel` is true, displays `"3-Channel Retrieval: N corridors searched in X ms across Y edges"`!).
5. **MapLibre GL JS v4 Viewport + Hypotheses Drawer + Strict LIVE Causality Playback:**
   - Clean dark basemap (Carto Dark Matter raster/style with graceful fallback grid), world overview zoom when no map loaded, automatic fitBounds when map/shard or candidate loads!
   - Layer toggle strip: `Particles`, `Beacon`, `Follow`, `Top-5`, `Ground Truth`, `Search Area BBox`, `Pick Pin`.
   - Collapsible right **Hypotheses Panel** showing Rank #1..#5: `Confidence %`, `Stage 3 Score`, `Heading MAE°`, `Shape RMS m`, `Coverage %`, `Est Scale`, `Street Sequence`. Clicking a candidate focuses it on the map. When `status_v2 === "MULTI_MODAL_SYMMETRY"`, highlight ALL top symmetric candidates clearly!
   - **CRITICAL CAUSALITY REQUIREMENT (Bug #4):**
     - When `result.inference_mode === "live"`, the playback scrubber MUST position the live vehicle marker and confidence readout STRICTLY from the causal `result.snapshots[i]` (`best_lat`, `best_lon`, `best_heading_deg`, `local_confidence_pct`, `spread_m`) — NEVER interpolate backwards from final retrospective `candidates[0].timed_points`!
     - When `result.inference_mode === "offline"`, replay smoothly using `timed_points` + snapshot particle collapse, with a clear label showing whether viewing live causal convergence vs final MAP reconstruction.

## Strict Scope & Verification
- Edit ONLY files inside `/root/driftgeist/driftgeist/web/` (`index.html`, `styles.css`, `app.js`). Do NOT modify backend Python files or any `/srv/lts-*` files.
- Ensure zero syntax errors in JS (`node --check /root/driftgeist/driftgeist/web/app.js` MUST pass with exit code 0!), zero missing DOM IDs between `index.html` and `app.js`, responsive layout at 1440×900 and 1280×800, and clean accessibility.
