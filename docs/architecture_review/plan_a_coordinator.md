# DRIFTGEIST Global Master Plan — Plan A (Coordinator Independent Draft)

## 1. Core Architectural Thesis
GPS-free video geolocation anywhere on Earth cannot be solved accurately by a single monolithic neural network or by brute-force OSM graph search alone. The optimal architecture is a **3-layer precision funnel**:
1. **Layer 1 (`DriftNet-VO`):** Metric visual odometry + structural road-event perception (`speed_m_s`, `yaw_rate_rad_s`, calibrated aleatoric uncertainties `sigma_v, sigma_w`, plus `p_roundabout_loop`, `p_roundabout_chicane`, `p_bridge`, `p_tunnel`, `p_stop`, `road_class`), robust to heavy `35×35` privacy blur and unknown camera FOV.
2. **Layer 2 (`GeoSeq`):** Global/continent-scale contrastive trajectory retrieval (`1D Conformer` → 128-D embedding + `FAISS IVF-PQ` index over tiled OSM Geofabrik/Planet extracts) that eliminates the manual cyan search box and retrieves the top-20 candidate `5 km × 5 km` tiles across millions of road-km in `< 20 ms`.
3. **Layer 3 (`Exact OSM Verifier`):** Our Numba-JIT Turn-Anchored Bidirectional Multi-Scale Beam Matcher running in parallel across the top retrieved tiles, fusing metric speed + structural cues (`bridge`, `roundabout_chicane`, `lanes`, `oneway`) to lock to `< 10 m` street-level accuracy and emit calibrated **per-second live pinpoints**.

## 2. Phased Roadmap, Deliverables & Go/No-Go Gates

### Phase 0.5 — Automated Multi-Video Validation Harness ("The Truth Engine") [0 CUs]
Never tune blindly on one Lisbon clip. Before model iteration, build `benchmarks/eval_suite.py`:
- **Benchmark Corpus (40–60 real driving clips across ≥ 5 cities, 3 continents — zero YouTube anti-bot issues):**
  - **KITTI Odometry (`seq 00–10`):** 11 multi-minute Karlsruhe urban/suburban drives with exact RTK-GPS ground truth.
  - **comma2k19 (streamed subset, ~25 clips):** California highway, arterial, and suburban drives with 100 Hz GPS + CAN-bus speed + IMU.
  - **nuScenes mini / BDD100K GPS-tagged clips (~15 clips):** Dense urban grids (Boston, Singapore, NYC/SF).
  - **User's Lisbon YouTube clips (clean + `35×35` blurred):** Held-out real-world dashcam validation (`lisbon_10m_to_13m.mp4`, `lisbon_12m45s_60s.mp4`, plus additional segments from the already-downloaded 360p file).
- **Stratified Difficulty Buckets:** Easy (urban grids, 4+ turns), Medium (arterials + roundabouts), Hard (viaducts, tunnels, heavy traffic stops), Extreme (`35×35` blur + `±20%` crop/FOV perturbation).
- **Automated Metrics Logged Every Run:**
  - VO: Speed MAPE (%), intra-clip scale-drift ratio (`p90/p10`), Yaw drift (`°/km`), Roundabout/Bridge/Stop F1.
  - Localizer (`6 km` box): Top-1 @ 30 m, Top-3 @ 30 m, Median Endpoint Error (m), Mean Anonymity Cutoff (s), Live Pinpoint Precision/Recall & Calibration ECE (target: when `PINPOINT LOCK` fires, `< 5%` false lock rate!).
  - Global Retriever (`GeoSeq`): `Recall@10`, `Recall@50`, end-to-end zero-hint Top-1 street accuracy.

### Phase 1 — Zero-CU Local Physics & OSM Matcher Perfection [0 CUs]
Target the two measured bottlenecks locally first:
1. **Ego-Lane Speed Stabilization (`video_vo.py`):**
   - Replace whole-lower-half flow (polluted by close palm trees/parked cars vs far viaduct railings) with strict **ego-lane ground-plane homography** (RANSAC planar road flow below vanishing point where camera height `h` is constant).
   - Optionally pair with lightweight pretrained **Depth Anything V2 Small** (Apple MPS, zero training) to normalize optical flow `v = flow * Z_road` against road-width and pitch changes.
2. **Rich Structural Event Detectors (`video_vo.py` + `osm_graph.py`):**
   - **Roundabout Chicane Detector:** Detect `-35° → +70° → -35°` straight-through roundabout wiggles within 45–110 m (currently missed on `Praça do Venturoso` and `Rotunda dos Vice-Reis`!).
   - **Bridge / Viaduct & Split-Carriageway Cues:** Parse OSM `bridge=yes`, `lanes`, `maxspeed`, and junction roundabout counts; score explicit roundabout count & bridge consistency in beam search.
3. **Dual-Anchor & Calibrated Live Pinpoint Matcher (`matcher.py`):**
   - Run top-2 cleanest turns as fallback anchors when lock is ambiguous (parallelizable on M4 cores).
   - Calibrate `PINPOINT LOCK` threshold using out-of-sample validation data (require spatially-disjoint margin: top cluster ≥ 70% AND second disjoint cluster ≤ 15%).
- **Gate 1:** ≥ 80% Top-1 on KITTI 00–10 + Lisbon clips (clean & blurred), with `< 5%` false pinpoint locks.

### Phase 2 — `DriftNet-VO` Neural Metric Odometry Training [~35–50 Colab CUs or Desktop GPU]
Eliminate classical optical-flow `v/Z` distortion permanently:
- **Inputs:** Compact stacked representations (`160×288` @ 5 Hz): dense DIS optical flow `(u, v)` + flow divergence + grayscale frame pair + epipolar yaw residual (forces physics generalization rather than memorizing local scenery!).
- **Architecture:** MobileNetV3-Small / ConvNeXt-Atto spatial encoder → 2-layer BiGRU / Temporal ConvNet (~4–6M params, ~12 MB ONNX FP16).
- **Outputs:** Metric ground speed `v_t` (`m/s`), yaw rate `ω_t` (`rad/s`), aleatoric uncertainties `(σ_v, σ_ω)` via Gaussian NLL loss, and multi-label road-structure logits `[roundabout, bridge, tunnel, stop, highway_tier]`.
- **Domain-Randomization Augmentation (Mandatory):** 50% `35×35` Gaussian blur, random focal-length/crop scaling (`0.7×–1.4×`), camera pitch/roll jitter, brightness/night simulation, variable FPS frame drops, random synthetic stops.
- **Training Split (Strict Geographic Holdout!):** Train on comma2k19 (California) + nuScenes (Boston/Singapore); validate zero-shot on **unseen cities** (KITTI Karlsruhe + Lisbon YouTube clips) so we prove genuine global transfer!
- **Deployment:** Export ONNX -> `< 1.5 s` per 3-minute clip on Apple M4 (`onnxruntime` CoreML/CPU).
- **Gate 2:** Zero-shot Speed MAPE `< 10%` on unseen cities, intra-clip scale drift `< 1.15×`, ≥ 90% Top-1 on 6 km city benchmark (clean AND `35×35` blurred).

### Phase 3 — `GeoSeq`: Global / Anywhere-on-Earth Retrieval (Eliminating the Cyan Box) [~55–80 Colab CUs]
Scale from a single 6 km box to countries, continents, and global metro networks:
1. **OSM PBF Ingestion Pipeline (`driftgeist/global_osm.py`):**
   - Replace slow live Overpass API for global indexing with offline **Geofabrik `.osm.pbf`** parsing (`osmium` / `pyosmium`), slicing road graphs into overlapping `5 km × 5 km` spatial tiles (compact `.npz` or DuckDB/SQLite tile index).
   - Progressive rollout: **Tier 1:** Portugal + Spain (~700k km) → **Tier 2:** Western Europe + US Top 50 Metros + Japan (~8M km) → **Tier 3:** Global Top 250 Metro + Major Corridors (~25M+ km).
2. **Contrastive Multi-Scale Trajectory Encoder (`GeoSeq`):**
   - Synthesize 5M–15M realistic driving trajectories directly on the OSM PBF graphs (60s, 120s, 180s windows, realistic speed profiles, stop injections, turn-radius smoothing, road-class sampling).
   - Train a **1D Conformer / ResNet-1D** (Input channels: `[ds, dtheta, sin/cos_cum_theta, p_roundabout, p_bridge, p_tunnel, road_class]`) with **InfoNCE contrastive loss + hard-negative mining** (in-batch + same-region similar avenues), outputting L2-normalized **128-D embeddings** with aggressive synthetic VO noise (`±15%` speed scale/drift, `±12%` yaw FOV scale, missed turns).
   - **Key Twist — Turn-Aligned Multi-Window Indexing:** Anchor index embeddings at **major turns / roundabouts** (matching our Turn-Anchored beam search!) so query clips don't have to start at the exact same second as indexed windows!
3. **Compressed Vector Index + Parallel Exact Verification:**
   - **FAISS `IVF16384,PQ32`** (10M 128-D vectors ≈ `~350 MB` RAM/disk, `< 15 ms` query on CPU!).
   - Query clip → extract `DriftNet-VO` trajectory → embed 3–5 turn-anchored windows → FAISS votes across geographic tiles → load top-10 candidate `5 km × 5 km` tiles → run our exact **Numba Turn-Anchored Beam Matcher** in parallel across the top-10 tiles (`~1.5–2.5 s` on M4!) → pick global winner & calibrate global confidence!
- **Gate 3:** Zero-hint country-wide Portugal benchmark (`~200k km` roads): `Recall@20 ≥ 90%`, end-to-end exact street-level `Top-1 ≥ 80%`, total latency `< 5 s` on local machine.

### Phase 4 — Product Polish, Live Streaming & Self-Iterating Loop [0 CUs]
- **UI Upgrade:** Default to **Global / Regional Auto-Discover Mode** (no manual cyan box needed, with instant city-override option), interactive multi-region retrieval heatmap showing the top-10 candidate cities collapsing to 1 exact street, and calibrated live per-second pinpoint beacon.
- **Automated Iteration Loop:** Scripted overnight evaluation loop (`python -m benchmarks.iterate`) that runs the 50-clip multi-continent suite after every change, diffs failure modes automatically (VO speed error vs VO yaw error vs retrieval miss vs beam pruning drop), and logs regressions before shipping.

## 3. Resource & Compute Budget (UPDATED: 2,000 Monthly Colab CUs!)
- **Mac M4 (current):** Runs Phase 0.5, Phase 1, all real-time inference, FAISS queries (`< 25 ms`), and Numba beam verification (`1–2 s`).
- **Google Colab (~2,000 CUs ≈ ~150–180 A100 hours or ~400+ L4 hours!):**
  - **Phase 2 (`DriftNet-VO` Frontier Metric VO):** ~250–350 CUs — train across multiple real driving corpora (comma2k19 + KITTI + nuScenes + Argoverse 2 / BDD100K) with metric depth distillation, multi-FOV/blur randomization, and full ablation sweeps.
  - **Phase 3 (`GeoSeq` Planet-Scale Global Retrieval):** ~600–900 CUs — parse full OSM Planet / Geofabrik continents (Europe + North America + East Asia + South America + Oceania), synthesize 100M+ turn-anchored driving trajectories, train a deep multi-scale contrastive Conformer with iterative hard-negative mining, and build a sharded global FAISS IVF-PQ index (`~2–4 GB` compressed).
  - **Phase 4 (Automated 200+ Video Benchmark & Hard-Case Iteration Sweeps):** ~150–250 CUs — run full end-to-end validation sweeps across hundreds of held-out global videos (clean, `35×35` blurred, night, highway, urban) on Colab GPUs without touching Mac storage.
  - **Reserve Buffer:** ~500+ CUs unspent for iteration cycles and fine-tuning on failure modes discovered by the Truth Engine!
- **Remote Desktop GPU (once connected via SSH/Tailscale):** Offloads local OSM PBF caching, fast prototyping, and continuous validation without burning Colab CUs.
