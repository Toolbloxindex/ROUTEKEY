# DRIFTGEIST Master Engineering Plan (Independent Architecture B)
**Target:** Near-Perfect, Zero-Sign / Zero-Landmark, Privacy-Blur-Resilient Video Geolocation Anywhere on Earth  
**Author Role:** Principal AI / Robotics / Geospatial Architect  
**Status:** Independent First-Principles Blueprint (Grounded in Phase 0 Codebase Audit)

---

## 0. Executive Architectural Thesis & Information-Theoretic Grounding

DRIFTGEIST’s core problem is **not** a generic deep-learning problem; it is an **information-theoretic inverse problem over a directed geometric graph under noisy monocular observations**. Every architectural decision in this plan follows from one hard mathematical constraint:

### The 32.8-Bit Planet-Scale Entropy Budget
- Planet Earth’s mapped drivable OSM network is roughly **65–80 million km** (~150M junction nodes, ~300M directed edges).
- Uniquely specifying a single directed 20 m road pose anywhere on Earth requires:
  $$H_{\text{Earth}} = \log_2\!\left(\frac{7.5 \times 10^7\text{ km} \times 2}{0.02\text{ km}}\right) \approx \mathbf{32.8\text{ bits}}$$
  *(By comparison: a single country like Portugal requires ~24 bits; a 6 km city box like Lisbon requires ~17 bits.)*
- **Information yield per observed driving feature:**
  - Generic $90^\circ$ turn (L/R): ~1.0–1.5 bits.
  - Non-orthogonal turn ($\theta \pm 6^\circ$): ~3.5–4.5 bits.
  - Inter-turn distance with **$\pm 10\%$ metric error**: ~3.0–3.5 bits (vs only **~1.0 bit** under Phase 0’s $2\times$ optical-flow speed swings!).
  - Single roundabout traversal (entry/exit deflection + radius + CCW/CW spin): ~6–9 bits (plus 1 global bit for RHT vs LHT driving side).
- **Fundamental Implication #1 (Why Speed Stability Is Leverage #1):** Closing the intra-clip speed-scale swing from Phase 0’s **$2.4\times$** down to **$< 1.25\times$** (and global metric error to $< 12\%$) multiplies geometric entropy per turn by **2.5–3×**. That shrinks the minimum clip length needed for **planet-scale uniqueness** from ~15 irregular turns (10+ minutes) down to **6–8 irregular turns or 2–3 roundabouts (2–3 minutes)**.
- **Fundamental Implication #2 (Why Exhaustive Single-Turn Anchoring Dies Above Metro Scale):** A single turn carries only 2–4 bits (~100M+ matches globally). Planet-scale localization *requires* a **3-Stage Funnel**:
  1. **Stage 1 Global Coarse Retrieval (< 150 ms across 75M km)** using three complementary low-memory indices (~7 GB total for the entire planet) to narrow 4.8M road-bearing H3 tiles down to Top-300 candidate tiles.
  2. **Stage 2 Parallel Bidirectional Topological Verification (< 1 s)** over those Top-300 tiles using precompiled binary graph tiles (eliminating Overpass forever).
  3. **Stage 3 Continuous MAP Alignment & Calibrated Uncertainty (< 300 ms)** over Top-25 corridors, enforcing smooth metric scale, rejecting out-of-map videos, and detecting genuine grid symmetries.

---

## 1. Forensic Critique of Phase 0 Codebase

Inspecting `video_vo.py`, `osm_graph.py`, `matcher.py`, and `server.py` reveals the **exact structural bugs** behind Phase 0’s bottlenecks (`75%` synthetic Top-1; Lisbon real clip `#1` at `41.3%` vs `#2` `Alameda dos Oceanos` at `38.5%`):

| Module & Exact Code Location | Root Cause Observed in Code | Operational Impact |
| :--- | :--- | :--- |
| **`video_vo.py:400–425, 750–751, 808–829`** | `_solve_vertical_road_huber_irls` fits linear $v \propto y_n$ assuming constant depth $Z$ and zero camera pitch $\alpha=0$, whereas true ground-plane flow is **quadratic** $v \propto (y_n - y_{\text{FOE}})(y_n - y_{\text{horizon}})$. Worse, `speed_pair` mixes horizontal roadside flow (`exp_x` on `[0.15H, 0.76H]`, which scales inversely with road width $W(t)$!) and then overwrites 75% of speed with `trans_flow_pair * (10.5 / med_tf)` normalized to a fixed `10.5 m/s`! | Causes the exact **$2.4\times$ speed inversion** measured in Lisbon (`5.7 m/s` on fast open viaduct where asphalt is textureless and sides are far; `13.5 m/s` on slower narrow palm-tree street where trunks are 4 m away). |
| **`video_vo.py:33–38, 667, 776–794`** | `fov_preset="auto"` hardcodes `hfov_deg = 82.0` with zero radial distortion ($k_1=0$), and feeds that hardcoded `K_mat` into `cv2.findEssentialMat`. `dyaw_e = atan2(R[0,2], R[2,2])` assumes zero camera pitch/roll. | Essential-matrix yaw is depth-independent, **NOT focal-length-independent**. A $120^\circ$ wide dashcam run under `auto=82°` suffers ~35–55% systematic yaw scaling error; pitched/rolled dashcams leak roll/pitch into yaw. |
| **`video_vo.py:534–605, 496–531`** | Roundabout detector requires continuous *same-sign* turning $> 105^\circ$; tunnel detector checks `upper_luma < 0.45 * p85` and disables itself if `baseline < 30`. | Misses **all straight-through roundabout chicanes** (`-35° / +70° / -35°`, the exact failure in Lisbon!) and 1st-exit turns; false-positives on highway cloverleaf loops; tunnel detector is completely blind at night and false-positives under tree canopies. |
| **`video_vo.py:304–308`** | Resizes frame to `480px` wide *first*, then applies `35x35` Gaussian blur ($\sigma \approx 5.6\text{ px}$, equivalent to `~140x140` on 1080p). | Good adversarial blur stress, but resolution-dependent. Also destroys high-frequency corners, disqualifying naive keypoint SLAM (ORB-SLAM3 / unadapted DPVO). |
| **`matcher.py:1478–1531, 345–462`** | Single-anchor dependence (`Turn #1`) + `_enumerate_turn_anchors_numba` checks only single-node transitions `e_in -> e_out`. | If Turn #1 is a lane-change glitch OR occurs at a dual-carriageway intersection (mapped in OSM as two $45^\circ$ transitions separated by a 12 m link edge), **the true route is dropped at step 0** — major cause of the 25% synthetic/real misses. |
| **`matcher.py:466–623, 1022–1143`** | Both `_score_pre_anchor_numba` and `_trace_backward_leg` use a **greedy 1-best walk** backward from `k_anchor` to `t=0`. | Whenever the pre-anchor approach traverses a roundabout or a multi-branch fork, greedy backtracking picks the wrong incoming edge and permanently corrupts the pre-anchor score. |
| **`matcher.py:730–744, 846–867, 981–984, 1394, 1889–1894`** | (1) Scale branches drift across `[0.55x, 2.35x]` (4.3× range!) and `_procrustes_shape_score` allows `opt_scale in [0.45, 2.80]` with **zero penalty**, letting 985 m `Alameda dos Oceanos` nearly tie true 1,394 m route. (2) Dedup bins scale at 2% resolution, wasting ~80% of 22,000 beam slots on scale-clones of the same street. (3) Copies `b_hist[N, 128]` every step (512 B/state copy bottleneck + hard 128-edge truncation!). (4) Uncalibrated softmax `exp(score - max_sc)` over correlated 8 m step log-likelihoods. | Bloats compute, caps clip distance, destroys posterior calibration, and allows wrong-length corridors to cheat via elastic scale stretching. |
| **`osm_graph.py:78–105, 642–674, 794`** | Overpass API timeouts above ~15 km; flat single-origin ENU breaks above ~50 km; misses untagged OSM traffic circles; stores dense 5 m resampled points (~3.2 KB/km = 240 GB for Earth). | Structurally incapable of country- or planet-scale operation. |

---

## 2. Pillar 1: Next-Generation Motion, Intrinsics & Semantic Extraction (`video_vo_v2`)

### 2.1 Architecture Tradeoff Analysis (Sharp Comparison)

| Candidate Approach | Local Speed Stability | Unknown FOV / Distortion | 35×35 Privacy Blur Survival | Compute / Colab Cost | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Pure Classical (DIS + Ground-Plane Homography + Essential Matrix)** | Poor on smooth asphalt / viaducts / wet glare (aperture problem wipes out road flow) | Cannot recover FOV or $k_1$ reliably on blurred video | Yaw: Good; Speed: **Fails** (asphalt texture erased by blur) | 0 CUs, ~100 FPS CPU | **Keep as fast fallback & yaw anchor, NOT sufficient alone for speed.** |
| **B. Sparse/Patch Neural SLAM (ORB-SLAM3, DPVO, DROID-SLAM)** | Scale-ambiguous! Still suffers scale drift without metric depth; DROID-SLAM heavy (16+ GB VRAM) | Requires known $K$ (fails on unknown consumer dashcams) | **Collapses** under 35×35 blur (high-freq corners/patches destroyed) | 0–100 CUs | **Reject for core pipeline.** Wrong failure mode under privacy blur & unknown FOV. |
| **C. End-to-End Pixel-to-`(v, w)` Neural VO (DeepVO / TartanVO style)** | Overfits to training city speed distributions (e.g., KITTI Karlsruhe) | Brittle out-of-distribution | Must retrain entirely | **500–5,000+ CUs** (way beyond budget) | **Reject.** Poor OOD generalization; terrible CU efficiency. |
| **D. Off-the-Shelf Pretrained Metric Depth (UniDepthV2 / MoGe-2 / DepthAnythingV2) + Optical Flow** | **Transforms speed physics!** Multiplying flow by 3D depth $Z(x,y)$ fixes viaduct-vs-tree swing completely! | **UniDepthV2 / MoGe-2 jointly predict FOV + 3D rays!** | **Degrades significantly out-of-the-box** on 35×35 blur (ViT trained on sharp images!) + dynamic cars corrupt flow | 0 CUs | **Right foundation, but MUST be blur-adapted & paired with physics solver!** |
| **E. RECOMMENDED: Hybrid Blur-Distilled Metric Depth/Intrinsics/Static-Mask Student + Dense Flow + Physics Gravity-Aligned Solver + 1D Temporal Refiner** | **Intra-clip drift $< 1.25\times$; global metric error $< 12\%$** | **Auto-calibrated FOV + $k_1$ + camera pitch/roll** | **Explicitly blur-invariant via sharp-teacher → blurred-student distillation!** | **~60 CUs total** (25M-param ViT-S exports to ~50 MB CoreML/ONNX!) | **OPTIMAL.** Best accuracy, privacy-blur invariance, low RAM/disk, fits 200-CU budget easily. |

### 2.2 Exact Mathematical Design of `video_vo_v2`

#### Step 1: Resolution-Normalized Privacy Contract
- Define a resolution-independent privacy blur standard: $\sigma_{\text{blur}} = 0.012 \times W$ (kernel $k \approx 6\sigma + 1$; at 480px width this is $k = 35$, matching Phase 0; at 1080p this is $k \approx 79$). Completely destroys license plates, street signs, and faces at all resolutions while preserving scene geometry.
- **Crucial design invariant:** All downstream modules consume **identical inputs** whether the user supplies an *already pre-blurred video* or enables local privacy-blur ingestion. Zero OCR, zero text/sign features, zero place-recognition embeddings.

#### Step 2: Single-Pass Blur-Invariant Geometric Front-End (`GeoDepth-S`, ~25M params, 2–4 Hz keyframes)
- **Backbone:** Pretrained `UniDepthV2-ViT-S` (or `MoGe-2-ViT-S` / `DepthAnythingV2-Small` with camera head) — ~50 MB in FP16 ONNX / CoreML (~15 ms/frame on Apple M4 MPS/ANE, ~2 ms/frame on Desktop RTX GPU).
- **Multi-Head Outputs per Keyframe $t$ (at $392 \times 224$):**
  1. **Metric Depth Map $\hat{Z}_t(x, y)$** (in meters, log-depth head).
  2. **Camera Intrinsics & Extrinsics Head**: Focal length $\hat{f}_x$, radial distortion $\hat{k}_1$, and gravity/road-normal vector $\hat{\mathbf{g}}_t \in \mathbb{S}^2$ (giving camera pitch $\hat{\alpha}$ and roll $\hat{\phi}$ — distilled from `GeoCalib` + `UniDepthV2` teacher!). Aggregate $(\hat{f}_x, \hat{k}_1, \hat{\alpha}, \hat{\phi})$ robustly via clip-wide median (rigid windshield mount assumption, with change-point check for handheld panning!).
  3. **Lightweight Static-Scene & Structural Mask Head** (4-channel logits, distilled from sharp `OneFormer`/`SegFormer` teacher — zero manual labels!):
     - $p_{\text{dynamic}}(x, y)$: moving vehicles, cyclists, pedestrians, wipers (masked out BEFORE flow/pose!).
     - $p_{\text{road}}(x, y)$: drivable asphalt surface.
     - $p_{\text{sky}}(x, y)$: open sky (gives **Sky-View Factor (SVF)** for tunnel/canopy/canyon cues!).
     - $p_{\text{ego}}(x, y)$: vehicle hood / dashboard / A-pillars (replaces Phase 0’s brittle hardcoded `y < 0.76H` crop!).

#### Step 3: Physics-Exact 6-DoF Motion Solver (8 Hz Dense Flow + Keyframe Depth Fusion)
1. **Optical Flow Engine (8 Hz):**
   - On M4 Mac / CPU: Multi-scale DIS Optical Flow (or quantized `SEA-RAFT-S` / `MemFlow-T` on MPS/GPU when available; benchmark both on 35×35 blur in Phase 2!).
   - Undistort pixel grid using clip-median $(\hat{f}_x, \hat{k}_1)$ into normalized bearing rays $\tilde{\mathbf{x}} = (x_n, y_n, 1)^T$.
   - Mask out pixels where $p_{\text{dynamic}} > 0.35$, $p_{\text{sky}} > 0.5$, or $p_{\text{ego}} > 0.5$.
2. **Gravity-Aligned Vehicle Yaw Rate $\omega_{\text{yaw}}(t)$:**
   - Run RANSAC `findEssentialMat` + `recoverPose` on static-masked correspondences (with calibrated $\hat{\mathbf{K}}$) to obtain $\mathbf{R}_t \in SO(3)$ and angular velocity vector $\boldsymbol{\omega}_t = \frac{1}{\Delta t}\log(\mathbf{R}_t)^\vee$.
   - **Project onto estimated gravity normal $\hat{\mathbf{g}}$:**
     $$\omega_{\text{yaw}}(t) = \boldsymbol{\omega}_t \cdot \hat{\mathbf{g}}$$
     This eliminates cross-coupling from dashboard mount pitch/roll!
   - When translation parallax is too small (`stopped` or near-pure-rotation), seamlessly fall back to static-masked 3-DoF rotation-only Huber-IRLS projected onto $\hat{\mathbf{g}}$.
   - **Handheld/EIS Pan Detector:** Compare the direction of camera translation $\hat{\mathbf{t}}_t$ (from `recoverPose`) against the vehicle's longitudinal axis; persistent lateral-translation-free rotation ($\|\text{FOE shift}\| \gg \text{expected}$) flags `CAMERA_PAN_WARNING` so the system never mistakes a passenger filming out the window for a car turn!
3. **Metric Depth-Coupled Forward Velocity $v_{\text{depth}}(t)$ (Killing the 2× Viaduct Swing!):**
   - Subtract exact 3-DoF rotational flow $(u_{\text{rot}}, v_{\text{rot}}) = \mathbf{J}_{\text{rot}}(\tilde{\mathbf{x}})\boldsymbol{\omega}_t \Delta t$ from measured flow to isolate pure translational flow $(u_{\text{tr}}, v_{\text{tr}})$.
   - For every static pixel $p$ with interpolated keyframe depth $\hat{Z}_t(p) \in [2.5\text{ m}, 80\text{ m}]$ and non-zero radial distance from FOE, the pinhole translation equation yields an **independent metric velocity observation**:
     $$u_{\text{tr}}(p) = \frac{f_x (x_n - x_{\text{FOE}})}{\hat{Z}_t(p)} v_z \Delta t, \qquad v_{\text{tr}}(p) = \frac{f_y (y_n - y_{\text{FOE}})}{\hat{Z}_t(p)} v_z \Delta t$$
   - Solve jointly over all static pixels (road, curbs, railings, trees, walls, poles, viaduct barriers!) using **Iteratively Reweighted Least Squares (Tukey Biweight)** weighted by flow texture confidence and $(1 - p_{\text{dynamic}})$:
     $$\hat{v}_{\text{depth}}(t) = \arg\min_{v_z \ge -5} \sum_{p \in \mathcal{S}} w_p \, \rho_{\text{Tukey}}\!\left(\mathbf{f}_{\text{tr}}(p) - \frac{v_z \Delta t}{\hat{Z}_t(p)} \mathbf{r}_{\text{FOE}}(p)\right)$$
   - **Why this kills the Lisbon viaduct bug:** On a palm-tree street, $\hat{Z}(p) \approx 4\text{ m}$ and $\mathbf{f}_{\text{tr}}$ is large $\Rightarrow \hat{v}_{\text{depth}}$ is true speed. On an open viaduct, bridge railings/buildings are at $\hat{Z}(p) \approx 20\text{ m}$ and $\mathbf{f}_{\text{tr}}$ is $5\times$ smaller $\Rightarrow \hat{Z} \cdot \mathbf{f}_{\text{tr}}$ cancels out cleanly and gives **the exact same true speed!**
   - **Bonus:** Allowing $v_z < 0$ cleanly detects **reverse driving**!
   - **Secondary Anchoring (Ground-Plane Exact Quadratic Solver):** Simultaneously compute $\hat{v}_{\text{ground}}(t) / h_{\text{cam}}$ over pixels with $p_{\text{road}} > 0.7$ using the exact pitch-aware quadratic flow model $(y_n - y_{\text{FOE}})(y_n - y_h)$ — providing a zero-depth-jitter relative velocity cross-check on textured streets!
   - **Physical Cross-Section Measurement (Zero-Landmark Semantic Feature):** From $\hat{Z}_t(x, y)$ + $p_{\text{road}}(x, y)$, project left/right road edges into 3D to compute **metric road width $\hat{W}_{\text{road}}(t)$ (meters)** and **side-clearance $\hat{W}_{\text{canyon}}(t)$ (meters)** + **Sky-View Factor $\text{SVF}(t)$**!

#### Step 4: Temporal Kinematics Refiner & Learned Semantic Road-Event Tagger (`MotionTagger-1D`, ~2 MB!)
A lightweight 1D Multi-Scale TCN / BiGRU (~500K params, runs in `< 5 ms` on CPU for a 3-minute clip!) takes the 8 Hz physics vector:
$$\mathbf{z}_t = \big[\hat{v}_{\text{depth}}, \hat{v}_{\text{ground}}, \omega_{\text{yaw}}, \kappa_t, \text{inlier\_ratio}, \text{flow\_resid}, \hat{W}_{\text{road}}, \hat{W}_{\text{canyon}}, \text{SVF}_t, \text{luma}_t, \Delta\text{luma}_t, \text{asym\_flow}_t\big]$$
and outputs:
1. **Calibrated Speed & Yaw + Aleatoric Uncertainty:** $(\tilde{v}_t, \sigma_{v,t}, \tilde{\omega}_t, \sigma_{\omega,t})$ — supervised directly on ground-truth wheel-odometry/IMU from `comma2k19 + KITTI + nuScenes + Argoverse 2`. Smooths keyframe depth scale flicker and **widens $\sigma_{v,t}$ automatically** during wiper sweeps, glare, darkness, or bumper-to-bumper occlusion!
2. **Calibrated Per-Step Semantic Probabilities:**
   - `p_roundabout_any(t)` and `p_roundabout_chicane(t)` — explicitly trained on **all 4 roundabout traversal archetypes** (straight-through `-35/+70/-35°` chicanes, 1st-exit right arcs, left loops, U-turns) while rejecting cloverleaf ramps via speed + entry/exit counter-deflection signature!
   - `p_tunnel(t)` — fuses $\text{SVF}_t$ collapse + ceiling depth $\hat{Z}_{\text{upper}} < 12\text{ m}$ + luminance step (works at **night** too because tunnel walls/ceiling have close metric depth and overhead lights, unlike open night sky!).
   - `p_bridge_viaduct(t)` — high open SVF + wide side-clearance + low railing depth profile.
   - `p_road_class(t)` — 4-way distribution over `{motorway/trunk, primary/secondary, tertiary/unclassified, residential/narrow}` driven by $\hat{W}_{\text{road}}, \hat{W}_{\text{canyon}}, \text{SVF}_t, \tilde{v}_t$ (NOT OCR!).
   - `p_stopped(t)` & `p_stop_at_junction(t)`.
3. **Clip-Level Driving-Side Posterior `P(LHT | clip)` vs `P(RHT | clip)`:**
   - Primarily driven by roundabout spin direction (CW = LHT, CCW = RHT: $>99\%$ accuracy whenever any roundabout or chicane occurs!) plus soft prior from asymmetric opposing-traffic / curb flow (`asym_flow_t`).

---

## 3. Pillar 2: Global ("Anywhere on Earth") Retrieval & Verification Architecture

### 3.1 Planet-Scale Storage & Compute Math (Zero Hand-Waving)

| Planet-Scale Data Artifact (Full 75M km Earth) | Representation | Exact Size (Planet) | Exact Size (Country e.g. Portugal / UK) | Where Stored |
| :--- | :--- | :--- | :--- | :--- |
| **1. Global Tiled Binary Road Graph** | ~4.8M H3-res7 tiles (~2.6 km diameter) in single LMDB / PMTiles-style archive. Node coords `int32` (`1e-7 deg` = 1.1 cm); CSR edges (`8 B/edge`: `v_u32, len_u16, hdg_s_u8, hdg_e_u8, flags_u8`); Douglas-Peucker shape deltas (`~2.5 pts/edge`, `4 B/pt`); **Roundabout Super-Nodes** + dual-carriageway composite turns. | **~9.5 GB** | ~35 MB (PT) / ~240 MB (UK) | Desktop PC / Cloud Archive (Mac caches only active tiles on-demand: `< 200 MB`!) |
| **2. Channel A: Structural Anchor Index** | ALL ~1.5M global roundabouts (`radius, spin, arm_angles, 1-hop & 2-hop neighbor hops`), ALL ~300k global tunnels (`len, entry/exit bend`), ALL ~800k sharp hairpins (`>135°`). | **~320 MB** | ~2 MB (PT) / ~15 MB (UK) | RAM / mmap (fits in RAM even on Mac!) |
| **3. Channel B: Tile-Deduplicated Turn-Pair Inverted Index** | Elias-Fano / Roaring-Bitmap postings mapping quantized `(theta1_10deg, theta2_10deg, log_L_24bin, bend_flags, class_flags)` $\to$ sorted `h3_tile_id` list (~1.0B deduplicated postings $\times$ 3.5 B). | **~3.8 GB** | ~18 MB (PT) / ~110 MB (UK) | mmap NVMe on Desktop PC / Cloud (or regional pack on Mac) |
| **4. Channel C: Corridor Neural Embedding Index** | FAISS `IVF65536_PQ64` over ~40M overlapping 400 m & 1,000 m continuous-corridor windows (rotation-invariant curvature/heading/width descriptors, 64 B/vec). | **~2.6 GB** | ~12 MB (PT) / ~75 MB (UK) | RAM / mmap on Desktop PC / Cloud |
| **TOTAL PLANET EARTH FOOTPRINT** | **100% of Earth’s drivable roads + 3 global retrieval indices!** | **~16.2 GB** | **~67 MB (PT) / ~440 MB (UK)** | **Fits trivially on a single Desktop NVMe SSD; Mac stays $< 1.5\text{ GB}$!** |

> **Why Tile-Deduplicated 2-Turn Pairs Solve the Combinatorial Explosion:**  
> Naive 3-turn indexing across Earth explodes to $90\text{ billion}$ tuples (branching factor $15^2 = 225$ along avenues with side streets). Indexing **straight-continuation 2-turn pairs deduplicated per H3-res7 tile** collapses 40 identical grid blocks in one neighborhood to **1 posting** (~1.0B postings globally = 3.8 GB), while IDF/BM25 weighting automatically suppresses ubiquitous Manhattan `(90°, 100m, 90°)` pairs and amplifies informative non-90° angles, unusual leg lengths, bends, and road-class transitions!

### 3.2 OSM Graph Compiler v2 (Replacing Overpass API Forever)

Write a fast, streaming **Rust CLI (`driftgeist-compile`)** using `osmpbf` that ingests official Geofabrik regional extracts (or `planet-latest.osm.pbf` once on the Desktop PC in ~35 minutes, zero Overpass rate limits):
1. **True Geodesic Geometry:** Compute exact Haversine/Vincenty edge lengths and true local-North tangent azimuths directly in WGS84 (eliminating single-origin ENU distortion above 50 km).
2. **Automatic Untagged Roundabout & Traffic-Circle Detection:** Detect both tagged (`junction=roundabout|circular`) AND untagged closed one-way loops of circumference $35\text{ m}\text{--}450\text{ m}$ and low convexity error. Compile each into:
   - Micro-edges (for exact Stage 3 continuous tracing), AND
   - A **First-Class Roundabout Super-Node** storing `(center_lat, center_lon, radius_m, spin_ccw, arm_entry_edges[], arm_exit_edges[])` plus precomputed **arm-to-arm traversal records** (straight-through chicane deflection, arc length, net exit angle!).
3. **Dual-Carriageway & Complex-Intersection Normalization:** When two edges connect via a short link/median edge ($< 28\text{ m}$) inside a signalized/divided junction, pre-index the **composite 2-hop turn angle** $(e_{\text{in}} \to e_{\text{link}} \to e_{\text{out}})$ as a first-class anchor transition so Stage 1/2 NEVER miss a $90^\circ$ turn split into two $45^\circ$ OSM edges!
4. **Rich Road Metadata Packing (Zero Text/Signs Needed):** Pack per edge into a compact 16-bit bitfield: `highway_class (3b)`, `lanes_est (2b)`, `oneway (1b)`, `roundabout (1b)`, `tunnel (1b)`, `bridge (1b)`, `has_signal_at_v (1b)`, `driving_side_rht (1b, from country polygon!)`, `grade_bucket (2b, optional Copernicus GLO-30 DEM slope!)`.
5. **H3-res7 Tile Sharding + 1-Ring Halo Assembly:** Store each tile once; at query time, Stage 2 dynamically stitches the retrieved tile + its 6 H3 neighbors (~6.5 km diameter local ENU subgraph) so **no route crossing a tile boundary is ever truncated**.

### 3.3 The 3-Stage Global Retrieval & Verification Pipeline

```
[Privacy-Blurred Video]
        │
        ▼ (Mac M4 local or Desktop GPU)
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 0: video_vo_v2 + Pre-Match Shannon Entropy Estimator              │
│ Outputs ~5 KB Motion Signature:                                         │
│ (t, v±σ_v, w±σ_w, p_rb_chicane, p_rb_loop, p_tun, p_bridge, p_class,    │
│  P(LHT/RHT), estimated_entropy_bits, camera_health_flags)               │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ (5 KB JSON over LAN/Tailscale or local)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: Global Multi-Channel Retrieval (< 120 ms across 75M km Earth)  │
│  • Channel A: Structural Anchor Index (Roundabouts / Tunnels / Hairpins)│
│  • Channel B: Tile-Deduplicated Turn-Pair WAND Index (5 coarse scales)  │
│  • Channel C: Contrastive Corridor FAISS IVF-PQ (400m & 1000m windows)  │
│  → Soft RHT/LHT Bayes prior + Reciprocal Rank Fusion → Top-300 H3 Tiles │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: Parallel Multi-Anchor Bidirectional Verification (< 0.8 s)     │
│  • Rust / Numba prange over Top-300 H3-res7 (+1-ring halo) subgraphs    │
│  • Top-3 highest-information anchors (Roundabouts + sharpest turns)     │
│  • Symmetric Forward + Backward Beam (parent-pointer trail, zero copy!) │
│  • Continuous Kalman scale state per (edge, pos_bin) (no scale clones!) │
│  • Soft penalty (not hard death!) for OSM one-way/link tagging errors   │
│  → Top-25 spatially distinct candidate corridors                        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: Continuous MAP Alignment & Honest Calibration (< 300 ms)       │
│  • Joint MAP optimization over (s_0, smooth s(t), FOV gain γ, bias b_w) │
│    weighted by VO per-frame uncertainty (σ_v(t), σ_w(t))                │
│  • Full semantic likelihood (roundabout chicanes, width, tunnel, stops) │
│  • Absolute χ² Goodness-of-Fit test (rejects OUT_OF_MAP / unmapped!)    │
│  • Temperature-calibrated posterior + Spatial Symmetry Detector         │
│  → LOCKED | MULTI_MODAL_SYMMETRY | CONVERGING | UNMATCHED               │
└─────────────────────────────────────────────────────────────────────────┘
```

#### Deep Dive on Key Stage 2 & Stage 3 Upgrades (Solving Every Phase 0 Matcher Weakness)
1. **Multi-Anchor Bidirectional Beam (Killing Greedy Backtracking & Single-Anchor Fragility):**
   - Rank all detected events by **information gain** (roundabout traversal > sharp non-90° turn > 90° turn > sharp curve). Select up to **3 anchors** spread across the clip (`early`, `mid`, `late`).
   - From each anchor, run the **exact same beam kernel forward AND backward** (on the reversed CSR graph), merging forward+backward log-likelihoods at the anchor. Even if Turn #1 is corrupted by a swerve or dual carriageway, Anchor #2 or #3 recovers the exact trajectory 100% deterministically!
2. **Parent-Pointer Trail Architecture & Continuous Scale Tracking:**
   - Replace Phase 0’s `b_hist[N, 128]` array copying with a flat step arena `(parent_idx[k, i], edge_id[k, i])` — **64× less memory bandwidth**, **unlimited route length** (works for 20-minute clips!), and 4–5× faster beam steps.
   - Instead of discretizing scale into 2% dedup buckets (which let 1 street burn 25 beam slots), deduplicate by `(edge_id, 15m_pos_bin, coarse_scale_quadrant)` (at most 2–3 states per road position) and maintain a **1D Recursive Least-Squares / Kalman estimate of `(scale, scale_var)`** along each beam!
3. **Stage 3 Continuous MAP Alignment (Why `985 m` Can Never Again Tie `1,394 m`):**
   - For each of the Top-25 surviving corridors, optimize the continuous time-warping / speed-scale curve $s(t)$ and yaw-gain $\gamma$:
     $$\mathcal{L}(\text{route}) = \underbrace{\sum_k \frac{(\Delta\theta_{\text{map}}(k) - \gamma\Delta\theta_{\text{obs}}(k) - b_\omega \Delta t_k)^2}{2\sigma_{\omega,k}^2}}_{\text{heading fit (uncertainty-weighted)}} + \underbrace{\lambda_{\text{glob}} \frac{(\log s_0)^2}{2\sigma_{s_0}^2}}_{\text{metric VO prior!}} + \underbrace{\lambda_{\text{smooth}} \sum_j (\log s_{j+1} - \log s_j)^2}_{\text{penalizes unphysical local stretching!}} + \underbrace{\mathcal{L}_{\text{sem}}}_{\text{RB chicane, width, tunnel, stops, 1-way}}$$
   - Because `video_vo_v2` provides metric speed with $\sigma_{s_0} \approx 0.14$ and intra-clip stability $\sigma_{\Delta s} \approx 0.08$, a 985 m wrong corridor trying to match a 1,394 m true drive incurs an immediate $\sim 3\sigma$ metric penalty PLUS local stretching penalty — pushing `#1` from `41.3%` to **`> 97%`**!
4. **Soft OSM-Error Tolerance:**
   - OSM has ~1–3% missing/outdated `oneway` tags and occasional disconnected nodes. Instead of hard-forbidding reverse traversal of `oneway=yes` edges, allow it with a **heavy penalty (`-4.5 nats`)** — still strongly preferring legal one-ways while surviving a single bad OSM tag on a 20-edge route!

---

## 4. Pillar 3: `DRIFT-BENCH` — Multi-Video Validation & Autonomous Iteration Protocol

To iterate systematically until measurably great — without ever fooling ourselves via overfitting or single-clip tuning — we build an automated, leak-free benchmark harness (`scripts/drift_bench.py`) running on Desktop PC / Colab.

### 4.1 Multi-Continent Ground-Truth Corpus (~350–500 Real Videos)

| Split | Datasets Included | Clips (60–240 s) | Critical Diversity Covered | Usage Policy |
| :--- | :--- | :---: | :--- | :--- |
| **Train / Calib** | `comma2k19` (Bay Area / CA-101 / I-280), `KITTI` seqs `00–07` (Karlsruhe), `BDD100K` (NYC / Bay Area train), `Argoverse 2` (Miami, Palo Alto) | ~250 clips + 50k frames for depth distillation | Highways, suburbs, EU urban, unknown consumer dashcams, exact CAN/IMU/RTK GT | VO distillation, 1D refiner, semantic tagger, temperature calibration |
| **Validation (Iteration Loop)** | `KITTI` seqs `08–10` (Karlsruhe), `Argoverse 2` (Detroit, Washington DC), `nuScenes` (**Boston**), `Lisbon` dev clips (2 clips) | ~80 clips | Multi-turn urban, bridges, roundabouts, dense traffic, calibrated + consumer video | Daily engineering iteration, ablations, hyperparameter tuning |
| **LOCKED TEST VAULT (Zero-Shot OOD)** | `nuScenes` (**Singapore — LHT, tropical, tunnels, roundabouts!**), `Oxford RobotCar` (**UK — LHT, rain, dusk, night!**), `Argoverse 2` (**Pittsburgh — tunnels, hills, bridges!**), `BDD100K` (**San Francisco — steep hills, night, wipers!**), **OOD YouTube Dashcams** (40–60 manually GT-traced clips across **Tokyo, Paris, São Paulo, Sydney, Zurich, Seoul, Lisbon-unseen, rural Italy/France**) | ~120 clips | **100% unseen cities, unseen cameras, both LHT & RHT, night/rain, EIS, YouTube compression!** | **FROZEN.** Evaluated ONLY at Phase Exit Gates (Phases 1, 2, 3, 4, 5). Never tuned on! |
| **Adversarial & Abstention Suite** | (a) 25 short/straight highway clips, (b) 25 uniform grid clips (Phoenix/NYC/Kyoto), (c) 25 **out-of-map** clips (searched against wrong city/country!), (d) 15 handheld-pan / wiper / reverse clips | 90 clips | Measures **False Lock Rate** and honest `UNIDENTIFIABLE` / `OUT_OF_BOUNDS` reporting | Run at every gate; False Lock Rate must stay **$< 1.5\%$**! |

### 4.2 Test Matrix: 3 Visual Degradations × 4 Scale Tiers
Every validation/test clip is automatically scored across:
- **Visual Conditions:** `CLEAN` (sharp) | `PRIVACY_BLUR` ($\sigma = 0.012 W$, $\approx 35\times 35$ at 480p) | `EXTREME_STRESS` (blur + $\pm 15\%$ crop/FOV warp + 10 FPS drop).
- **Geographic Search Tiers:** `City (6 km)` | `Metro (35 km)` | `Country (~300k km)` | `Planet Earth (75M km)`.

### 4.3 Automated Oracle Failure-Mode Attribution (Science, Not Guesswork!)
For every failed clip in a benchmark run, `drift_bench.py` automatically runs **4 cheap diagnostic oracle passes** to pin the failure to an exact engineering bucket:

| Diagnostic Pass | Failure Trigger | Exact Root-Cause Bucket | Engineering Action |
| :--- | :--- | :--- | :--- |
| **Pass 1: Oracle GT `(v, w, sem)` on Full Index** | Fails even with perfect motion | **A. True Symmetry/Unidentifiability** (true route within 1.0 nat of alt) OR **B. OSM Map Bug** OR **C. Stage 1/2 Index Bug** (check if true H3 tile was in Stage 1 Top-500!) | If A: verify abstention/symmetry UX. If B: add graph compiler rule (e.g. dual-carriageway). If C: tune Stage 1 index bin/recall. |
| **Pass 2: Real VO Yaw + Oracle GT Speed** | Passes Pass 1, fails Pass 2 | **D. VO Yaw / FOV / Pitch-Roll / Dynamic-Car Error** | Inspect yaw residual vs GT; fix FOV head, gravity projection, or dynamic mask. |
| **Pass 3: Oracle GT Yaw + Real VO Speed** | Passes Pass 1, fails Pass 3 | **E. VO Local Speed Drift / Blur Depth Failure** | Inspect intra-clip $r(t)=\hat{v}/v_{\text{gt}}$; add hard training frames to blur-depth distillation / 1D refiner. |
| **Pass 4: Real VO + Oracle Semantics** | Passes Pass 1–3, fails Pass 4 | **F. Semantic Tagger Error** (missed roundabout chicane, false tunnel, wrong LHT/RHT) | Retrain `MotionTagger-1D` with hard examples. |
| **Check Stage 3 Top-25** | True route in Top-25, ranked #2–#25 | **G. Stage 3 MAP Scoring / Prior Miscalibration** | Recalibrate MAP likelihood weights & priors on Validation split. |

### 4.4 Hard Quantitative Exit Criteria ("Measurably Great" Definition)

| Metric (Evaluated on **35×35 Privacy-Blurred** Identifiable Clips, $\ge 30$ bits entropy) | Phase 0 Baseline | Phase 1 Gate (0 CU) | Phase 2 Gate (~70 CU) | Phase 3 Gate (Country) | Phase 4/5 Final Gate (Planet) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VO Intra-Clip Speed Ratio (P90/P10)** | ~2.40× (Lisbon) | $\le 1.65\times$ | **$\le 1.25\times$** | $\le 1.22\times$ | **$\le 1.20\times$** |
| **VO Global Metric Speed Error (Median)** | ~35–50% | $\le 25\%$ | **$\le 12\%$** | $\le 11\%$ | **$\le 10\%$** |
| **VO Unknown-FOV Yaw Scale Error (Median)** | ~12–35% | $\le 10\%$ | **$\le 4.5\%$** | $\le 4.0\%$ | **$\le 3.5\%$** |
| **Roundabout Detection F1 (incl. Chicanes)** | ~0.55 | $\ge 0.80$ | **$\ge 0.92$** | $\ge 0.93$ | **$\ge 0.94$** |
| **City 6 km Top-1 / Top-5 (Real Blur Videos)** | ~60–75% / ~80% | $\ge 82\% / 92\%$ | **$\ge 92\% / 97\%$** | $\ge 93\% / 98\%$ | **$\ge 94\% / 98\%$** |
| **Metro 35 km Top-1 / Top-5 (Real Blur)** | N/A | $\ge 72\% / 85\%$ | $\ge 86\% / 94\%$ | **$\ge 89\% / 96\%$** | **$\ge 91\% / 97\%$** |
| **Country (~300k km) Top-1 / Top-5** | N/A | N/A | N/A | **$\ge 82\% / 92\%$** | **$\ge 86\% / 94\%$** |
| **Planet Earth (75M km) Top-1 / Top-5** | N/A | N/A | N/A | N/A | **$\ge 78\% / 91\%$** |
| **False Lock Rate (Adversarial + Out-of-Map)** | Untested (>15%) | $\le 5.0\%$ | $\le 2.5\%$ | $\le 2.0\%$ | **$\le 1.5\%$** |
| **Calibration ECE (`confidence_pct`)** | Untested | $\le 0.12$ | $\le 0.07$ | $\le 0.06$ | **$\le 0.05$** |
| **End-to-End Runtime (2-min clip)** | ~15–20 s (City) | $\le 12\text{ s}$ | $\le 15\text{ s}$ M4 / $\le 5\text{ s}$ GPU | $\le 18\text{ s}$ M4 / $\le 6\text{ s}$ GPU | **$\le 20\text{ s}$ M4 / $\le 6\text{ s}$ GPU (Planet!)** |

---

## 5. Pillar 4: Compute, Storage & 200-CU/Month Colab Allocation Plan

### 5.1 Clean 3-Tier Compute Split (Zero Bloat on the Mac!)

| Machine | Responsibilities | Disk Footprint | Network Contract |
| :--- | :--- | :--- | :--- |
| **Apple M4 Mac (Local Client & UI)** | Runs FastAPI + MapLibre UI; local privacy-blur ingestion; local FP16 CoreML/MPS `GeoDepth-S` + 8 Hz VO; regional matching (if small pack downloaded) OR sends **5 KB motion JSON** to Desktop PC for instant Planet retrieval! | **$< 1.5\text{ GB}$ total** (code + ~60 MB models + LRU cache of recent local tiles) | Zero raw video ever leaves Mac unless user enables remote Desktop GPU VO offload! |
| **Remote Desktop PC (Planet Engine & Eval Lab)** | Compiles `planet-latest.osm.pbf` once via Rust `driftgeist-compile` (~35 min); hosts full **16.2 GB Planet Archive + 3 Global Indices** on NVMe; runs `driftgeist-global-worker` API over Tailscale/LAN; runs full `DRIFT-BENCH` evaluation sweeps & stores public benchmark videos. | ~20 GB Planet index + ~80–150 GB benchmark video cache (ephemeral/manageable on Desktop SSD) | Exposes `/v2/global-search` (accepts 5 KB motion JSON, returns Top-25 corridors + GeoJSON in `< 1.2 s`) & optional `/v2/extract-vo` (GPU burst). |
| **Google Colab (~200 CUs/Month)** | **ONLY high-leverage GPU training & teacher-student distillation** (streams driving datasets ephemerally in Colab RAM/disk — zero Mac clutter!). Exports tiny trained weights (`GeoDepth-S.onnx` ~50 MB, `MotionTagger-1D.onnx` ~2 MB, `CorridorEncoder.onnx` ~15 MB) back to Git/Release storage. | 0 bytes persistent on Mac | Offline training artifacts only. |

### 5.2 Exact Colab Compute Unit Budget (200 CUs/Month Allocation)

*(Reference rates: Colab L4 $\approx 1.7\text{ CU/hr}$, A100-40GB $\approx 6.5\text{--}11\text{ CU/hr}$; prefer L4 for distillation/inference sweeps and A100 only for contrastive large-batch training.)*

| Phase / Job | GPU & Duration | Est. CUs | ROI / Why Colab Wins Here |
| :--- | :--- | :---: | :--- |
| **1. Sharp-Teacher Label Caching** (`UniDepthV2-L` + `GeoCalib` + `OneFormer` on 60k diverse driving frames streamed from comma2k19/KITTI/BDD/nuScenes) | L4 × 10 hrs | **~17 CUs** | Generates 60k metric-depth + FOV + gravity + static-mask pseudo-labels with **zero human annotation**. |
| **2. Blur-Invariant `GeoDepth-S` Student Training** (ViT-S fine-tune/LoRA with $\sigma \in [0, 0.015W]$ blur + night/rain/FOV jitter + photometric consistency) | A100 × 4 hrs (or L4 × 15 hrs) | **~28–35 CUs** | Single highest-ROI model in DRIFTGEIST: solves 2× viaduct speed swing, unknown FOV, dynamic cars, AND 35×35 blur in one 50 MB model! |
| **3. `MotionTagger-1D` + Kinematics Uncertainty Refiner** (trained on real VO outputs over 250+ GT clips) | L4 × 3 hrs | **~5 CUs** | Fixes straight-through roundabout chicanes, night tunnels, road-width likelihoods, and per-frame $(\sigma_v, \sigma_w)$. |
| **4. Channel C Contrastive Corridor Encoder** (InfoNCE + hard-negative mining on 2M synthetic-VO-augmented global OSM corridors) | A100 × 5 hrs | **~40 CUs** | Enables Planet-scale retrieval of winding mountain/coastal roads with few discrete intersections. |
| **5. Hard-Negative Retraining & Ablations (Months 2–3)** | L4 × 20 hrs | **~35 CUs** | Closes failure buckets revealed by `DRIFT-BENCH` Oracle Attribution. |
| **Reserve Buffer** | — | **~65 CUs** | Safety margin for extra ablations / night-rain robustness pass. |

**Explicit Anti-Patterns (Where 0 Colab CUs Must Be Spent):**
- Never compile OSM planet files on Colab (do in Rust on Desktop PC or $2 spot CPU).
- Never run matcher grid-searches on Colab (M4 Mac / Desktop CPU is faster & free).
- Never train end-to-end pixel-to-pose VO from scratch (poor OOD generalization, burns 10× budget).

---

## 6. Pillar 5: Hard Failure Modes, Physical Limits & Honest Uncertainty Contract

A truly world-class geolocation engine knows **exactly when it cannot know**. Below is the unvarnished physical truth of motion-only, zero-landmark geolocation:

| Scenario / Failure Mode | Fundamental Physics / Math Reality | Detectable? | Exact DRIFTGEIST System Behavior |
| :--- | :--- | :---: | :--- |
| **Short clips ($< 30\text{ s}$ / $< 3$ turns) or Straight Motorways** | Carries $< 12\text{--}18$ bits of entropy — far below the 32.8 bits needed for Earth (and even below 17 bits for a city). | **Yes (100% before search!)** | Pre-match Shannon Entropy Meter warns user immediately: *"~11 bits observed; insufficient for global lock — narrow region or provide ≥ 90s clip."* |
| **Pure Homogeneous Grids (Manhattan, Phoenix, Chicago, Kyoto, Barcelona Eixample)** | Exact translational & $90^\circ$ rotational graph symmetry. Even perfect 0.1% IMU odometry yields dozens of physically indistinguishable corridors! | **Yes (via Stage 3 Mode Counting)** | Never picks an arbitrary winner! Returns **`MULTI_MODAL_SYMMETRY`** showing all top indistinguishable grid corridors (e.g., *"14 mathematically equivalent grid matches"*) unless a diagonal, bridge, one-way parity, or park edge breaks symmetry. |
| **Out-of-Region / Off-Road / Unmapped Roads / Parking Garages** | True trajectory does not exist in the searched OSM graph. Softmax normalization over wrong routes would falsely claim 90% confidence! | **Yes (Absolute $\chi^2$ Goodness-of-Fit)** | Stage 3 tests absolute uncertainty-normalized heading + metric-length residual against calibrated in-distribution threshold; rejects as **`UNMATCHED / OUT_OF_BOUNDS`** (False Lock Rate $< 1.5\%$). |
| **Pitch-Black Unlit Rural Night Driving** | Zero ambient horizon/roadside signal; headlights move rigidly with car (creating false zero-flow). Depth & flow SNR collapse. | **Yes (Luma + Flow-Inlier SNR)** | `MotionTagger-1D` inflates $\sigma_v(t)$ automatically, relying more heavily on gyro/headlight-beam yaw + turn sequence; warns *"Low-light degraded speed accuracy — longer trajectory required."* |
| **Windshield Wipers / Heavy Rain / Snow** | Periodic fast horizontal wiper arcs corrupt dense optical flow across 30–50% of frame. | **Yes (Static Mask + Temporal Periodicity)** | `GeoDepth-S` masks wipers in $p_{\text{dynamic}}$; periodic 1–2 Hz residual spikes are downweighted via Tukey IRLS & inflated $\sigma_{\omega,t}$. |
| **Handheld Camera Panning / Side-Window Filming / Extreme EIS** | Camera angular velocity $\neq$ vehicle heading rate when passenger pans camera! Side-window view breaks forward-FOE model. | **Yes (FOE–Rotation Consistency Test)** | Flags **`CAMERA_MOTION_WARNING (Non-rigid mount / panning detected)`** instead of producing garbage routes. |
| **Bumper-to-Bumper Traffic Behind a Bus/Truck** | 70%+ of pixels belong to moving foreground vehicle; static background vanishes. | **Yes ($p_{\text{dynamic}}$ coverage $> 65\%$)** | Masks truck, widens $\sigma_{v,t}$, bridges brief intervals cleanly; pauses speed integration when stopped in traffic. |
| **Reverse Driving / 3-Point Parking Maneuvers** | Negative $v_z$ breaks forward-only arc-length step resampling. | **Yes (Signed $v_z < -0.5\text{ m/s}$)** | Segments clip at reverse-gear transitions and matches the longest contiguous forward driving segment! |
| **OSM Tagging Errors (~1–3% wrong `oneway`, missing new roundabout)** | Real world changes faster than OSM. | **Partially (Soft Penalties)** | Soft `-4.5 nat` penalty on `oneway` violations (instead of hard ban) + geometric untagged roundabout detector + periodic quarterly planet re-compiles. |

---

## 7. Phased Master Implementation Roadmap (Phases 1 → 5)

### Phase 1 (Weeks 1–2 | 0 Colab CUs | Local M4 Mac) — **Benchmark Harness + Zero-CU Structural Fixes**
*Goal: Establish scientific measurement first and eliminate Phase 0’s worst matcher/graph/VO bugs immediately.*
1. **Build `DRIFT-BENCH` v1 (`scripts/drift_bench.py`)**: Ingest 30–40 public GT clips (KITTI seqs 00–10 + 15 comma2k19 clips + Lisbon real clip + 10 negative/out-of-map clips); implement `CLEAN` & `PRIVACY_BLUR` ($\sigma=0.012W$) pipelines and **Oracle Ablation Attribution**.
2. **Fix `osm_graph.py`**: Add untagged geometric roundabout detection, **Roundabout Super-Nodes** (precomputed straight-through chicane + exit records), and dual-carriageway composite-turn normalization (`< 28 m` links).
3. **Upgrade `matcher.py` to v1.5**:
   - Multi-Anchor (Top-3 information-gain anchors) + **Symmetric Bidirectional Beam** (kill greedy backward walk!).
   - Parent-pointer trail arena (kill `b_hist[N, 128]` copy bottleneck & 128-edge cap).
   - Continuous scale-state deduplication (kill 2% scale-clone beam waste) + penalized scale mismatch in verification.
   - Soft one-way penalty (`-4.5 nats`) + preliminary absolute goodness-of-fit rejection.
4. **Upgrade `video_vo.py` (Zero-CU Physics Patch)**:
   - Implement exact **quadratic pitch-aware ground-plane flow solver** + dynamic horizon estimation + remove the hardcoded `10.5 m/s` clip-median overwrite!
   - Add **straight-through roundabout chicane matched-filter** (`-35/+70/-35°` RHT & `+35/-70/+35°` LHT) + automatic LHT/RHT spin output.
- **Exit Gate 1:** City 6 km Top-1 $\ge 82\%$ on blurred real videos; Lisbon `#1` confidence jumps from `41.3%` to `> 75%`; Oracle Attribution report live.

### Phase 2 (Weeks 3–5 | ~60–70 Colab CUs) — **Blur-Invariant Metric Depth VO (`video_vo_v2`) + Learned Semantics**
*Goal: Destroy the 2× monocular speed swing and unknown-FOV yaw error — even under heavy 35×35 privacy blur.*
1. **Colab Distillation Pipeline**: Cache sharp teacher targets (`UniDepthV2-L` + `GeoCalib` + `OneFormer`) on 60k diverse driving frames; train blur-invariant **`GeoDepth-S`** (ViT-S, ~50 MB ONNX/CoreML) with multi-level blur ($\sigma \in [0, 0.015W]$), night/rain, and crop/FOV augmentations.
2. **Integrate `video_vo_v2`**: Static-masked, undistorted, gravity-aligned Essential-Matrix yaw + Tukey-IRLS metric-depth velocity solver + 3D road-width/SVF extractor + camera-pan/reverse detectors.
3. **Train `MotionTagger-1D` (~5 CUs)**: Calibrated $(\tilde{v}_t, \sigma_{v,t}, \tilde{\omega}_t, \sigma_{\omega,t})$ + all-archetype roundabout, day/night tunnel, bridge, road-class, and RHT/LHT posteriors.
4. **Upgrade Stage 3 MAP Verifier**: Uncertainty-weighted continuous alignment with global metric scale prior ($\sigma_{s_0} \approx 0.14$) + smooth local drift regularizer + Platt/temperature calibration on Validation split.
- **Exit Gate 2:** Intra-clip speed ratio (P90/P10) $\le 1.25\times$ on blurred video; unknown-FOV yaw scale error $\le 4.5\%$; **City 6 km blurred Top-1 $\ge 92\%$ / Top-5 $\ge 97\%$**; **Metro 35 km Top-1 $\ge 86\%$**; False Lock Rate $\le 2.5\%$.

### Phase 3 (Weeks 6–8 | ~50 Colab CUs + Desktop PC) — **Rust Graph Compiler + 3-Channel Retrieval (Country Scale)**
*Goal: Break free of Overpass API and validate the full 3-Stage Retrieval Funnel at Country scale (Portugal, UK, California, Singapore).*
1. **Build Rust `driftgeist-compile`**: Compiles Geofabrik `.osm.pbf` $\to$ H3-res7 tiled binary CSR archive + **Channel A (Structural Anchor Index)** + **Channel B (Tile-Deduplicated Turn-Pair WAND Index)**.
2. **Train Channel C Contrastive Corridor Encoder (Colab A100, ~40 CUs)**: 1D Conformer dual-encoder trained with InfoNCE + hard-negative mining on real-VO-noise-augmented 400 m & 1,000 m corridors $\to$ FAISS `IVF-PQ` index.
3. **Build Parallel Stage 2 Rust/Numba Tile Verifier**: Fetches Top-300 retrieved H3 tiles (+ 1-ring halos) from local archive and executes multi-anchor bidirectional verification in `< 0.8 s`.
4. **Expand `DRIFT-BENCH` to Country Scale** (Portugal, UK/Oxford, California/comma2k19, Singapore/nuScenes, Germany/KITTI).
- **Exit Gate 3:** Country-scale Stage 1 Tile Recall@500 $\ge 97\%$; **Country-scale blurred Top-1 $\ge 82\%$ / Top-5 $\ge 92\%$**; end-to-end retrieval + verification `< 2.0 s` (excluding VO).

### Phase 4 (Weeks 9–11 | ~50 Colab CUs + Desktop PC) — **Planet Earth Compilation & Global Deployment**
*Goal: Compile 100% of Earth (~75M km) into a ~16.2 GB archive on the Desktop PC and achieve honest, calibrated Planet-Scale Geolocation.*
1. **Full Planet Compilation on Desktop PC**: Process `planet-latest.osm.pbf` (~35–45 min in Rust) $\to$ ~9.5 GB H3-res7 tile archive + 320 MB Structural Index + 3.8 GB Turn-Pair WAND Index + 2.6 GB Corridor FAISS Index (~16.2 GB total).
2. **Mac ↔ Remote Desktop Architecture**: Deploy `driftgeist-global-worker` on Desktop PC (accessible over Tailscale/LAN); Mac client runs local privacy-blur VO and sends **5 KB motion JSON** (or optional remote GPU VO) while staying `< 1.5 GB` on disk!
3. **Symmetry Detection & Out-of-Map Calibration at Planet Scale**: Calibrate temperature & absolute goodness-of-fit cutoffs across global negative/grid/out-of-map suites so Manhattan/Phoenix grids cleanly report `MULTI_MODAL_SYMMETRY` instead of false locks.
4. **First Unlock of the Frozen OOD Test Vault** (Singapore, Oxford, Pittsburgh, San Francisco, 40–60 global YouTube dashcams across 15+ cities).
- **Exit Gate 4:** Planet Stage 1 Recall@500 $\ge 93\%$ (identifiable $\ge 30$-bit clips); **Planet blurred Top-1 $\ge 75\text{--}82\%$ / Top-5 $\ge 88\text{--}93\%$**; **False Lock Rate $\le 1.5\%$**; Global query latency `< 1.5 s` post-VO.

### Phase 5 (Week 12+ | Ongoing ~30–50 CUs/Month) — **Hard-Negative Closing Loop & Production Polish**
1. **Oracle-Driven Failure-Bucket Closure**: Inspect every remaining failure in the OOD Test Vault (e.g., night/rain Oxford clips, heavy EIS YouTube videos, Pittsburgh tunnels, Tokyo dense elevated expressways), run targeted hard-negative retraining for `GeoDepth-S`, `MotionTagger-1D`, and `CorridorEncoder`.
2. **Global UX Upgrades**: World-globe convergence view (showing Stage 1 global candidate heat across continents collapsing live into the exact street!), Pre-Match Shannon Entropy Meter, Honest Symmetry / Ambiguity Inspector, and 1-click Local-Regional vs Remote-Planet toggle.

---

## 8. Immediate Next 3 Actions (Zero Risk, Maximum Signal)
1. **Before writing a single line of training code:** Freeze the `DRIFT-BENCH` v1 validation harness (30+ real GT clips from KITTI + comma2k19 + Lisbon + negative controls) and run Phase 0 through the Oracle Attribution Matrix so every subsequent upgrade is measured against hard numbers.
2. **Confirm Desktop PC specs** (CPU cores, RAM, GPU VRAM, NVMe space) to lock down the exact Rust planet compiler threading and local-vs-remote VO offload profile.
3. **Execute Phase 1 (0 CUs, ~1 week):** Land Roundabout Super-Nodes, Dual-Carriageway Composite Turns, Multi-Anchor Bidirectional Parent-Pointer Matcher, and Quadratic Horizon-Aware VO + Chicane Detector — verifying immediate jump on both synthetic and real blurred videos before spending a single Colab CU.
