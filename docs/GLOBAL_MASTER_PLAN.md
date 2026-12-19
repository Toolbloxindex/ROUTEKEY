# DRIFTGEIST — Global Master Engineering Plan (3-Way Cross-Examined Final)

> [!IMPORTANT]
> This plan is the battle-tested synthesis of **three independent plans** followed by a **3-way adversarial cross-examination**:
> - **Plan A (Coordinator):** Rapid 3-layer funnel (`DriftNet-VO` → `GeoSeq` → Numba verifier) + overnight iteration cadence.
> - **Plan B (`Gemini Neon XHigh`):** Blur-distilled metric-depth front-end (`GeoDepth-S`), Roundabout Super-Nodes, 3-Channel Global Retrieval (Structural + Tile-Deduplicated WAND + Corridor FAISS).
> - **Plan C (`Codex gpt-6.3-astra`, `xhigh`):** 3 live empirical probes on the codebase, release-blocking correctness/causality/privacy audits, statistical calibration (`P_25/P_100/P_1000`, `< 0.5%` false lock), and leakage-free real-video qualification.
>
> **Updated Compute Envelope:** **2,000 Google Colab CUs/month** + **Windows/WSL2 NVIDIA Desktop PC** (permanent index & eval worker) + **Apple M4 Mac** (lightweight client, `< 2 GB` cache).

---

## 1. Three-Way Cross-Examination Scorecard

### Release-Blocking Phase 0 Bugs Exposed by Empirical Probing
Before scaling geographically or spending Colab CUs, our code audit & live probes surfaced **7 concrete defects** in Phase 0:

| # | Location | Empirical Finding | Fix Priority |
|---|---|---|---|
| 1 | [matcher.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/matcher.py#L1740-L1745) | **Incomplete-Path 100% False Lock:** On an 80 m test road with a 400 m input trajectory, `out_cnt == 0` breaks early at 14.2 s, stretches 75 m across 40 s, and outputs **`100% LOCKED`**. | **Phase 0.5 (Day 1)** |
| 2 | [video_vo.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/video_vo.py#L685-L829) | **Perfect-Flow 2.08× Speed Swing + Stale Rotation:** Even with noise-free analytical flow at constant `10 m/s`, horizontal `exp_x` produces **`23.42 m/s` (3 m walls) → `14.81 m/s` (5 m walls) → `7.11 m/s` (open sides)**, while vertical ground flow holds `11.41–11.56 m/s`. Also, updated Essential-Matrix `dtheta` is never propagated back into `v_x`/`v_y`, and the `10.5 m/s` clip-median overwrite leaks future frames. | **Phase 1 (Week 1–2)** |
| 3 | [matcher.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/matcher.py#L1515-L1610) | **`±38°` Straight-Road Anchor Flooding:** For a `35°` anchor on 6 km Lisbon, `±38°` matches `18,332` anchors — **`51.8%` (`9,501`) are straight roads (`< 5°`)**, silently truncating >50% of valid anchors before step 1! | **Phase 1 (Week 1–2)** |
| 4 | [video_vo.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/video_vo.py#L818-L851), [matcher.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/matcher.py#L693-L700), [app.js](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/web/app.js#L1508-L1571) | **Live-Mode Future Leakage (6 places):** Clip-wide speed normalization, centered smoothing, final-length anchor selection, 3-step lookahead, and retrospective candidate interpolation leak future frames into "live" playback. | **Phase 0.5 (Day 1–4)** |
| 5 | [server.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/server.py#L545-L554) | **Fail-Open Privacy Mode:** If blurred preview generation fails, server falls back to serving the raw unblurred upload, and uploads persist indefinitely on disk. | **Phase 0.5 (Day 1–2)** |
| 6 | [matcher.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/matcher.py#L33-L34) | **Silent Route Truncation & Clone Waste:** Fixed `MAX_HIST_EDGES = 128` truncates long routes; 2% scale-bin dedup wastes beam slots on clones; backward trace is greedy 1-best. | **Phase 1 (Week 2)** |
| 7 | [osm_graph.py](file:///Users/thomascorreia/.gemini/antigravity/scratch/driftgeist/driftgeist/osm_graph.py#L642-L674) | **OSM Legality Gaps:** `junction=circular` forced one-way; `Relation:restriction` (`no_*`, `only_*`, via-way) omitted; missing-node filtering can join disconnected edges; straight-through roundabout chicanes (`-35/+70/-35°`) not indexed. | **Phase 1 & 3** |

### Settled Architectural Debates (What Won & What Got Cut)

| Contested Decision | Plan A | Plan B (`Neon XHigh`) | Plan C (`Codex Astra`) | **Synthesized Verdict** |
|---|---|---|---|---|
| **Speed & FOV Under 35×35 Blur** | End-to-end RGB+Flow `DriftNet-VO` | Blur-distilled `GeoDepth-S` (50 MB) + static Tukey-IRLS + `MotionTagger-1D` | Classical ground-plane homography first; tiny geometric-only temporal net later | **Hybrid + Empirical Shootout:** Fix classical ground-plane first, then run a **4-way blurred shootout** (`Phase 0` vs `Ground-Plane` vs `Pretrained Metric Depth` vs `Fused`). Distill `GeoDepth-S` trained jointly against **real GT displacement + teacher depth** (preventing shared depth-scale bias) and fuse with **strictly causal TCN/GRU** (no BiGRU!). |
| **Global Retrieval Across Earth** | FAISS-only (`GeoSeq`, 10M snippets) | **3-Channel:** Structural + Tile-Deduplicated Turn-Pair WAND + Corridor FAISS | Deterministic Maneuver + Pair Inverted Index + Corridor Signatures; neural optional | **3-Channel Hybrid:** Deterministic **Channel A** (Roundabouts/Tunnels/Hairpins) + **Channel B** (Tile-Deduplicated Turn-Pair WAND) + **Channel C** (Turn-Aligned + Corridor FAISS IVF-PQ64, earning its keep via incremental recall). |
| **Planet Storage Math** | Hand-waved `~350 MB` FAISS | `16.2 GB` (undercounted restrictions, rev-CSR, edge cardinality, exhaustive corridor windows) | `190–440 GB` (overcounted raw transition-level postings & broad corridors) | **Reconciled Envelope: `~25–60 GB`** selective / **`~60–180 GB`** high-recall serving on **WSL2 ext4 NVMe** (1–2 TB build space). **Measure Portugal + California + rural extract first** before locking Earth layout. |
| **Benchmark Dataset Reality Check** | `comma2k19`, `KITTI`, `nuScenes`, `Lisbon` | `KITTI`, `Oxford`, `nuScenes`, `Argoverse 2`, `BDD100K`, `YouTube` | Caught that **`nuScenes` (~20 s)** & **`Argoverse 2` (~15 s)** are too short for 3-min drives! Added **`Boreas`**, **`UrbanNav HK` (400–1,536 s!)**, **`nuPlan`**, **`UQ St Lucia`**, **`NATIX`**. | Use `nuScenes`/`AV2`/`comma2k19` for VO & short-window training; use **`KITTI Raw` + `Oxford RobotCar` + `Boreas` + `UrbanNav HK` + `nuPlan` + `UQ St Lucia` + `NATIX` + curated multi-minute dashcams** for 1–5 min localization! Start with **50 clips → 350–500 clips** (not 3,000 hrs upfront). |
| **Privacy & Strict Motion-Only Contract** | Allowed visual road-class logits | Allowed `W_road`, `SVF`, `p_bridge`, `p_tunnel`, `RHT/LHT` | Strict motion-only core; evaluate visual structural cues separately | **Dual-Track Evaluation:** Core strict motion-only pipeline (`v, w, curvature, maneuver geometry`) benchmarked separately from optional zero-landmark physical cues (`roundabout spin RHT/LHT`, `SVF/tunnel ceiling depth`, `3D road width`). Zero OCR, zero landmarks, fail-closed blur! |

---

## 2. Unified Winning System Architecture

```mermaid
flowchart TD
    V["Monocular Video (Clean or 35x35 Blurred @ 480px)"] --> P["Streaming Preprocess + Fail-Closed Privacy Filter"]
    P --> G["Geometric Front-End: DIS / SEA-RAFT Flow + GeoDepth-S (Metric Z, Auto-FOV, k1, Gravity, Dynamic Mask)"]
    G --> K["Gravity-Aligned Rotation + Exact Reprojection + Fused Ground-Plane & Depth-Weighted Translation"]
    K --> T["Causal Temporal Refiner (1D TCN/GRU): Calibrated v±σv, ω±σω + (A_net, A_abs) Compound Maneuvers"]
    T --> R1["Channel A: Structural Anchors (Roundabout Super-Nodes, Tunnels, Hairpins)"]
    T --> R2["Channel B: Tile-Deduplicated Turn-Pair WAND Inverted Index"]
    T --> R3["Channel C: Turn-Aligned & Corridor Contrastive FAISS IVF-PQ64"]
    R1 & R2 & R3 --> F["Reciprocal Rank Fusion + Connected Candidate Corridors (Dynamic Multi-Ring S2/H3 Halos)"]
    F --> B["Parallel Multi-Anchor (Top-3) Bidirectional Beam (Parent-Pointer Trails + Continuous Scale)"]
    B --> M["Stage 3 Continuous MAP Alignment (Monotonic Time Warp, Smooth δt, FOV γ) + Out-of-Map Rejection"]
    M --> C["Calibrated Posterior (P_25, P_100, P_1000, Effective Modes N_eff)"]
    C --> L1["LIVE / FIXED_LAG 1 Hz Pinpoint Beacon (Strict Prefix-Invariance)"]
    C --> L2["OFFLINE Full-Route Reconstruction & Anonymity Cutoff"]
```

### Honest Output States (Zero Fake Locks)
1. **`SEARCHING`:** Insufficient geometric entropy accumulated yet (pre-match entropy meter warns early on short/straight clips).
2. **`MULTI_MODAL_SYMMETRY`:** Multiple geographically distinct, mathematically equivalent corridors survive (e.g., Manhattan/Phoenix/Eixample grids — reports effective hypothesis count $N_{\text{eff}} = e^H$ and shows all symmetric clusters instead of guessing!).
3. **`REGION_IDENTIFIED` / `ROAD_IDENTIFIED`:** Calibrated $P_{1000} \ge 0.95$ or road posterior $\ge 0.98$.
4. **`PINPOINT_LOCK`:** Calibrated $P_{25} \ge 0.995$, sustained across updates with complete trajectory coverage (target **False Lock Rate `< 0.5%`** across independent drives).
5. **`OUT_OF_MAP` / `UNMATCHED`:** Complete-coverage failure or high goodness-of-fit residual rejects off-map, unmapped, or corrupted clips cleanly.

---

## 3. Phased Execution Roadmap & Hard Go/No-Go Gates

| Phase | Timeline & Where | Core Deliverables | Hard Exit Gate |
|---|---|---|---|
| **Phase 0.5: Correctness, Privacy & Truth Engine** | **Days 1–4** · `0 CU` · Mac / WSL2 | Fix 80 m incomplete-path 100% false lock (enforce ≥95% observation coverage); replace `b_hist[N,128]` with parent-pointer arena; fail-closed privacy + raw upload auto-delete; split `LIVE / FIXED_LAG / OFFLINE` + automated prefix-invariance test; symmetric bidirectional route-overlap metric; build `DRIFT-BENCH` v0 (50 real GT clips from KITTI Raw + comma2k19 + Boreas/UrbanNav + Lisbon + negative/out-of-map controls) + automated 4-pass Oracle Failure Attribution. | `0` constructed incomplete false locks; `0` privacy fallbacks; `0` live prefix-invariance leaks; reproducible Oracle attribution table on clean & 35×35 blurred clips. |
| **Phase 1: Classical Physics, OSM Legality & Multi-Anchor Matcher** | **Weeks 1–2** · `0 CU` · WSL2 + Mac | Propagate Essential-Matrix rotation before translation; remove `exp_x` & `10.5 m/s` clip-median; pitch/roll quadratic ground-plane homography; `(A_net, A_abs)` compound chicane/maneuver detector; fix `±38°` anchor flooding (exclude straight roads unless target is straight); Top-3 multi-anchor symmetric bidirectional beam + continuous start positions on long edges; Roundabout Super-Nodes + dual-carriageway composite turns + OSM `Relation:restriction` & `junction=circular` fixes. **Run the 4-Way Blurred Speed Shootout** (`Phase 0` vs `Ground-Plane` vs `Pretrained Metric Depth` vs `Fused`). | Ideal-flow speed swing across wall widths `≤ 5%`; real 35×35-blur P90 segment-distance error reduced `≥ 20%`; City 6 km blurred Top-1 `≥ 82%`; False Lock Rate `≤ 3%`. |
| **Phase 2: Blur-Invariant Geometric Vision (`video_vo_v2`)** | **Weeks 2–4** · `~750–900 CU` · Colab + WSL2 | Informed by the 4-way shootout: cache sharp teachers (`UniDepthV2-L / MoGe-2` + `GeoCalib` + `OneFormer` on 250k–400k diverse frames) + ground-truth displacement targets; train blur-invariant **`GeoDepth-S`** (~50–70 MB FP16, $\sigma \in [0, 0.015W]$ blur + night/rain/FOV jitter); benchmark blur-adapted `SEA-RAFT-S` vs DIS; fuse ground-plane + depth-weighted translation (exact rotational reprojection) + **strictly causal 1D TCN/GRU refiner** outputting calibrated `(v±σv, ω±σω)` + probabilistic compound maneuvers. Expand `DRIFT-BENCH` to **200+ windows across 5+ unseen cities**. | Must beat Phase 1 on geographically held-out blurred cities (`≥ 20%` P90 distance error drop OR `≥ 3 pp` Top-1 lift); median aligned 10 s distance error `≤ 10%` (P90 `≤ 25%`); City 6 km blurred Top-1 `≥ 92%` / Top-5 `≥ 97%`; False Lock Rate `≤ 1%`. |
| **Phase 3: Country-Scale 3-Channel Retrieval & Stage 3 MAP** | **Weeks 4–7** · `~400–500 CU` · WSL2 Rust + Colab | Build streaming **Rust `driftgeist-compile`** (on WSL2 ext4) ingesting Geofabrik `.osm.pbf`: start with **Portugal** (~200k km), then **UK / California / Hong Kong / Singapore**. Build shared-geometry S2/H3 binary CSR + Roundabout Super-Nodes + turn restrictions + **Channel A** (Structural) + **Channel B** (Tile-Deduplicated Turn-Pair WAND) + **Channel C** (`GeoSeq` Turn-Aligned & Corridor Conformer trained on Colab with hard-negative mining → FAISS IVF-PQ64). Parallel Stage 2 verification on dynamic multi-ring tile halos + Stage 3 continuous MAP alignment (monotonic time warp, smooth $\delta_t$, $\gamma$) + logistic/isotonic calibration (`P_25, P_100, P_1000`). Build **OSM Geometric Ambiguity Atlas**. | Forced-seed Country Ideal Recall@1000 `≥ 99%`, Real Blurred Recall@1000 `≥ 95%`; Country Top-1 `≥ 84%` / Top-5 `≥ 92%` on predefined informative 3-min clips; Precision among declared `PINPOINT_LOCK` `≥ 99.5%`; warm retrieval+verify `< 2.5 s`. |
| **Phase 4: Continental → Worldwide Rollout & Qualification** | **Weeks 8–12+** · `~400–600 CU` · WSL2 + Mac | Measure exact Portugal + California + rural byte density before locking Planet index layout (`~25–60 GB` selective / `~60–180 GB` high-recall on WSL2 NVMe). Expand staged: `Portugal → Iberia → Europe → Europe+NA+East Asia → Planet`. Deploy `driftgeist-global-worker` on WSL2 Desktop accepting **5 KB motion packets** from Mac (`< 2 GB` Mac disk). Unlock **Frozen Sealed Test Vault** (350–500+ real multi-continent drives including Oxford LHT/night/rain, UrbanNav HK, Boreas snow, nuPlan, NATIX, curated global dashcams + adversarial grid/out-of-map drives). | Worldwide informative Recall@5000 `≥ 95%`; Planet blurred Top-1 `≥ 78–85%` / Top-5 `≥ 90–93%`; **False Lock Rate `< 0.5%`** (calibrated ECE `≤ 0.03`, binomial drive-level CI); warm worldwide search `< 15 s` (`< 250 ms` incremental 1 Hz update). |

---

## 4. Compute Split & 2,000 CU/Month Colab Budget

| Machine | Permanent Role | Disk / RAM Envelope |
|---|---|---|
| **Apple M4 Mac** | Interactive MapLibre UI, fail-closed local blur & VO, small LRU regional cache, thin client sending **5 KB motion JSON** to WSL2 Desktop | `≤ 2 GB` persistent cache, `≤ 4 GB` RAM |
| **Windows + WSL2 NVIDIA Desktop** | Rust `.osm.pbf` compiler, permanent global road graph & 3-channel retrieval server, `DRIFT-BENCH` real-video corpus & overnight autonomous eval loop. **Keep all code, datasets & mmap indices inside WSL Linux ext4 (`~/driftgeist`), NEVER `/mnt/c/`.** | `1–2 TB` NVMe workspace (`30–180 GB` serving index), `32–64 GB` RAM |
| **Google Colab (`2,000 CUs/month`)** | Parallel GPU-heavy teacher caching, blur-invariant `GeoDepth-S` distillation, flow/calibration ablations, and `GeoSeq` contrastive corridor training with hard-negative mining (zero persistent Mac clutter!) | Ephemeral Colab storage; export compact `ONNX` weights (`~50–70 MB`) back to WSL2/Mac |

### Monthly 2,000-CU Allocation Ceiling
| Workload | CU Ceiling | Notes |
|---|---:|---|
| 4-way depth/flow shootout & sharp-teacher pseudo-label caching | **250 CU** | `UniDepthV2-L / MoGe-2 + GeoCalib + OneFormer` on 250k–400k diverse frames |
| Blur-invariant `GeoDepth-S` distillation & architecture ablations | **500 CU** | Joint teacher + GT displacement supervision under `σ ∈ [0, 0.015W]` blur + night/rain |
| Blur-adapted flow (`SEA-RAFT-S`), FOV calibration & causal temporal fusion | **250 CU** | Strictly adoption-gated against Phase 1 classical ground-plane baseline |
| `GeoSeq` (Channel C) turn-aligned + corridor Conformer & hard-negative mining | **400 CU** | Multi-continent synthetic VO-noise trajectories → FAISS `IVF-PQ64` |
| Cloud-scale multi-continent `DRIFT-BENCH` & robustness sweeps | **200 CU** | Cross-camera, night, rain, extreme compression, & independent replication |
| Reserve buffer for Oracle-identified failure closures | **400 CU** | Unspent unless Oracle Attribution proves a neural bottleneck |
| **Total Monthly Ceiling** | **2,000 CU** | Log exact CU burn, GPU type, & delta-accuracy on every run |

---

## 5. Hands-Free Google Colab Setup (Zero Babysitting)

To let your WSL2 Desktop or Mac agent launch GPU training jobs, stream logs, and download ONNX weights **without you manually clicking Colab notebooks**:

### Recommended: Official Google Colab CLI + Antigravity Plugin (`google-colab-cli`, Linux/WSL2 & macOS only)
Run **once** inside your WSL2 terminal (or Mac):
```bash
# 1. Install google-colab-cli (via pipx or uv)
pipx install google-colab-cli   # or: uv tool install google-colab-cli

# 2. Trigger one-time OAuth2 login (no separate `colab login` command — any command like `colab usage` signs you in and prints your CU balance without spinning up a VM!)
colab usage

# 3. (Optional, recommended for Antigravity!) Install the official bundled `colab-operator` skill + Colab MCP server in one command (requires `uv`):
agy plugin install https://github.com/googlecolab/google-colab-cli
```
After that single OAuth approval, your agent runs headless GPU jobs end-to-end:
```bash
# Ephemeral job: spins up GPU, uploads train.py, trains, downloads weights, tears down VM (0 wasted CUs!)
colab run --gpu A100 train_geodepth.py --epochs 20

# Or persistent interactive session for rapid iteration:
colab new --gpu L4 -s driftgeist
colab exec -s driftgeist -f run_ablation.py
colab stop -s driftgeist
```

### Optional Upgrade: Official Colab MCP Server (`colab-mcp`)
Add to `~/.gemini/config/mcp_config.json` (on WSL2 or Mac, requires `uv`) to give Antigravity native tool-calling over Colab runtimes & notebooks:
```json
{
  "mcpServers": {
    "colab-mcp": {
      "command": "uvx",
      "args": ["git+https://github.com/googlecolab/colab-mcp"],
      "timeout": 30000
    }
  }
}
```
*(Pairing this with the official **Google Drive** plugin from the Antigravity Marketplace also lets the agent pull/verify large checkpoints saved to Drive automatically.)*

---

## 6. Autonomous Iteration Protocol (How Your Desktop Session Iterates Until Great)

Every change in your WSL2 `driftgueist` session follows a strict, automated scientific loop (`scripts/drift_bench.py`):
1. **Cache motion outputs** (`~3.7 MB/hr`) so matcher/retrieval iterations re-run across 200–500 videos in seconds without re-decoding video.
2. **Run paired challenger vs. frozen incumbent** on identical drives across `CLEAN`, `PRIVACY_BLUR` (`35×35 @ 480px`), and `EXTREME_STRESS`.
3. **Auto-trigger Oracle Diagnostics on every failure** (`GT yaw + GT dist` → `GT yaw + est dist` → `est yaw + GT dist` → `known region` → `forced seed` → `forced route`) to attribute failures cleanly to `LOCAL_DISTANCE_SCALE`, `ROTATION`, `INDEX_RECALL`, `ANCHOR_SELECTION`, `BEAM_PRUNING`, `MAP_TOPOLOGY`, or `INTRINSIC_AMBIGUITY`.
4. **Promote ONLY if:** statistically credible lift on primary metric + accepted `PINPOINT_LOCK` precision stays `≥ 99.5%` + zero regression on privacy/causality invariants + within latency/RAM budget.
5. **Never touch the Frozen Sealed Test Vault** until a Phase Exit Gate is ready!
