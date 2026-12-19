# DRIFTGEIST — Desktop / WSL2 Autonomous Execution Handoff

> **Purpose:** Self-contained handoff for the pinned `driftgueist` Antigravity session running inside **Windows + WSL2 (Linux + NVIDIA CUDA GPU)**.  
> **Source Plan:** Synthesized from 3-way independent planning & cross-examination (Coordinator Plan A + Gemini Neon XHigh Plan B + Codex `gpt-6.3-astra` xhigh Plan C).

---

## 1. Environment & Repo Transfer Checklist (Run First in WSL2)

> **CRITICAL WSL2 RULE:** Keep the entire repository, OSM `.osm.pbf` files, compiled mmap indices, and video datasets inside the **WSL2 native Linux ext4 filesystem (`~/driftgeist`) — NEVER under `/mnt/c/...`** (cross-OS I/O is 10–30× slower and degrades mmap performance).

### Step A — Unpack / Sync Phase 0 Codebase into WSL2
```bash
# Option 1 — If handed `driftgeist_wsl2_handoff.zip` directly:
mkdir -p ~/driftgeist && unzip -o driftgeist_wsl2_handoff.zip -d ~/driftgeist && cd ~/driftgeist

# Option 2 — Or clone from private GitHub repo:
gh repo clone Toolbloxindex/driftgeist ~/driftgeist && cd ~/driftgeist
```
*(Full 3-way cross-examined master plan is bundled in `docs/GLOBAL_MASTER_PLAN.md`, with raw independent plans & critiques in `docs/architecture_review/`.)*

### Step B — Bootstrap WSL2 Linux + CUDA + Rust + Python + Colab CLI
```bash
# 1. Verify WSL2 GPU, CPU, RAM, NVMe space (report exact specs to user!)
uname -a && nvidia-smi && lscpu | head -n 20 && free -h && df -h ~

# 2. System deps (ffmpeg, build tools, Rust toolchain for Phase 3 osmpbf compiler)
sudo apt-get update && sudo apt-get install -y ffmpeg build-essential pkg-config libssl-dev git curl pipx
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# 3. Python venv inside ~/driftgeist
cd ~/driftgeist
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy numba opencv-python-headless fastapi uvicorn python-multipart requests pytest

# 4. Verify baseline Phase 0 tests pass (expect 13/13 PASS)
.venv/bin/pytest -v

# 5. Hands-free Google Colab CLI (Linux/WSL2 & macOS only; first command like `colab usage` triggers one-time browser OAuth2 login and prints your CU balance)
pipx install google-colab-cli   # or: uv tool install google-colab-cli
colab usage

# 6. (Optional) Official Antigravity Colab plugin (installs `colab-operator` skill + Colab MCP server; requires `uv`)
agy plugin install https://github.com/googlecolab/google-colab-cli
```

---

## 2. Current Phase 0 Codebase Map & Verified Baseline

```text
driftgeist/
├── run.py                       # Launches FastAPI server (default port 8780)
├── pyproject.toml               # pytest config
├── driftgeist/
│   ├── video_vo.py              # DIS optical flow + RANSAC Essential Matrix + lower-road speed proxy + 35x35 blur
│   ├── osm_graph.py             # Overpass/Nominatim loader (3-6 km box), ENU projection, .npz cache
│   ├── matcher.py               # Numba-JIT Turn-Anchored Beam Search + causal pre-anchor + Procrustes + 1 Hz timed_points
│   ├── server.py                # FastAPI endpoints: /api/status, /api/map/load, /api/stress-test, /api/locate-video
│   └── web/
│       ├── index.html           # MapLibre GL JS v4 UI + Live Pinpoint Telemetry HUD
│       ├── styles.css
│       └── app.js               # Particle collapse playback + pulsing directional vehicle beacon + progressive trail
└── tests/
    ├── test_osm_and_matcher.py  # 4 unit tests
    └── test_video_vo.py         # 9 unit tests (including 35x35 blur yaw & stop/tunnel/roundabout tests)
```

### Verified Phase 0 Empirical Numbers (Do Not Regress!)
- `pytest -v`: **13/13 passed**.
- **Synthetic Lisbon 3 km (539 km roads, +15% speed bias, 4°/s yaw noise):** `~75%` Top-1 (`0.19 m – 6.6 m` error), `~1–2 s` solve.
- **Real 3-minute Lisbon YouTube clip (`lisbon_10m_to_13m.mp4`, ~1.4 km, 3 roundabouts + railway viaduct) on `Parque das Nações 6.0 km` (1,193 km / 22,209 edges):**
  - `#1` exact 7-street route (`1,393.7 m`): `Praça José Queirós → Rua João Pinto Ribeiro → Avenida da Boa Esperança → Praça do Venturoso → Avenida da Boa Esperança → Rotunda dos Vice-Reis → Avenida da Boa Esperança`.
  - Overall share `41.3%` vs `#2` `Alameda dos Oceanos` (`985 m`, `38.5%`); live causal local confidence `86.9%` at `t=133–180s`.
  - Yaw error was strong (`< 3°` drift over 50 s straight); speed had **~2.1× local swings** (open viaduct `5.7 m/s` vs palm-tree street `13.5 m/s`).

---

## 3. Immediate Phase 0.5 Release-Blocking Bugs (Fix First — 0 Colab CUs!)

All 7 defects below were empirically verified in our 3-way audit. **Fix and write regression tests for ALL of them BEFORE touching neural models or global indexing:**

1. **Incomplete-Path `100% LOCKED` Bug (`driftgeist/matcher.py` lines ~1740–1745):**
   - When `out_cnt == 0`, beam loop breaks early and refines partial histories, stretching a 75 m route across a 400 m / 40 s clip and reporting `100% LOCKED`.
   - **Fix:** Track exact step/time coverage per beam; reject or mark `OUT_OF_MAP / UNMATCHED` whenever trajectory coverage `< 95%`; add unit test with an 80 m edge + 400 m trajectory asserting **zero** `LOCKED` output.
2. **Fixed `MAX_HIST_EDGES = 128` Silent Truncation (`driftgeist/matcher.py` line ~33):**
   - **Fix:** Replace `b_hist[N, 128]` array copying with a flat step-indexed parent-pointer arena `(parent_idx[k, i], edge_id[k, i])` — removes length cap and cuts memory bandwidth ~60×.
3. **Fail-Open Privacy Mode (`driftgeist/server.py` lines ~545–554, 669–676):**
   - **Fix:** When `privacy_blur=True`, NEVER fall back to serving `input.*`; validate the blurred preview exists and is non-empty or return HTTP 500; auto-delete raw uploads immediately after VO extraction (configurable retention off by default).
4. **Live-Mode Future Leakage (6 places across `video_vo.py`, `matcher.py`, `app.js`):**
   - **Fix:** Split inference contract explicitly into `LIVE` (strictly causal: zero clip-wide median rescaling, zero centered smoothing, zero lookahead steps, zero retrospective candidate interpolation), `FIXED_LAG` (disclosed short delay), and `OFFLINE` (best retrospective reconstruction). Add automated **prefix-invariance test**: identical video prefixes with different suffixes MUST produce bit-for-bit identical `LIVE` outputs!
5. **Symmetric Route Evaluation Metric (`driftgeist/matcher.py:evaluate_route_match_error` & `server.py:469–472`):**
   - Current one-way nearest-point error hides extra false detours.
   - **Fix:** Require bidirectional directed-route overlap `≥ 90%`, endpoint error `≤ 25 m`, and temporal coverage `≥ 95%`.
6. **Unpropagated Epipolar Rotation + `2.08×` Horizontal Wall-Width Speed Bug (`driftgeist/video_vo.py` lines ~400–425, 685–829):**
   - Analytical perfect-flow probe proved `exp_x` causes `23.4 m/s (3m walls) → 14.8 m/s (5m walls) → 7.1 m/s (open sides)` at constant `10 m/s`, AND updated Essential-Matrix `dtheta` wasn't propagated back into speed!
   - **Fix:** Estimate full 3-DoF rotation first, compensate 2D flow via exact rotational reprojection, remove `exp_x` & clip-wide `10.5 m/s` median overwrite, implement pitch/roll-aware **quadratic ground-plane homography** (`y_dot = (v/h) * (y - y_foe)*(y - y_horizon)`).
7. **`±38°` Straight-Road Anchor Flooding (`driftgeist/matcher.py` lines ~1515–1610) & OSM Legality (`osm_graph.py`):**
   - A `35°` anchor with `±38°` tolerance floods `51.8%` of anchors with `< 5°` straight roads, dropping >50% of valid anchors at 6 km scale!
   - **Fix:** Enforce same-sign / minimum-turn floor when target `|turn| ≥ 22°`; fix `junction=circular` (not forced one-way), parse OSM `Relation:restriction` (`no_*`/`only_*`/via-way), prevent missing-node filtering from bridging disconnected edges.

---

## 4. Executable Phased Roadmap & Hard Go/No-Go Gates

> **Compute Budget:** `2,000 Google Colab CUs/month` + WSL2 NVIDIA Desktop + Mac M4 (`< 2 GB` cache).  
> **Rule:** Never advance to the next phase until the current phase's **Exit Gate** passes on `DRIFT-BENCH`.

### Phase 0.5 (Days 1–4 | 0 CU) — Correctness, Privacy & `DRIFT-BENCH` v0
- [ ] Fix Bugs #1–#5 above + add automated unit tests (`test_no_incomplete_false_lock`, `test_privacy_fail_closed`, `test_live_prefix_invariance`, `test_symmetric_eval`).
- [ ] Build `scripts/drift_bench.py` ("The Truth Engine") with:
  - **50 real GT driving windows** (strictly multi-minute continuous drives: `KITTI Raw` e.g. `2011_10_03_drive_0027_sync`, `2011_09_30_drive_0028_sync`, `2011_10_03_drive_0042_sync`; `Boreas` e.g. `boreas-2020-11-26-13-58`; `UrbanNav HK` `Medium-Urban-1`, `Deep-Urban-1`, `Tunnel-1`; `comma2k19`; plus Lisbon dev clips & 15 adversarial/out-of-map negative clips). *(Note: `nuScenes` ~20s & `Argoverse 2` ~15s are for VO/short-window training only — never stitch unrelated scenes into fake 3-min drives!)*
  - Canonical paired evaluation: `CLEAN` vs `PRIVACY_BLUR` (`35×35` at `480px` width, resolution-normalized `σ = 0.012*W`).
  - **Automated 4-Pass Oracle Failure Attribution:** (`GT yaw + GT dist` | `GT yaw + est dist` | `est yaw + GT dist` | `known region / forced seed`) logging machine-readable root-cause buckets per clip.
- **Exit Gate 0.5:** `0` incomplete false locks, `0` privacy fallbacks, `0` live prefix-invariance failures, baseline Oracle report logged.

### Phase 1 (Weeks 1–2 | 0 CU) — Classical Physics + Multi-Anchor Matcher + 4-Way Blurred Speed Shootout
- [ ] Fix Bugs #6–#7: rotation-first exact reprojection, quadratic pitch/roll ground-plane homography, `(A_net = ∫κ ds, A_abs = ∫|κ| ds)` compound chicane/maneuver detector (probabilistic roundabout vs S-bend hypotheses — no hard Boolean drops!).
- [ ] Upgrade `osm_graph.py`: **Roundabout Super-Nodes** (including untagged geometric traffic circles, storing arm-to-arm chicane & exit descriptors) + **dual-carriageway composite turns** (`< 28 m` link edges).
- [ ] Upgrade `matcher.py`: Top-3 information-gain **multi-anchor symmetric bidirectional beam** + continuous starting positions on long edges + continuous scale tracking (eliminate 2% scale-clone dedup waste) + soft penalized one-way error tolerance.
- [ ] **Run the Crucial 4-Way Blurred Speed Shootout** on identical `35×35`-blurred drives (using WSL2 GPU / Colab):
  1. Phase 0 baseline
  2. Corrected classical ground-plane homography
  3. Pretrained metric depth (`UniDepthV2-ViT-S` / `MoGe-2` / `Metric3D v2`) + static-masked Tukey-IRLS
  4. Fused ground-plane + depth-weighted translation
- **Exit Gate 1:** Ideal-flow speed swing `≤ 5%`; real blurred P90 10 s segment-distance error reduced `≥ 20%`; City 6 km blurred Top-1 `≥ 82%`; False Lock Rate `≤ 3%`.

### Phase 2 (Weeks 2–4 | ~750–900 CU on Colab) — Blur-Invariant `GeoDepth-S` & Causal Temporal Refiner (`video_vo_v2`)
- [ ] **Only keep neural components that beat Phase 1 on unseen blurred cities (`≥ 20%` P90 distance error drop OR `≥ 3 pp` Top-1 lift)!**
- [ ] Cache sharp teachers (`UniDepthV2-L / MoGe-2` + `GeoCalib` + `OneFormer` dynamic/road/sky/ego masks) on 250k–400k diverse driving frames on Colab (~250 CU).
- [ ] Distill compact blur-invariant **`GeoDepth-S`** (~50–70 MB FP16 ONNX, trained under `σ ∈ [0, 0.015W]` blur + FOV/crop/night/rain augmentation) supervised jointly by **teacher geometry AND real GT displacement/velocity** (prevents shared depth-scale bias!) (~500 CU).
- [ ] Benchmark blur-adapted `SEA-RAFT-S` vs DIS flow; train **strictly causal 1D TCN/GRU refiner** (~1–2 MB ONNX, geometric features ONLY — zero raw RGB shortcuts!) outputting calibrated `(v±σv, ω±σω)` + probabilistic compound maneuvers (~250 CU).
- [ ] Expand `DRIFT-BENCH` to **200+ real windows across ≥ 5 unseen cities** (keeping strict geographic holdouts + separate `Calibration` and `Sealed Test Vault` partitions!).
- **Exit Gate 2:** Median aligned 10 s distance error `≤ 10%` (P90 `≤ 25%`); intra-clip P90/P10 `≤ 1.25×`; City 6 km blurred Top-1 `≥ 92%` / Top-5 `≥ 97%`; False Lock Rate `≤ 1%`.

### Phase 3 (Weeks 4–7 | ~400–500 CU + WSL2 Rust) — Country-Scale 3-Channel Hybrid Retrieval + Stage 3 MAP
- [ ] Build streaming **Rust `driftgeist-compile`** (on WSL2 ext4) ingesting Geofabrik `.osm.pbf` (start with **Portugal**, then **UK / California / Hong Kong / Singapore**):
  - Shared-geometry S2/H3 binary CSR tiles + OSM turn restrictions + `junction=circular` + **Roundabout Super-Nodes** + dual-carriageway composite turns.
  - **Channel A:** Structural Anchor Index (roundabouts, tunnels, hairpins + 1/2-hop neighbors).
  - **Channel B:** Tile-Deduplicated Turn-Pair WAND Inverted Index (quantized signed angles + log-distance + curvature codes, IDF/BM25-weighted).
  - **Channel C:** Turn-Aligned + Continuous-Corridor Contrastive 1D Conformer (`GeoSeq`, trained on Colab with real VO noise & hard-negative mining, ~400 CU) → FAISS `IVF-PQ64`.
- [ ] Parallel Stage 2 verification over Top-300–1,000 retrieved tiles with **dynamic multi-ring halos** (sized to clip distance, never hardcoded 1-ring!).
- [ ] Stage 3 **Continuous MAP Alignment** (monotonic time-warping DP, smooth local drift $\delta_t$, bounded FOV gain $\gamma$, out-of-map rejection) + logistic/isotonic calibration (`P_25, P_100, P_1000`, `N_eff = e^H`, `MULTI_MODAL_SYMMETRY` detection).
- [ ] Generate the **OSM Geometric Ambiguity Atlas** (Lisbon vs Manhattan vs Phoenix vs Tokyo vs motorways).
- **Exit Gate 3:** Forced-seed Country Ideal Recall@1000 `≥ 99%`, Real Blurred Recall@1000 `≥ 95%`; Country Top-1 `≥ 84%` / Top-5 `≥ 92%` on informative 3-min clips; Precision among declared `PINPOINT_LOCK` `≥ 99.5%`; warm retrieval+verify `< 2.5 s`.

### Phase 4 (Weeks 8–12+ | ~400–600 CU + WSL2) — Continental → Worldwide Expansion & Sealed Qualification
- [ ] Measure real compiled byte density on Portugal + California + rural extract to lock exact Planet index parameters (expected serving envelope: **`~25–60 GB`** selective / **`~60–180 GB`** high-recall on WSL2 NVMe).
- [ ] Progressive expansion: `Portugal → Iberia → Europe → Europe + North America + East Asia → Planet Earth`.
- [ ] Deploy `driftgeist-global-worker` on WSL2 Desktop (over Tailscale/LAN) accepting **5 KB encrypted motion packets** from the M4 Mac UI (`< 2 GB` Mac footprint).
- [ ] Unlock **Frozen Multi-Continent Sealed Test Vault** (`350–500+` real drives including Oxford RobotCar LHT/night/rain, UrbanNav HK, Boreas snow, nuPlan, UQ St Lucia, NATIX, global YouTube dashcams + adversarial/grid/out-of-map controls).
- **Exit Gate 4:** Worldwide informative Recall@5000 `≥ 95%`; Planet blurred Top-1 `≥ 78–85%` / Top-5 `≥ 90–93%`; **False Lock Rate `< 0.5%`** (calibrated ECE `≤ 0.03`); warm global search `< 15 s` (`< 250 ms` incremental 1 Hz update).

---

## 5. First Command for the WSL2 `driftgueist` Session

Once the repo is synced to `~/driftgeist` in WSL2, start the pinned session with:
> *"Read `HANDOFF_DESKTOP.md` completely. First run Step B (hardware check + `.venv` + `pytest -v`), report my Desktop GPU/CPU/RAM/NVMe specs, then immediately begin **Phase 0.5** (fixing Bugs #1–#5 and building `scripts/drift_bench.py` with the 4-pass Oracle Failure Attribution harness)."*
