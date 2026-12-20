# ROUTEKEY

**Global GPS-free driving video geolocation from OpenStreetMap road geometry.**

[![CI](https://github.com/Toolbloxindex/routekey/actions/workflows/ci.yml/badge.svg)](https://github.com/Toolbloxindex/routekey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

ROUTEKEY takes any clean driving video (dashcam, smartphone, or action camera) with **zero GPS, zero EXIF coordinates, and zero HUD watermark reading**, extracts metric vehicle motion from pixels, and pinpoints the exact route on OpenStreetMap. It works globally across right-hand and left-hand traffic, runs locally on **macOS Apple Silicon (MPS)**, **Linux (CUDA)**, and **CPU**, and never requires downloading multi-gigabyte global map dumps up front.

![ROUTEKEY v1.0.0 live localization on 477,406-edge Karlsruhe regional shard](docs/assets/hero_karlsruhe_match.png)

> **Demo video (14s accelerated playback, Dark vector + Satellite view):** [`docs/assets/routekey_demo.mp4`](docs/assets/routekey_demo.mp4) (`PINPOINT LOCK 99.8%`, `3.1 m` symmetric error, `100.0%` overlap over 477,406 road edges)

---

## Highlights

- **Zero-Clue Worldwide Auto Discovery:** Drop a driving clip with no location hint. A hierarchical StreetCLIP geo-prior ranks 554 Geofabrik regions worldwide (fused with detected driving side and optional user hints), streams only the top candidate extract, compiles it locally with a native Rust PBF compiler, deletes the raw `.osm.pbf`, and stops as soon as a calibrated geometric lock is verified.
- **Zero-Shot Optical Calibration + Radial Undistortion:** Automatically estimates horizontal FOV and radial barrel distortion (`k1`) from keyframes via `AnyCalib` / `DepthPro` (with a zero-download `aspect_prior` + wide-dashcam `alt_optics_vo` rescue for lean Mac/CPU setups).
- **Hybrid Epipolar Visual Odometry:** Combines multithreaded SIFT, CUDA/MPS/CPU batched Lowe-ratio matching, `USAC_MAGSAC` Essential Matrix rotation, adaptive ego-hood and HUD masking, quadratic Ground-Plane Homography speed with FOE hill tracking, and automatic 3D metric depth fallback (`Depth-Anything-V2`) on sky-pitched phone mounts.
- **Million-Edge Retrieval & Calibrated Abstention:** A 3-channel hybrid retrieval engine (structural anchors, scale-invariant turn pairs/triples, and FAISS corridor curvature signatures) feeds a Numba JIT bidirectional beam verifier with explicit null-hypothesis probability (`p_null`), achieving **0/27 (0.0%) wrong-country false locks**.
- **Watermark-Free Visual Reranking (Stage 3.5):** Fuses StreetCLIP 4-class road context (`highway`, `arterial`, `residential`, `rural`) and in-scene street-sign OCR (strictly rejecting dashcam HUD overlays, GPS strings, speeds, dates, and brands) without ever overriding geometric safety gates.
- **Lean Local Storage Control:** Choose between `Lean` (<= 2 GB), `Balanced` (<= 8 GB), or `Wide` (<= 32 GB) storage budgets, prune caches by LRU, or delete individual cached city maps and regional shards right from the UI.

<details>
<summary>More screenshots (Dark basemap match, Auto Discovery, Manual Map management)</summary>

![Dark vector basemap PINPOINT LOCK](docs/assets/hero_dark_match.png)
![Auto Discovery workbench](docs/assets/hero_auto_discovery.png)
![Manual Map and Installed Maps management](docs/assets/hero_manual_maps.png)

</details>

---

## Quick Start

### Prerequisites

- Python 3.11+
- `ffmpeg` (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian)
- Optional: Rust toolchain (`cargo`) if you want to compile large country/state Geofabrik `.osm.pbf` shards locally

### Install and Run (macOS & Linux)

```bash
git clone https://github.com/Toolbloxindex/routekey.git
cd routekey

python3 -m venv .venv
source .venv/bin/activate

# Core + neural acceleration (CUDA on Linux, Metal MPS on Apple Silicon, or CPU)
pip install -e ".[neural]"

# Launch the web workbench (opens http://127.0.0.1:8780)
routekey --port 8780
# or: python run.py --port 8780
```

Want a lighter CPU-only install with zero neural weights downloaded?

```bash
pip install -e .
routekey --port 8780
```

Want optional neural radial lens calibration (`AnyCalib`, ~1.2 GB cached on first use) for heavily barrel-distorted wide-angle dashcams and GoPros?

```bash
pip install -e ".[calibration]"
```

Want country/state Geofabrik shard compilation (needed for Worldwide Auto Discovery)? Build the included Rust PBF compiler once (~20 seconds):

```bash
cd rust/routekey-compile
cargo build --release
cd ../..
```

---

## Try It Yourself: Sample Driving Videos

Every sample clip below has **all GPS, EXIF, and audio metadata stripped** and is hosted on the [`v1.0.0` GitHub Release](https://github.com/Toolbloxindex/routekey/releases/tag/v1.0.0) so `git clone` stays lightweight. Every clip has been verified end to end in both **Auto Discovery** and **Manual Map** modes (pure `Auto` FOV, default settings).

| Sample Video (Direct Download) | Size | Location & Camera | Auto Discovery | Manual Map |
|---|---:|---|---|---|
| **[`sample_lisbon_portugal.mp4`](https://github.com/Toolbloxindex/routekey/releases/download/v1.0.0/sample_lisbon_portugal.mp4)** | 96 MB | Lisbon, Portugal (RHT, sky-pitched smartphone, 180s) | **Zero clue** (`Balanced` or `Lean`): ranks `#1 portugal` (2.38M edges), **`PINPOINT_LOCK`** (`p_null=0.0037`, Avenida da Boa Esperanca) | City `38.77, -9.10` (`4.0 km`) or `Portugal` shard: **`PINPOINT_LOCK`** (`p_null=0.0003`) |
| **[`sample_karlsruhe_city_germany.mp4`](https://github.com/Toolbloxindex/routekey/releases/download/v1.0.0/sample_karlsruhe_city_germany.mp4)** | 25 MB | Karlsruhe, Germany (RHT, KITTI Raw `2011_10_03_drive_0027`, CC BY-NC-SA 3.0) | **Zero clue** (`Balanced` or `Lean`): ranks `#1 baden-wuerttemberg` (2.1M edges), **`PINPOINT_LOCK`** (`4.1 m` error, Feldbergplatz) | City `Karlsruhe` (`4.0 km`): **`PINPOINT_LOCK`** (`4.9 m` error, `p_null=0.0004`) |
| **[`sample_karlsruhe_loop_germany.mp4`](https://github.com/Toolbloxindex/routekey/releases/download/v1.0.0/sample_karlsruhe_loop_germany.mp4)** | 30 MB | Karlsruhe, Germany (RHT, KITTI Raw `2011_09_30_drive_0033`, clip from demo video, CC BY-NC-SA 3.0) | **Zero clue** (`Balanced` or `Lean`): ranks `#1 baden-wuerttemberg` (2.1M edges), **`PINPOINT_LOCK`** (`13.4 m` error, Rehbuckel) | Regional shard `Regierungsbezirk Karlsruhe` (477k edges): **`PINPOINT_LOCK`** (`3.1 m` symmetric error, `100.0%` overlap) |
| **[`sample_cheshire_uk_lht.mp4`](https://github.com/Toolbloxindex/routekey/releases/download/v1.0.0/sample_cheshire_uk_lht.mp4)** | 43 MB | Cheshire, United Kingdom (LHT, wide-angle dashcam, UK-Road-DashCam `002`, MIT) | Region hint `Cheshire` (`Lean`): **`ROAD_IDENTIFIED`** (`93.5%`, `23.0 m` error, Brydson Crescent) | City `53.09, -2.44` (`4.5 km`) or `Cheshire` shard: **`ROAD_IDENTIFIED`** (`23.0 m` error) |

> **Tip for quick testing:** For the fastest first run without building the Rust PBF compiler, switch to **Manual Map**, type **`Karlsruhe`** (`4.0 km`), click **Load City**, and drop in `sample_karlsruhe_city_germany.mp4` (25 MB). To test full zero-clue **Auto Discovery**, build `rust/routekey-compile` once and drop in `sample_lisbon_portugal.mp4` or `sample_karlsruhe_city_germany.mp4` with no hint at all.

---

## Benchmark Results (v1.0.0)

All evaluations below use **pure `Auto` FOV (zero ground-truth camera metadata)**, **zero GPS/HUD inputs**, and real driving videos across Germany (KITTI Raw, RHT), California (comma2k19, RHT), the United Kingdom (UK-Road-DashCam, LHT wide-angle dashcam), and Portugal (sky-pitched smartphone mount).

A route passes when top-1 symmetric route error is `<= 30 m` and bidirectional route overlap is `>= 70%`. "Oracle-solvable" denotes drives that pass when feeding clean ground-truth GPS/IMU speed and yaw into the map matcher (filtering out geometrically ambiguous straight highways with no turns).

| Benchmark Suite | Pass (Oracle-Solvable) | Pass (All Drives) | Regional / National Shard | Wrong-Country False Locks (Luxembourg 102k) |
|---|---:|---:|---|---:|
| **Primary** (4 KITTI, 2 SF/DC, 2 UK LHT) | **8 / 8 (100.0%)** | 8 / 8 (100.0%) | Karlsruhe 477k: **4/4 (100%)**; BW 2.1M: **3/4 (75%)** | **0 / 8 (0.0%)** |
| **Held-Out Suite A** (2 KITTI, 2 SF, 2 UK LHT) | **3 / 4 (75.0%)** | 3 / 6 (50.0%) | | **0 / 6 (0.0%)** |
| **Blind Final Suite** (2 KITTI, 2 SF, 2 UK LHT) | **3 / 3 (100.0%)** | 3 / 6 (50.0%) | Karlsruhe 477k (`0018`): **PASS (3.4 m)** | **0 / 6 (0.0%)** |
| **Combined 20-Drive Benchmark** | **14 / 15 (93.3%)** | 14 / 20 (70.0%) | UK Cheshire wide dashcams: **6/6 (100%)** | **0 / 20 (0.0%)** |
| **Zero-Peek Blind Suite** (7 brand-new unseen drives, run cold) | **2 / 4 (50.0%)** | 2 / 7 (28.6%) | `2011_10_03_0027`: **2.5 m City / 2.6 m KA477k / 2.4 m BW2.1M** | **0 / 7 (0.0%)** |
| **All 27 Real-World Drives Combined** | **16 / 19 (84.2%)** | 16 / 27 (59.3%) | | **0 / 27 (0.0%)** |
| **Lisbon 180s Real Smartphone Video** (sky-pitched) | **PINPOINT_LOCK** | | City 4 km: **100.0%**; Portugal 2.38M: **99.6%** (`p_null=0.0037`) | |
| **Zero-Download Mac/CPU Mode** (`aspect_prior` + `alt_optics_vo`) | **5 / 5 (100.0%)** | 5 / 5 (100.0%) | Tested on `uk_002`, `uk_003`, `uk_004`, `comma_sf`, `0027` | |

- **Speed:** Warm end-to-end VO + visual context takes **20.5 to 38.6 s** per 2-3 minute video on an RTX 3070 (`1.81 GB` steady VRAM).
- **Reproducible artifacts:** Full per-drive JSON outputs live in [`benchmarks/results/`](benchmarks/results/).

### Known Limitations (Honest Assessment)

- **Straight or single-bend highways:** Clips with zero or one gentle curve (for example, `uk_cheshire_131402_009`, a 3.5 km 85 km/h rural road with no discrete turns) lack geometric uniqueness; 8 of 27 benchmark drives are ambiguous even under Oracle GPS.
- **Dense fog behind co-moving traffic:** Heavy fog combined with co-moving lead vehicles can wash out asphalt texture (`comma2k19_ho_2018_07_29_s27_28`).
- **High-speed sweeping motorways with wide lenses:** Small focal-length underestimation on 100+ km/h sweeping dual-carriageways (`uk_cheshire_131702_010`, 49.5% partial overlap) can attenuate gradual curve angles.
- **Large country shards:** Initial PBF download and Rust compilation time scales with Geofabrik extract size (seconds for Luxembourg/Karlsruhe, a few minutes for Portugal/Baden-Wuerttemberg).

---

## Architecture & Development

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for a full breakdown of Stages 0 through 3.5, and [`CONTRIBUTING.md`](CONTRIBUTING.md) for development and testing instructions.

```bash
# Run the full CPU test suite (42 tests)
CUDA_VISIBLE_DEVICES="" pytest -v tests/
```

---

## Ethics, Privacy & Responsible Use

ROUTEKEY was built as a computer-vision and spatial-privacy research project demonstrating how much location information is embedded purely in turn geometry and road kinematics, even when GPS metadata and video overlays are stripped.

- All dashcam HUD regions and GPS/timestamp/speed strings are strictly masked and rejected by design.
- Uploaded raw videos are cleaned up automatically after preview generation.
- Please use ROUTEKEY responsibly for open-source geospatial research, dashcam archiving, privacy-risk auditing, and lawful verification workflows.

---

## Author & License

Created by **Tomás Correia** ([Toolbloxindex](https://github.com/Toolbloxindex)).  
Released under the [MIT License](LICENSE).
