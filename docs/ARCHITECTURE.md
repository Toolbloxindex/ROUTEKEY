# DRIFTGEIST Architecture

DRIFTGEIST geolocates driving videos without GPS, EXIF coordinates, or HUD watermarks by extracting metric vehicle motion from pixels and matching the resulting trajectory shape against OpenStreetMap road networks.

## Pipeline Overview

```text
Driving Video (MP4 / MOV / WEBM / MKV)
   |
   +--> Stage 0: Hierarchical Geo-Prior (Auto Discovery mode)
   |      - StreetCLIP zero-shot visual ranking across 554 Geofabrik regions
   |      - Fused with VO driving-side cue (RHT / LHT) and optional user hint
   |      - Streams Geofabrik PBF -> Rust binary shard -> deletes raw PBF
   |
   +--> Stage 1: Hybrid Epipolar Visual Odometry (video_vo.py)
   |      - Zero-shot camera calibration: AnyCalib (hfov + radial k1) / DepthPro / aspect prior
   |      - Adaptive ego-hood, A-pillar, dashboard reflection, and bottom-16% HUD masking
   |      - Multithreaded SIFT + CUDA/MPS/CPU batched Lowe-ratio matching
   |      - Radial undistortion (cv2.undistortPoints) + USAC_MAGSAC Essential Matrix
   |      - Quadratic Ground-Plane Homography speed + FOE hill tracking
   |      - Automatic 3D Metric Depth fallback (Depth-Anything-V2) on sky-pitched cameras
   |      - Zero-download wide-dashcam rescue (alt_optics_vo at 91.5 deg, k1=-0.14)
   |
   +--> Stage 2: 3-Channel Hybrid Region Retrieval (retrieval.py)
   |      - Channel A: Rare structural anchors (roundabouts + spin, hairpins, tunnels)
   |      - Channel B / B2: Scale-invariant turn-pair & connected turn-triple inverted indices
   |      - Channel C: 32-D corridor curvature signatures in FAISS
   |      - Joint bidirectional continuous heading screening across million-edge shards
   |
   +--> Stage 3: Bidirectional Beam Search & Calibrated MAP Verification (matcher.py)
   |      - Forward & backward Numba JIT beams respecting OSM one-ways, turn restrictions, U-turns
   |      - Continuous monotonic heading DTW + Procrustes shape + local bend RMS + scale prior
   |      - Calibrated spatial posterior (P25, P100, P1000, N_eff modes, and null probability p_null)
   |      - Strict abstention gates (PINPOINT_LOCK / ROAD_IDENTIFIED / MULTI_MODAL_SYMMETRY / OUT_OF_MAP)
   |
   +--> Stage 3.5: Visual-Semantic & Watermark-Free OCR Reranking (visual_rerank.py)
          - StreetCLIP 4-class road posterior (highway / arterial / residential / rural)
          - RapidOCR in-scene street/route signs with strict HUD/GPS regex rejection
          - Never overrides geometric p_null or OUT_OF_MAP safety gates
```

## Key Design Invariants

- **Zero GPS / HUD Cheating:** Bottom 16-20% dashcam overlay strips are masked prior to VO and OCR, and `_HUD_REJECT_RE` strips GPS coordinates, speeds (`MPH`, `km/h`), dates, timestamps, and dashcam brand strings before any sign token is accepted.
- **Calibrated Abstention (`p_null`):** Every localization run computes an explicit null-hypothesis probability over the matched trajectory's shape error, local bend residuals, and scale consistency. Wrong-country regions abstain cleanly (0/27 false locks on the Luxembourg control shard).
- **Lean Local Storage:** Raw `.osm.pbf` extracts are compiled on the fly into compact memory-mappable binary shards by `rust/driftgeist-compile` and deleted immediately. Users can cap storage at 2 GB (Lean), 8 GB (Balanced), or 32 GB (Wide), prune caches by LRU, or delete any individual city map or regional shard from the UI.
- **Cross-Platform Execution:** Pure Python, PyTorch, OpenCV, ONNX Runtime, and Numba with native CUDA, Apple Silicon MPS, and CPU support (no custom CUDA C++ extensions).
