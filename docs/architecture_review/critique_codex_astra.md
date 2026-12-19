# DRIFTGEIST — Cross-Examination Verdict

**Winner: Plan B's hybrid perception and retrieval architecture, combined with Plan C's correctness guarantees and Plan A's aggressive experimentation strategy.**

Plan B has the highest architectural upside. It also makes the most unjustified performance claims. Plan C is more defensible scientifically but unnecessarily conservative about neural experimentation and infrastructure. Plan A is the fastest route to a compelling prototype, with significant weaknesses in worldwide retrieval coverage.

With **2,000 CUs/month and a dedicated NVIDIA desktop**, I would materially change my original recommendations.

---

# 1. Plan B — Gemini Neon XHigh

## 1.1 GeoDepth-S versus classical ground-plane homography

**Verdict: Adopt Plan B's hybrid approach immediately. Retain both estimators.**

Gemini correctly identified the dominant weakness in my classical-first recommendation.

On featureless viaducts, wet asphalt, glare, and heavily blurred roads, a mathematically correct ground-plane estimator can become practically unobservable. Without image gradients, optical flow cannot reliably recover translation.

Plan B exploits additional static geometry, including barriers, walls, curbs and trees. That is precisely what DRIFTGEIST needs.

My earlier perfect-flow experiment established that the existing estimator produces 14.81 versus 7.11 m/s at identical true speed. Depth compensation directly addresses that dependency.

However, Gemini substantially overstates what depth can guarantee.

For rotationally compensated flow,

\[
f_i \approx \frac{v\Delta t}{Z_i}r_i
\]

If predicted depth is systematically biased,

\[
\hat Z_i=1.3Z_i
\quad\Rightarrow\quad
\hat v\approx1.3v
\]

Tukey-IRLS rejects inconsistent measurements. It cannot remove a shared 30% depth-scale bias.

Additional weaknesses:

- Dense pixels are spatially correlated observations.
- Rotation-estimation errors contaminate translation.
- Depth interpolation across keyframes requires motion-aware reprojection and occlusion handling.
- Semantic vehicle masks cannot establish whether a vehicle is moving.
- Gravity direction and road-plane normal differ on slopes and banked roads.
- Sharp-teacher distillation cannot reconstruct geometric information genuinely destroyed by blur.
- The rotational Jacobian is a first-order approximation. Use exact rotational reprojection for larger frame-to-frame rotations.

### Winning implementation

Run three complementary estimators:

| Estimator | Primary responsibility |
|---|---|
| Ground-plane homography | Stable relative translation on textured roads |
| Depth-weighted static-scene solver | Translation using roadside geometry |
| Causal temporal residual network | Correct systematic biases and estimate uncertainty |

Fuse them using shared-error-aware uncertainty estimation. Include a persistent latent depth-scale state and explicitly detect disagreement.

Train against real reference displacement and velocity alongside teacher supervision. Otherwise the student inherits its teachers' systematic errors.

**GeoDepth-S is an excellent experiment. Its proposed accuracy remains unproven.**

The published [UniDepthV2 ViT-S checkpoint](https://huggingface.co/lpiccinelli/unidepth-v2-vits14) has 34.2 million parameters, approximately 68.4 MB in FP16 before additional heads. A custom 25-million-parameter student can reach 50 MB. The proposed 15 ms M4 latency requires profiling. Review the [UniDepth license](https://github.com/lpiccinelli-eth/UniDepth/blob/main/LICENSE) before commercial deployment.

## 1.2 Worldwide storage — Reconciliation

**Gemini undercounts. I overprovisioned. Neither estimate constitutes measured planet-scale storage.**

Using Gemini's own assumptions of 150 million nodes and 300 million directed edges, in decimal GB:

| Graph component | Calculation | Size |
|---|---|---:|
| Coordinates | 150M × 8 B | 1.20 GB |
| Forward CSR offsets | 150M × 4 B | 0.60 GB |
| Directed edge records | 300M × 10 B | 3.00 GB |
| Geometry offsets | 300M × 4 B | 1.20 GB |
| Shape points | 300M × 2.5 × 4 B | 3.00 GB |
| Reverse CSR | 150M × 4 + 300M × 4 B | 1.80 GB |
| **Subtotal** | | **10.80 GB** |

Gemini's declared eight-byte edge actually contains nine bytes of listed fields, or ten with its proposed 16-bit metadata.

The subtotal excludes restrictions, cross-tile references, compound maneuvers, partition directories, update identifiers and exceptional geometry.

The bigger uncertainty is **edge cardinality**.

Gemini assumes four directed edges per physical road kilometer. I measured 18.61 in Parque das Nações and 20.49 in Shibuya. Urban density cannot be extrapolated worldwide, but Gemini's four also requires empirical validation.

### Retrieval indexes

| Component | Gemini | Corrected assessment |
|---|---:|---|
| Structural | 0.32 GB | Plausible with aggressive packing |
| Turn-pair postings | 3.8 GB | Plausible if 1B deduplicated postings is verified |
| Corridor FAISS | 2.6 GB | 2.88 GB minimum for 40M PQ64 vectors including IDs |
| Graph | 9.5 GB | 10.8 GB under stated layout before additional records |

[FAISS documents](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) IVF-PQ storage as code bytes plus eight bytes per vector.

**The corridor coverage assumption is the real problem.**

Assuming 120M directed kilometers, indexing both 400 m and 1,000 m windows at 50% overlap requires approximately:

\[
120M/0.2+120M/0.5=840M\text{ vectors}
\]

At 72 bytes/vector, that is **60.48 GB**.

Forty million windows are reasonable for selected informative corridors. They cannot exhaustively cover both scales worldwide.

My Plan C overcounted by budgeting individual transition-level postings, conservative graph storage and broad corridor coverage. Tile deduplication and shared geometry are genuine improvements.

### Revised storage recommendation

| Deployment | Planning envelope |
|---|---:|
| Aggressively compressed, selective worldwide index | 25–60 GB |
| High-recall worldwide serving system | 60–180 GB |
| Broad multiscale coverage and auxiliary indexes | 150–300+ GB |
| Desktop build workspace | 1–2 TB NVMe |

These are provisional capacity budgets. Compile Portugal, California, and a rural region before forecasting Earth.

Reject the 35-minute Planet compilation promise until benchmarked.

## 1.3 Geographic architecture — Gemini's strongest contributions

| Proposal | Verdict |
|---|---|
| Roundabout super-nodes retaining original geometry | **Mandatory** |
| Arm-to-arm traversal descriptors | **Mandatory** |
| Dual-carriageway composite turns | **Mandatory** |
| Tile-deduplicated turn-pair WAND | **Mandatory** |
| Three-channel retrieval | **Mandatory** |
| LHT/RHT inference | Soft evidence only |
| Parent-pointer beam histories | **Mandatory** |
| Continuous scale filtering | Adopt with multimodal hypotheses |
| One-ring H3 halo | Insufficient for long clips |
| Fixed −4.5 nat one-way penalty | Unsupported constant |

Tile deduplication sacrifices within-tile maneuver identity and ordering. Recover those through local posting intersection and connected-path verification.

Expand neighboring tiles dynamically according to trajectory extent.

Roundabout circulation provides useful driving-side evidence, but chicanes can be confused with ordinary S-bends. Avoid double-counting circulation and inferred driving side as independent evidence.

## 1.4 Gemini's unsupported mathematical claims

- **32.8 bits:** Valid approximate uniform-pose sizing calculation. The per-event information values and predicted minimum clip lengths are speculative. Maneuvers are correlated.
- **Guaranteed recovery from three anchors:** Impossible with bounded beams and imperfect maps.
- **Lisbon confidence above 97%:** Unsupported. With log-scale uncertainty 0.14, the 1,394 versus 985 m discrepancy is 2.48σ. Under an idealized equal-prior two-candidate model, distance alone yields approximately 95.6%.
- **Absolute χ² rejection:** Invalid without accounting for correlated residuals, fitted parameters and selection across millions of candidates.
- **False-lock rate below 1.5%:** Even zero failures in 90 independent adversarial drives only establishes a one-sided 95% upper bound of approximately 3.27%.
- **Oracle pass 4:** The logic is reversed. If replacing estimated semantics with ground truth rescues a failed match, semantic estimation is implicated.

---

# 2. Plan A — Coordinator

### Keep

- Immediate automated benchmark infrastructure.
- Compact temporal motion network.
- Turn-aligned contrastive retrieval.
- Hard-negative mining.
- Rapid overnight regression experiments.
- Geographic expansion through staged indexes.

### Discard or revise

**GeoSeq cannot be the exclusive global retriever.** Ten million sampled trajectories provide extremely sparse coverage of worldwide path combinations. Contrastive embeddings should augment deterministic geometric retrieval.

PQ32 over 100M vectors requires approximately 4 GB including FAISS IDs, before auxiliary infrastructure. Its principal limitation is coverage.

Additional corrections:

- Standard [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) checkpoints predict relative depth. Select an explicitly metric variant.
- BiGRU introduces future information. Use causal TCN/GRU for live operation.
- Speed MAPE is unstable around stops.
- Urban grids belong among the hardest geographic cases.
- A 70% versus 15% candidate margin does not establish calibration.
- The previously analyzed Lisbon footage is development data.

Both A and B overstate corpus diversity. [comma2k19](https://github.com/commaai/comma2k19) concentrates on a 20 km highway corridor. [nuScenes](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html) scenes last approximately 20 seconds, and [Argoverse 2 Sensor](https://www.argoverse.org/av2.html) scenarios approximately 15 seconds. Use these for motion training and short-window tests, never fabricate contiguous three-minute drives from unrelated scenes.

---

# 3. Self-critique — Plan C

Gemini beat my original plan in four areas:

1. **Neural perception timing.** Delaying depth experiments until Phase 4 was unnecessarily conservative.
2. **Compound junction normalization.** Explicit roundabout traversal records and composite carriageway transitions deserve immediate implementation.
3. **Storage efficiency.** My transition-level index budget was oversized for coarse geographic retrieval.
4. **Solo-builder execution.** A 3,000-hour corpus is a mature qualification ambition. Start with 50 clips, progress to 350–500, and scale according to failure diversity.

I stand by three Plan C priorities:

- Fix incomplete-trajectory false locks immediately. My reproduced 400 m input matched to 75 m at 100% confidence establishes urgency.
- Separate causal localization from retrospective reconstruction.
- Require empirically calibrated abstention and independent geographic testing.

The additional compute changes experiment concurrency dramatically. It does not change monocular observability.

---

# 4. Unified winning architecture and execution order

## Architecture

```text
35×35 blurred video
        ↓
DIS / SEA-RAFT + GeoDepth-S + geometric calibration
        ↓
Gravity-aligned rotation + ground-plane + depth-weighted translation
        ↓
Causal uncertainty-aware temporal fusion
        ↓
Curvature, distance distributions, compound maneuvers
        ↓
 ┌──────────────┬──────────────────┬─────────────────┐
 │ Structural   │ Turn-pair WAND   │ Corridor IVF-PQ │
 └──────────────┴──────────────────┴─────────────────┘
        ↓
Geographically diverse, connected candidate corridors
        ↓
Bidirectional multi-anchor beam + continuous MAP refinement
        ↓
Calibrated 1 Hz location / ambiguity / rejection
```

Keep appearance-derived bridge, tunnel and road-class observations in a separately evaluated optional configuration. Preserve a strict motion-and-road-geometry benchmark.

## Execution roadmap

| Phase | Deliverable | Proposed exit gate |
|---|---|---|
| Days 1–4 | 50-clip harness, oracle reruns, privacy and causal correctness | Zero constructed false locks or prefix leaks |
| Weeks 1–2 | Ground-plane solver, compound junctions, parent pointers, pretrained depth experiments | ≥20% improvement in P90 segment-distance error |
| Weeks 2–4 | Blur-distilled student, causal fusion, 200+ windows | Median aligned 10-second distance error ≤10%, P90 ≤25% |
| Weeks 3–6 | Portugal compiler, structural and WAND retrieval | Ideal-motion Recall@1000 ≥99%, real informative Recall@1000 ≥95% |
| Weeks 5–8 | Corridor encoder, continuous verifier, 350–500 clips | Country Top-5 ≥90% on predefined informative routes |
| Weeks 8–12+ | Continental expansion, measured storage extrapolation, worldwide build | Worldwide Recall@5000 ≥95% on informative routes |
| Qualification | Independent sealed drives and negative controls | ≥99.5% accepted precision with statistical support |

Schedule estimates are aggressive prototype targets. Geographic expansion remains conditional on measured recall.

## Monthly 2,000-CU allocation

| Workload | CU ceiling |
|---|---:|
| Teacher inference and pseudo-label generation | 250 |
| GeoDepth-S training and architecture ablations | 500 |
| Flow, calibration and temporal fusion experiments | 250 |
| Corridor encoder and hard-negative mining | 400 |
| Cross-domain robustness and independent replication | 200 |
| Reserve | 400 |
| **Total** | **2,000** |

Avoid fixed GPU-hour assumptions because [Colab resource availability varies](https://research.google.com/colaboratory/faq.html).

**M4:** UI, private preprocessing, local inference, ≤2 GB managed cache.

**Windows + WSL2 NVIDIA desktop:** Permanent graph compiler, retrieval server, GPU experiments, benchmark storage and overnight evaluation. Keep hot datasets and indexes inside the [WSL Linux filesystem](https://learn.microsoft.com/en-us/windows/wsl/filesystems) for better Linux workload performance.

**Colab:** Parallel GPU-intensive experiments, distillation and large training sweeps.

---

## Final decision

**Build Gemini's hybrid perception system and three-channel retrieval engine, enforce Plan C's correctness and uncertainty requirements, and adopt Plan A's rapid iteration cadence.**

The highest-value immediate experiment is a four-way comparison on identical blurred drives:

1. Existing Phase 0.
2. Corrected ground-plane geometry.
3. Pretrained depth-weighted geometry.
4. Fused ground-plane and depth-weighted geometry.

Run it before committing hundreds of CUs to distillation. Its results will determine exactly what the student needs to learn.

The winning system is the one that maximizes worldwide localization coverage while maintaining demonstrably trustworthy locks.