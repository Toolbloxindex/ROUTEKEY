# DRIFTGEIST — Master Engineering Plan

**Objective:** Worldwide, GPS-free vehicle geolocation from monocular video, using vehicle motion and road-network geometry alone, including video subjected to heavy 35×35 privacy blur.

**Design priorities:** Precision, geographic coverage, calibrated uncertainty, computational efficiency, and reproducible validation.

---

## Executive assessment

DRIFTGEIST already has a credible technical foundation. The Lisbon result is particularly encouraging because it demonstrates that useful trajectory information survives substantial visual degradation.

My recommendation is to preserve the classical yaw estimator, substantially redesign distance estimation and probabilistic matching, and introduce an entirely separate global retrieval engine.

**The most important discovery from my inspection is that the current speed problem persists even with perfect optical flow.** Replacing DIS with a larger neural network alone will leave a substantial part of the problem unresolved.

I also found two issues that materially change how the existing performance should be interpreted.

- The current live localization pipeline uses future observations and information from the completed route.
- The matcher can return 100% confidence after failing to explain a substantial portion of the input trajectory.

Both should be addressed before expanding the search geographically.

I inspected all four requested Python modules, both test files, the relevant portions of the frontend, and the five cached OSM graphs. I also ran three targeted, read-only experiments using the existing mathematical functions in memory, with JIT decorators disabled. **No files were modified.** I did not rerun the complete pytest suite, process the original Lisbon video, or spend any Colab CUs.

### Recommended architecture at a glance

| Component | Current approach | Recommended destination |
|---|---|---|
| Yaw | Essential matrix + Huber fallback | Uncertainty-aware multi-frame rotation estimation |
| Speed | Scene-dependent expansion proxy | Ground-plane geometry + probabilistic scale estimation |
| Semantic detection | Hard thresholds | Probabilistic maneuver decomposition |
| Map ingestion | Overpass city boxes | Versioned worldwide OSM PBF pipeline |
| Global search | Exhaustive local anchor enumeration | Hierarchical geometric fingerprint retrieval |
| Local matching | Adaptive beam search | Multi-hypothesis graph inference with continuous refinement |
| Confidence | Normalized surviving scores | Empirically calibrated probability including missing hypotheses |
| Live tracking | Retrospective playback snapshots | Genuine incremental inference |
| Validation | Synthetic and individual real clips | Geographic holdouts, large real-video corpus, automated regression testing |

The appropriate ambition is **near-perfect precision whenever DRIFTGEIST declares a confident location, together with the highest achievable coverage**.

Universal unique localization from arbitrary motion is physically impossible. The architecture must recognize when that limit has been reached.

---

# 1. Code-grounded root-cause diagnosis

## 1.1 `video_vo.py` — The principal accuracy bottleneck

### A. The speed estimator has a structural dependency on scene depth

Relevant code in [`video_vo.py:685–812`](./driftgeist/video_vo.py#L685).

The current estimator combines horizontal and vertical expansion.

```python
gain_x = 7.2 / max(x_eff, 0.25)
gain_y = 1.25 / max(y_eff, 0.08)

v_x = gain_x * exp_x_s
v_y = gain_y * exp_y_s

speed_pair[i] = 0.50 * v_x + 0.50 * v_y
```

For normalized image coordinates \(x,y\), forward translation produces approximately

\[
\dot{x}=\frac{v}{Z}x,\qquad
\dot{y}=\frac{v}{Z}y
\]

where \(Z\) is the scene depth.

The horizontal estimator fits one expansion coefficient across pixels whose depths may differ by orders of magnitude.

A palm tree three meters away, a building twenty meters away, and a distant horizon cannot provide interchangeable velocity observations.

### Independent experiment 1 — Perfect-flow speed test

I isolated the existing Huber functions, sampling grids, and speed gains. I supplied analytically computed, noise-free pinhole flow for a vehicle traveling at exactly **10 m/s**, with a 1.35 m camera height, 82° horizontal FOV, flat ground, and varying symmetric roadside wall distances.

| Distance to each side wall | Horizontal estimate | Vertical estimate | Current combined estimate |
|---|---:|---:|---:|
| 3 m | 33.00 m/s | 13.84 m/s | **23.42 m/s** |
| 5 m | 18.06 m/s | 11.56 m/s | **14.81 m/s** |
| 7.5 m | 12.02 m/s | 11.41 m/s | **11.72 m/s** |
| 10 m | 9.24 m/s | 11.46 m/s | **10.35 m/s** |
| 20 m | 5.62 m/s | 11.47 m/s | **8.55 m/s** |
| Open sides | 2.75 m/s | 11.47 m/s | **7.11 m/s** |

These are raw estimates before the conditional clip-wide fallback. This experiment isolates the estimator geometry and does not model DIS errors, blur, occlusions, or real road texture.

**The existing estimator produces a 2.08× speed swing between a five-meter roadside distance and open sides, with identical vehicle motion and perfect flow.**

That is remarkably consistent with the failure mechanism observed on the Lisbon viaduct and palm-tree street.

The relatively stable vertical component also indicates where the highest-return improvement lies.

### B. The vertical road model is geometrically incomplete

[`video_vo.py:400–425`](./driftgeist/video_vo.py#L400) estimates

\[
\frac{v_{\mathrm{pixel}}}{f_y}\approx e_y y
\]

For a level camera observing flat ground at height \(h\),

\[
Z=\frac{h}{y}
\]

which yields

\[
\dot y=\frac{v}{h}y^2
\]

The estimator should fit the ground-plane motion field, including pitch and roll, and estimate translation relative to camera height.

The current gain partially compensates for this mismatch in a nominal configuration. It cannot reliably compensate for changes in camera mounting, road slope, suspension movement, or incorrect road-region selection.

### C. The final rotation estimate is not fully propagated into speed

At lines 749–751, horizontal and vertical expansion are estimated using the Huber rotation.

At lines 775–794, the essential-matrix estimate may replace that rotation.

At lines 799–812, the code recomputes a translational-flow statistic using the updated yaw, but the main `v_x` and `v_y` estimates still originate from the earlier decomposition.

Consequently, a better epipolar rotation estimate does not fully correct the speed estimate.

The future implementation should estimate the full rotation first, remove it from both flow components, and then estimate translation.

### D. The 10.5 m/s fallback introduces a strong urban-driving assumption

[`video_vo.py:818–829`](./driftgeist/video_vo.py#L818) conditionally rescales translation flow to a nominal median speed of 10.5 m/s.

This can help a particular urban clip while introducing significant bias for:

- Congested roads.
- Parking and low-speed driving.
- Mountain roads.
- Motorways.
- Different vehicle and camera configurations.

The fallback also uses the complete clip, introducing future information into earlier speed estimates.

### E. Camera calibration remains largely unresolved

The `"auto"` preset is a fixed 82° FOV.

The camera model assumes:

- Square pixels.
- Centered principal point.
- No lens distortion.
- Constant focal length.
- No electronic stabilization or changing crop.
- A rigid and approximately forward-facing mounting.

These are reasonable Phase 0 defaults. They will become major sources of systematic error across heterogeneous internet videos.

### F. Roundabout detection misses an important maneuver family

The detector in [`video_vo.py:534–605`](./driftgeist/video_vo.py#L534) requires sustained same-sign turning exceeding 105°.

A straight-through roundabout can produce

\[
-35^\circ,\quad+70^\circ,\quad-35^\circ
\]

Its net heading change is approximately zero. Its total absolute turning is 140°.

The current detector discards something highly distinctive because it focuses on sustained rotation.

This should become a **compound curvature event**, with hypotheses for roundabouts, road deflections, ordinary S-bends, and closely spaced junctions.

### G. The frontend is not yet a streaming motion estimator

The extractor:

- Retains all sampled grayscale frames.
- Computes clip-wide statistics.
- Uses centered temporal smoothing.
- Detects stationary intervals and dark intervals retrospectively.

At 480×270 and 8 FPS, a four-minute clip requires approximately 249 MB for grayscale pixels alone.

A streaming implementation should operate on a bounded temporal buffer and distinguish immediately available estimates from smoothed estimates.

---

## 1.2 `osm_graph.py` — Suitable for local experiments, insufficient for worldwide indexing

### A. The current loader is intrinsically region-conditioned

[`osm_graph.py:899–927`](./driftgeist/osm_graph.py#L899) resolves a supplied location, clamps the radius to 15 km, fetches an Overpass bounding box, and constructs that graph.

This establishes a strong geographic prior before any trajectory matching occurs.

Worldwide operation requires a persistent, searchable map collection that exists independently of a query.

### B. Road legality is incompletely modeled

The Overpass query at lines 642–652 retrieves highway ways and their nodes. It does not retrieve turn-restriction relations.

The graph builder also has several limitations.

| Weakness | Consequence |
|---|---|
| Missing `no_*` and `only_*` turn restrictions | Impossible routes can receive high scores |
| Limited vehicle-access filtering | Restricted roads can become plausible shortcuts |
| `junction=circular` treated like a mandatory one-way roundabout | Some valid travel directions disappear |
| No explicit handling of via-way restrictions | Certain complex junctions are modeled incorrectly |
| Missing-node filtering can join previously separated nodes | Invalid shortcuts can be created from incomplete data |
| Limited roundabout representation | Mini-roundabouts and complex circular junctions are poorly described |
| No map version in the cache key | Reproducibility and update management become difficult |

OSM explicitly supports turn restrictions through both nodes and ways, and circular junctions can have bidirectional traffic. See the [OSM restriction specification](https://wiki.openstreetmap.org/wiki/Relation:restriction) and [circular junction documentation](https://wiki.openstreetmap.org/wiki/Tag:junction=circular).

The production graph should contain a vehicle-specific transition model, with uncertainty retained for incomplete or ambiguous tagging.

### C. Geometry representation will become expensive globally

The current graph stores resampled points approximately every five meters, including four float32 arrays per directed point.

The cached graph inspection produced the following results.

| Cached region | Physical road length | Directed edges | Resampled points | Numeric arrays in memory |
|---|---:|---:|---:|---:|
| Lisbon 3 km | 538.76 km | 10,372 | 151,668 | 2.87 MB |
| Parque das Nações 6 km | 1,193.31 km | 22,209 | 356,338 | 6.65 MB |
| Lisbon 6 km | 1,359.87 km | 25,209 | 399,013 | 7.46 MB |
| Shibuya 2.5 km | 578.52 km | 11,853 | 188,541 | 3.51 MB |

Extrapolating the Parque das Nações representation to 70 million physical road kilometers gives approximately **390 GB of numeric arrays**, before street names, retrieval indexes, reverse adjacency, or Python object overhead.

This is a rough sizing extrapolation from an urban graph. Worldwide road density and directionality will differ.

The current signed 32-bit point offsets would also overflow in a monolithic worldwide graph.

### D. The projection is local

The current conversion at lines 78–105 uses a spherical, local equirectangular approximation.

It is appropriate for the existing geographic scale. A worldwide system needs geodesic distance calculations and independent local metric frames, including handling of tile boundaries, longitude wrapping, and high latitudes.

### E. Synthetic trajectories favor informative routes

`sample_realistic_route()` deliberately favors turns and avoids certain difficult behaviors.

It also generates observations from the same road geometry later used for matching.

That is valuable for unit tests. It produces an optimistic distribution for evaluating blind real-world geolocation.

---

## 1.3 `matcher.py` — The principal global scalability bottleneck

The current matcher has several good foundations worth retaining:

- Efficient contiguous NumPy arrays.
- Numba-compiled graph traversal.
- Signed, unwrapped heading differences.
- Explicit speed-scale hypotheses.
- Robust heading penalties.
- Proper rotation-constrained Procrustes alignment.
- Candidate diversity mechanisms.

The main problems arise from candidate recall, freedom to explain incorrect routes, and confidence interpretation.

### A. The first major anchor can eliminate the correct answer prematurely

[`matcher.py:1476–1609`](./driftgeist/matcher.py#L1476) selects a single anchor event, enumerates candidate map locations, and expands them over speed scales.

The default video configuration has 16 scales and an initial-state ceiling of 145,000.

That permits at most

\[
\left\lfloor \frac{145000}{16}\right\rfloor=9062
\]

distinct initial anchors.

### Independent experiment 2 — Actual cached-map anchor counts

I evaluated the existing anchor enumeration function against the cached Parque das Nações graph using its current ±38° tolerance.

| Observed anchor | Matching map anchors | Maximum retained | Removed before forward search |
|---|---:|---:|---:|
| +90° | 9,410 | 9,062 | 3.7% |
| −90° | 9,369 | 9,062 | 3.3% |
| +35° | 18,332 | 9,062 | 50.6% |
| −35° | 19,188 | 9,062 | 52.8% |
| No detected anchor | 22,209 | 9,062 | 59.2% |

For the +35° query, 9,501 of the returned map anchors had an absolute turn angle below 5°.

These figures describe the candidate population, not the probability of dropping ground truth.

They establish that **candidate truncation is already substantial at the existing six-kilometer scale**.

A larger beam alone will have sharply diminishing returns.

### B. The no-turn fallback lacks continuous starting-position coverage

When no suitable anchor exists, lines 1540–1546 initialize candidates at position zero on each retained edge.

It cannot adequately represent a clip starting halfway along a long straight road.

This is particularly problematic for highways, where the main unknown may be the starting arc position along a road several kilometers long.

### C. The road-width prior can make incorrect routes too easy to explain

The prior at lines 36–58 assigns fixed multipliers ranging from 0.85 to 1.65.

Combined with the adaptive scale range of 0.55–2.35, this permits effective distance multipliers ranging approximately from 0.47 to 3.88.

The same trajectory can therefore receive very different physical interpretations depending on the candidate's road classes.

The width prior is compensating for a genuine weakness in the visual estimator. Once ground-plane distance becomes reliable, the prior should be progressively removed from metric propagation.

### D. Backward reconstruction is greedy

`_score_pre_anchor_numba()` and `_trace_backward_leg()` repeatedly select one preferred predecessor based on heading agreement.

Several competing predecessor paths are discarded without observing the rest of the trajectory.

The pre-anchor score is also enabled only under specific conditions involving roundabout flags or a large net heading change.

A distinctive S-shaped approach may have little net heading change and therefore receive insufficient attention.

### E. The verifier allows excessive geometric flexibility

The Procrustes implementation permits:

- Candidate-to-observation length ratios from 0.40 to 3.20.
- Fitted spatial scale from 0.45 to 2.80.
- Yaw gain from 0.86 to 1.16.
- Up to three samples of phase tolerance in a 64-point representation for video.

For a 1.4 km route, three samples represent approximately 67 meters of nominal trajectory length.

The phase comparisons can also choose different local offsets independently, without a globally consistent monotonic time alignment.

These allowances are understandable given the speed uncertainty. They weaken discrimination between similar routes.

### F. The matcher can silently return incomplete trajectories

Two implementation details are especially significant.

- `MAX_HIST_EDGES = 128` can truncate long route histories while propagation continues.
- Lines 1742–1743 exit propagation when no expansion survives, followed by refinement of the remaining previous states.

### Independent experiment 3 — False-lock reproduction

I constructed a minimal in-memory map consisting of a single 80 m one-way residential edge.

The input trajectory represented 40 seconds at 10 m/s with zero yaw.

| Quantity | Observed result |
|---|---:|
| Input distance | 400 m |
| Available road | 80 m |
| Final successful search snapshot | 14.2 s |
| Returned matched distance | 75 m |
| Final returned timed point | 40.0 s |
| Reported confidence | **100%** |
| Reported status | **LOCKED** |

The matcher exhausted the available road, retained an incomplete hypothesis, and stretched its playback across the whole clip.

This should be treated as a **release-blocking correctness defect**.

Every accepted hypothesis must explain all required observations, with explicit gap states and a measurable coverage requirement.

### G. Current confidence is not calibrated

At lines 1765–1780, the local confidence is the normalized score mass within 180 m of the leading beam.

At lines 1912–1948, the final confidence is calculated from a separately refined population clustered within 140 m.

Neither process accounts completely for:

- Previously pruned hypotheses.
- Unsearched roads.
- Alternative geographic regions.
- Duplicate or correlated hypothesis families.
- Missing and outdated map geometry.
- The probability that none of the candidates is correct.

The Lisbon result should therefore be described as a successful first-ranked match with a narrow ranking margin. The reported 41.3% and 38.5% are relative candidate shares. The reported 86.9% is a different concentration statistic.

They currently lack the empirical calibration necessary to interpret them as probabilities of geographic correctness.

---

## 1.4 `server.py`, frontend, and tests

### Live causality needs correction

The following operations access information unavailable at the displayed time.

| Location | Future dependency |
|---|---|
| `video_vo.py:818–851` | Clip-wide speed calibration and centered smoothing |
| `matcher.py:1476–1502` | Anchor selection depends on final trajectory length |
| `matcher.py:693–700` | Up to three future motion steps |
| `matcher.py:894–901` | Future heading-based branch filtering |
| `matcher.py:1146–1246` | Final-route distance used to construct historical positions |
| `web/app.js:1508–1571` | Final candidate interpolation and confidence combined with snapshot data |

The frontend is providing an attractive retrospective visualization. Its current behavior cannot establish the time at which a genuine online estimator knew the vehicle's position.

### Privacy handling should fail closed

`server.py:545–554` can serve the original input when a requested blurred preview is unavailable. The endpoint at lines 669–676 also falls back to original input files.

Raw uploads remain in job directories without an evident expiry policy.

Before connecting the remote PC:

- Disable original-video fallback in privacy mode.
- Validate the generated preview before offering it.
- Delete raw temporary uploads after processing by default.
- Restrict remote access and separate job state by user and session.
- Avoid transferring raw video when an extracted motion packet is sufficient.

A Gaussian blur is also not a formal guarantee of anonymity. Motion itself can reveal location.

### The stress-test metric is too permissive

`server.py:469–472` accepts a candidate when either endpoint error is within 95 m **or** mean route error is within 45 m.

`evaluate_route_match_error()` uses a one-directional nearest-point calculation. A candidate containing an additional incorrect detour can still obtain a favorable score.

The stress test also injects synthetic speed and yaw errors while retaining perfect graph-derived roundabout and tunnel flags. It uses a different matcher configuration from actual video processing.

The tests cover useful foundational behavior, but the primary matcher test checks one synthetic route and requires only a Top-3 result within 25 m mean route error.

**The reported 75% synthetic Top-1 figure should remain a development baseline. It cannot yet serve as a production accuracy estimate.**

---

# 2. End-to-end architecture for worldwide geolocation

## 2.1 Target system

```text
                    MONOCULAR VIDEO
                           │
             Decode, timestamp and privacy filter
                           │
                 Camera model estimation
                           │
         ┌─────────────────┼─────────────────┐
         │                 │                 │
       Rotation       Ground motion     Motion quality
       estimator        estimator         estimator
         │                 │                 │
         └─────────────────┼─────────────────┘
                           │
              Probabilistic motion timeline
                           │
              Geometric maneuver descriptors
                           │
            WORLDWIDE FINGERPRINT RETRIEVAL
                           │
               Geographic candidate clusters
                           │
             Local directed-road graph search
                           │
              Continuous trajectory refinement
                           │
              Calibrated geographic posterior
                           │
             ┌─────────────┴─────────────┐
             │                           │
       Causal 1 Hz tracking       Offline reconstruction
             │                           │
             └─────────────┬─────────────┘
                           │
                  MapLibre visualization
```

The strict motion-only system should enforce a simple boundary.

The image-processing component may estimate camera motion, road-plane geometry, dynamic-object masks, and measurement confidence. The geographic retrieval component should receive only motion-derived quantities.

No OCR, recognizable buildings, image-to-location embeddings, vegetation classification, flags, license plates, geographic metadata, or location-conditioned visual classification.

The current luminance-based tunnel cue should be excluded from the strict motion-only benchmark and evaluated separately as an optional structural cue.

---

## 2.2 Motion extraction — Preserve strong yaw and rebuild distance

### Stage A — Streaming preprocessing

Keep a lightweight CPU implementation as the primary deployment path.

Recommended defaults:

| Parameter | Initial configuration |
|---|---|
| Analysis width | 480 px baseline, 640 px experimental |
| Sampling rate | Adaptive 8–15 FPS |
| Privacy benchmark | Gaussian 35×35 at 480 px analysis width |
| Rolling frame buffer | 2–4 seconds |
| Output motion frequency | 8–15 Hz |
| Localization frequency | 1 Hz |
| Camera calibration update | Every 2–5 seconds when observable |

Use original presentation timestamps, detect duplicated frames and discontinuities, and split clips at edits.

Blur must be applied before every inference component in the heavy-privacy benchmark. Increasing resolution after blur must never be treated as additional observed detail.

### Stage B — Multi-model rotational odometry

Retain the existing DIS and essential-matrix implementation as the baseline.

Add competing geometric models:

1. Essential-matrix pose estimation for translating scenes.
2. Rotation-only fitting for low-parallax intervals.
3. Ground-plane homography for road-dominated intervals.
4. Multi-frame track consistency to reject unstable pairwise estimates.

Estimate pitch and roll alongside yaw.

Select or combine measurements using:

- Spatial distribution of inliers.
- Forward-backward flow consistency.
- Reprojection residuals.
- Parallax.
- Rotational conditioning.
- Cross-model disagreement.

A frame with uncertain rotation should produce a high-variance measurement. The current implementation largely reduces the decision to accepting one estimate or falling back to another.

### Stage C — Ground-plane translation

This should receive the first substantial engineering investment.

For two calibrated frames observing a locally planar road, define the plane by \(n^\top X=h\), with the camera transformation \(X_2=RX_1+t\).

Then

\[
H=K_2\left(R+\frac{tn^\top}{h}\right)K_1^{-1}
\]

The homography constrains translation relative to camera height.

A practical implementation should:

1. Estimate rotation.
2. Compensate for rotation throughout the two-dimensional flow field.
3. Select plausible ground pixels using motion consistency and road-plane fitting.
4. Estimate the ground normal and translation-to-height ratio.
5. Reject moving vehicles, near-field occlusions, and inconsistent patches.
6. Fuse estimates across multiple frame separations.
7. Propagate uncertainty when ground texture disappears.

Ground-plane scale recovery has established precedent in monocular driving odometry. See [Song et al., Robust Scale Estimation in Real-Time Monocular SFM for Autonomous Driving](https://openaccess.thecvf.com/content_cvpr_2014/papers/Song_Robust_Scale_Estimation_2014_CVPR_paper.pdf).

#### Important distinction concerning metric scale

A monocular camera without a known physical reference cannot always recover absolute translation scale.

DRIFTGEIST should explicitly separate:

- **Relative distance accuracy**, which determines whether one segment is twice as long as another.
- **Global metric scale**, which determines whether the entire trajectory is 1,000 or 1,400 meters long.
- **Local scale drift**, which distorts the route's internal geometry.

The most damaging issue in the current Lisbon example is local scale drift.

Even if camera height remains unknown, recovering stable translation divided by height would substantially improve identification through inter-turn distance ratios.

Represent distance as

\[
\Delta s_t = \alpha\,e^{\delta_t}\,\widehat{\Delta s}_t
\]

where:

- \(\alpha\) is a persistent global scale.
- \(\delta_t\) represents local residual scale drift.
- \(\widehat{\Delta s}_t\) is the visual translation estimate.

Apply a smoothness prior to \(\delta_t\). Allow larger changes only when the visual quality model supports them.

### Stage D — Probabilistic maneuver extraction

Replace Boolean roundabout detection with a hierarchy of maneuver hypotheses.

| Maneuver | Useful geometric measurements |
|---|---|
| Ordinary junction | Signed angle, approach curvature, departure curvature |
| Continuous bend | Curvature profile and arc length |
| S-bend | Alternating signs, lobe magnitudes, separation |
| Roundabout | Entry deflection, circulation, exit deflection, inferred radius |
| Slip road | Gradual divergence followed by sustained curvature |
| Hairpin | Large sustained heading change and small radius |
| Straight corridor | Length bounds and low-curvature profile |
| Stop | Duration, confidence, stationary displacement |

For every maneuver, retain multiple scales of signed curvature.

\[
\kappa(s)=\frac{d\theta}{ds}
\]

Store both net angle and total angular variation.

\[
A_{\text{net}}=\int\kappa(s)\,ds
\]

\[
A_{\text{abs}}=\int|\kappa(s)|\,ds
\]

The Lisbon chicane becomes distinguishable because its total angular variation is large despite a near-zero net angle.

Generate corresponding OSM descriptors by traversing complete roundabout entry-to-exit paths and smoothing the centerline over plausible vehicle turning radii.

Crucially, a chicane should create competing roundabout and non-roundabout hypotheses. A hard roundabout label would introduce another class of catastrophic false eliminations.

### Stage E — New motion data contract

The matcher should consume an uncertainty-aware representation.

```text
MotionFrame
    timestamp
    delta_yaw_rad
    delta_pitch_rad
    delta_roll_rad
    relative_translation
    metric_distance_estimate
    rotation_translation_covariance
    ground_plane_normal
    ground_plane_confidence
    stationary_probability
    tracking_quality
    discontinuity_probability

Maneuver
    start_time
    end_time
    signed_angle
    absolute_angular_variation
    curvature_profile
    preceding_distance_distribution
    following_distance_distribution
    maneuver_type_probabilities
```

Preserve an adapter for the existing `speed_m_s` and `yaw_rate_rad_s` API so the current matcher remains available for comparisons.

---

## 2.3 Classical versus pretrained versus custom-trained models

### My recommendation

**Keep the classical geometric estimator as the production backbone. Use pretrained models as measurable challengers and training teachers. Train small specialist models only after the remaining error is characterized.**

| Method | Intended role | Advantages | Main drawbacks | Decision |
|---|---|---|---|---|
| DIS optical flow | Default flow | Fast CPU execution, existing implementation | Texture and occlusion sensitivity | Keep |
| Essential matrix + robust rotation | Yaw | Geometric interpretability, strong reported result | Degeneracy and calibration sensitivity | Improve |
| Ground-plane homography | Distance | Reduces roadside depth dependency | Weak road texture, unknown height | Highest priority |
| RAFT | Alternative optical flow | Strong correspondence estimator | GPU cost, performance under heavy blur requires testing | Benchmark |
| Metric3D v2 | Depth and surface-normal teacher | Useful geometric supervision | Learned scale priors and domain shift | Offline experiment |
| Depth Pro | Focal-length and depth challenger | Useful for unknown-camera experiments | Compute cost and image-content dependence | Offline experiment |
| Small temporal network | Residual scale and uncertainty | Efficient inference and task-specific adaptation | Requires geographically diverse labels | Train conditionally |
| End-to-end geographic video model | Direct location prediction | Potential benchmark performance | Geographic leakage and landmark dependence | Exclude |

Relevant model sources include [RAFT](https://github.com/princeton-vl/RAFT), [Metric3D v2](https://github.com/YvanYin/Metric3D), and [Depth Pro](https://github.com/apple/ml-depth-pro).

Their published capabilities do not establish effectiveness on DRIFTGEIST's blurred inputs. Checkpoint licenses and dataset permissions should also be reviewed before deployment.

### Proposed custom model

A small temporal convolutional network or compact GRU with approximately 0.5–3 million parameters.

**Inputs**

- Rotation-compensated flow statistics.
- Ground-plane residual distributions.
- Estimated pitch and roll.
- Optical-flow inlier ratios.
- Spatial flow histograms.
- Temporal acceleration and consistency.
- Homography conditioning.
- Estimated camera parameters.

**Outputs**

- Relative distance correction.
- Log-distance uncertainty.
- Yaw correction, bounded tightly.
- Stop probability.
- Measurement validity.

Train on geometric features rather than raw RGB imagery for the strict motion-only configuration.

This prevents the model from directly learning geographic appearance shortcuts and keeps local deployment inexpensive.

Use a robust heteroscedastic loss, for example

\[
\mathcal L_d =
\frac{(\log d-\log\hat d)^2}{2\sigma_d^2}
+\log\sigma_d
\]

with a separate stationary-state loss and a trajectory-level integrated-distance loss.

The model must demonstrate improved **end-to-end localization** on unseen cities and unseen camera systems before replacing any classical component.

---

## 2.4 Worldwide road data architecture

### Acquisition strategy

Move map construction onto the remote PC.

- Begin with [Geofabrik country extracts](https://download.geofabrik.de/).
- Expand to the [OpenStreetMap Planet PBF](https://planet.openstreetmap.org/).
- Apply replication updates and rebuild affected partitions.
- Preserve immutable benchmark snapshots.
- Maintain OSM attribution and comply with the applicable [ODbL requirements](https://www.openstreetmap.org/copyright).

At the time of this review, the official Planet page lists a compressed PBF of approximately 90 GB.

Overpass should remain available for interactive debugging and small regional experiments.

### Internal map representation

Partition the world using hierarchical S2 cells.

Use approximately S2 level 10 for storage partitions, averaging around 81 km², with smaller subpartitions for dense cities. The [S2 cell statistics](https://s2geometry.io/resources/s2cell_statistics.html) provide the relevant area ranges.

Each partition should have:

```text
TileManifest
    tile_id
    map_version
    schema_version
    neighboring_tiles
    bounding_cap
    checksum

Nodes
    local_metric_coordinates
    outgoing_transition_offsets
    incoming_transition_offsets

DirectedEdges
    source_node
    destination_node
    geometry_reference
    direction
    length
    access_flags
    road_flags

Geometry
    delta_encoded_polyline
    cumulative_arc_length
    multiscale_curvature
    elevation_if_available

Transitions
    incoming_edge
    outgoing_edge
    restriction_state
    maneuver_geometry
```

Use globally unique 64-bit identifiers and compact 32-bit local indexes where appropriate.

Store shared geometry once for two-way roads. Generate direction-specific views during traversal.

Use memory-mapped binary arrays for frequently accessed partitions, compressed blocks for colder partitions, and separate string dictionaries for UI metadata.

Street names should enter the system after ranking.

### Graph correctness requirements

- Support directed transitions and via-way restrictions.
- Retain original OSM identifiers.
- Preserve grade-separated roads.
- Distinguish geometric shape points from decision junctions.
- Avoid losing short connecting edges.
- Integrate mini-roundabouts and circular junctions.
- Support cross-partition traversal without artificial dead ends.
- Maintain a secondary penalized mode for uncertain map violations and stale topology.

A drive containing one missing OSM connector should degrade confidence gracefully.

---

## 2.5 Worldwide retrieval — The central architectural change

A worldwide matcher cannot enumerate every starting location and run a full local beam search from each one.

DRIFTGEIST needs a searchable representation of **motion geometry**.

### Layer 1 — Generate geographic maneuver primitives

For each feasible directed-road transition, calculate:

- Signed turn angle.
- Heading changes over 10, 25, 50 and 100 meters.
- Entry and exit curvature.
- Approach and departure lengths.
- Compound curvature shape.
- Roundabout traversal geometry, where applicable.

Also sample internal curves on long roads, including curved motorways without junctions.

Retain raw continuous values alongside quantized retrieval keys.

### Layer 2 — Build an inverted index of maneuver combinations

A single 90° turn is extremely common.

A sequence containing a 68° right turn, a 193 m leg, an asymmetric circular deflection, a 417 m leg, and a 106° left turn is substantially more selective.

Build three complementary indexes.

| Index | Content | Purpose |
|---|---|---|
| Maneuver postings | Individual signed angles and curvature descriptors | Broad recall and fallback |
| Maneuver-pair postings | Two maneuvers and intervening distance | Primary geometric retrieval |
| Corridor signatures | Continuous multiscale heading profiles | Curved highways and long roads |

An initial quantization scheme could use:

- Signed angles in 10° bins.
- Logarithmic distance bins with approximately 10% spacing.
- Inter-leg distance-ratio bins.
- Quantized curvature-lobe patterns.
- Multiple neighboring bins queried according to observation uncertainty.

Example retrieval key:

```text
(
    first_angle_bin,
    second_angle_bin,
    log_distance_bin,
    first_curvature_code,
    second_curvature_code
)
```

Each posting references the underlying directed map transitions and their connecting path.

For unknown global scale, perform multiple scale probes and join consecutive postings by shared transition IDs. Inter-leg distance ratios then provide scale-independent evidence.

### Avoiding combinatorial route explosion

Precomputing every possible multi-kilometer path through a city would quickly become impractical.

Instead:

1. Precompute short transition pairs.
2. Compress near-straight continuations across junctions.
3. Follow a bounded number of plausible continuation branches.
4. Retain broader individual-maneuver indexes for cases omitted by pair generation.
5. Join compatible postings at query time.
6. Measure how frequently the true path is removed by each bound.

An initial engineering configuration might index up to eight downstream maneuver transitions per starting primitive within 1.5 km, with a separate longer-range corridor index.

Those parameters must be selected through retrieval-recall experiments.

### Layer 3 — Information-weighted candidate voting

Prioritize rare and reliable combinations.

\[
w_i = q_i\log\frac{N+1}{df_i+1}
\]

where \(q_i\) is measurement quality and \(df_i\) is the number of indexed occurrences of that descriptor.

Each retrieved match votes for a compatible combination of:

- Geographic partition.
- Directed-road location.
- Route orientation.
- Global distance scale.
- Trajectory progress.

Require geometric and route connectivity consistency among votes.

Avoid multiplying overlapping observations as though they were independent.

### Layer 4 — Progressive candidate reduction

Proposed initial funnel:

| Stage | Candidate budget |
|---|---:|
| Global postings decoded | 100,000–5,000,000 |
| Compatible maneuver alignments | 10,000–50,000 |
| Geographically diverse seed corridors | 1,000–5,000 |
| Coarse graph verification | 128–512 |
| Full local inference | 16–64 |
| Continuous final refinement | 5–20 |
| UI hypotheses | 5, plus unresolved mass |

These are engineering starting points. Highly repetitive clips may require broader search, while distinctive trajectories may need substantially fewer candidates.

A retrieval budget being exhausted must be visible to the confidence model.

### Layer 5 — Optional learned geometric retrieval

Once the deterministic index has been benchmarked, evaluate a compact contrastive encoder trained on:

- Simulated OSM curvature sequences.
- Noisy distance profiles.
- Missing and displaced maneuvers.
- Real motion-estimator residuals.
- Hard negatives from geometrically similar routes.

A 64-dimensional embedding with product-quantized approximate nearest-neighbor retrieval could supplement the deterministic postings.

Keep the deterministic index as an independent recall path. A learned embedding should earn its storage and complexity through measured incremental recall.

---

## 2.6 Different geographic environments require different search policies

| Environment | Most informative observations | Recommended behavior |
|---|---|---|
| Lisbon, Porto, Rome | Irregular angles, compound turns, asymmetric roundabouts | Emphasize maneuver combinations and curvature |
| Manhattan | Block-length sequences, diagonal intersections, legal directions | Preserve multiple equivalent grid positions |
| Phoenix | Long straight legs and irregular departures from the grid | Extend temporal horizon and prioritize rare deviations |
| Tokyo | Dense irregular geometry and short junction spacing | High-resolution event alignment and strong topology |
| Motorways | Long curvature profiles, ramps, interchange shapes | Use corridor retrieval with continuous start positions |
| Mountain roads | Hairpins, bend order, relative radii | Use dense curvature sequence matching |
| Rural roads | Sparse bends, long distance ratios | Permit longer observations and broad scale uncertainty |
| Straight desert highways | Very little distinguishing geometry | Report unresolved corridors |

A useful early output of the project would be an **OSM geometric ambiguity atlas**.

For representative regions, sample routes of varying lengths and measure how many alternative routes remain geometrically compatible under ideal motion, realistic motion, and heavy-blur motion.

This establishes where development effort can improve the system and where the road network itself prevents unique identification.

---

## 2.7 Global storage, memory and latency budgets

The following estimates are proposed sizing assumptions. They are not measured worldwide-index results.

Assume:

- 70 million physical road kilometers.
- A directed-to-physical distance ratio of 1.6.
- Eight indexed maneuver primitives per directed kilometer.
- Four maneuver-pair postings per primitive on average.

This gives approximately:

\[
112\text{ million directed km}
\]

\[
896\text{ million maneuver primitives}
\]

\[
3.584\text{ billion pair postings}
\]

### Storage model

| Component | Estimated size |
|---|---:|
| Raw Planet PBF | ~90 GB |
| Compact graph and shared geometry | 100–250 GB |
| Maneuver records at 16 bytes each | ~14 GB |
| Pair postings at 12 bytes each | ~43 GB |
| Corridor signatures | 15–50 GB |
| Dictionaries, partition metadata, auxiliary indexes | 20–80 GB |
| **Estimated serving footprint** | **190–440 GB** |
| Recommended total space including builds and updates | **1–2 TB NVMe** |

The average maneuver density and pair count are the least certain assumptions. Measure them on Portugal, a dense US region, and a rural region before committing to a worldwide format.

### Deployment architecture

| Machine | Responsibilities | Resource target |
|---|---|---|
| Apple M4 Mac | UI, classical VO, local diagnostics, small regional graphs | ≤4 GB application RAM target, ≤5 GB persistent project cache |
| Remote desktop | Worldwide graph, retrieval, verification, corpus processing | 64 GB RAM preferred, 1–2 TB NVMe |
| Remote GPU | Teacher models and optional neural inference | Benchmark existing GPU before purchasing hardware |
| Google Colab | Controlled training experiments and independent GPU comparisons | ≤200 CU/month |

The remote desktop specifications are currently unknown, so these are target configurations. A 32 GB machine can begin with country indexes and bounded memory-mapped caches.

### Initial latency targets

| Operation | Target |
|---|---:|
| Classical VO on M4 | At least real-time throughput |
| Country-wide retrieval, warm p95 | ≤2 seconds |
| Worldwide retrieval, warm p95 | ≤5 seconds |
| Full worldwide verification, warm p95 | ≤15 seconds |
| Cold worldwide query, p95 | ≤45 seconds |
| Incremental update after candidate initialization, p95 | ≤250 ms |
| Live evidence refresh | Every second |

Measure video decoding, motion extraction, retrieval and verification independently.

A three-minute video processed in real time plus a ten-second search has a very different user experience from a pre-extracted trajectory solved in ten seconds.

---

## 2.8 Local verification — From beam ranking to constrained probabilistic inference

The current Numba engine is a solid starting point for the local verifier.

Introduce an explicit tracking state:

\[
x_t=(e_t,s_t,\alpha,\delta_t,b_t,m_t)
\]

with:

- \(e_t\): directed road edge.
- \(s_t\): progress along that edge.
- \(\alpha\): global scale.
- \(\delta_t\): local scale correction.
- \(b_t\): rotational bias.
- \(m_t\): tracking mode, including stationary and uncertain intervals.

Score a complete path using a coherent objective.

\[
\begin{aligned}
\mathcal L={}&
\sum_t \log p(\Delta\theta_t\mid x_t,x_{t-1})\\
&+\sum_t \log p(\Delta s_t\mid x_t,x_{t-1})\\
&+\sum_t \log p(x_t\mid x_{t-1})\\
&+\log p(\alpha)+\log p(\delta_{1:T})\\
&+\log p(\text{map consistency})
\end{aligned}
\]

### Required changes to the existing matcher

1. **Multiple anchors.** Initialize forward and backward searches from several independent maneuvers.
2. **Continuous starting positions.** Include intervals within long roads.
3. **Bidirectional hypothesis retention.** Preserve competing predecessors instead of choosing one greedily.
4. **Backpointer-based histories.** Remove the fixed 128-edge history limit.
5. **Explicit termination handling.** Reject or mark incomplete paths.
6. **Measurement-driven scale uncertainty.** Penalize local scale changes according to visual reliability.
7. **Monotonic time alignment.** Replace independent phase selection with constrained dynamic programming.
8. **Topology-aware deduplication.** Preserve hypotheses with materially different histories, bias, or scale.
9. **Adaptive geographic diversity.** Prevent one region from exhausting the entire search budget.
10. **Continuous final optimization.** Refine the best discrete routes jointly over position, timing, scale and yaw bias.

Use robust penalties for occasional VO failures. Prevent the optimizer from explaining arbitrary route errors through excessively flexible scale and phase changes.

The probabilistic approach has relevant precedent in [Brubaker, Geiger and Urtasun, *Lost! Leveraging the Crowd for Probabilistic Visual Self-Localization*](https://www.cvlibs.net/publications/Brubaker2013CVPR.pdf), which demonstrates localization from visual odometry and road maps while explicitly representing geographic ambiguity.

That work supports the underlying principle. Worldwide retrieval under severe blur remains a separate engineering challenge.

---

## 2.9 Genuine live pinpointing and confidence calibration

### Separate three inference modes

| Mode | Information available | Use |
|---|---|---|
| `LIVE` | Frames observed through the current timestamp | Genuine online geolocation |
| `FIXED_LAG` | Frames through a disclosed short delay | More stable near-live tracking |
| `OFFLINE` | Entire clip | Best retrospective reconstruction |

For `LIVE`, the system must produce identical historical outputs when given identical video prefixes followed by different future footage.

This should become an automated invariant.

### Estimate meaningful probabilities

Report distinct quantities:

\[
P_{25}=P(\text{current error}<25\text{ m})
\]

\[
P_{100}=P(\text{current error}<100\text{ m})
\]

\[
P_{1000}=P(\text{current error}<1\text{ km})
\]

Also estimate the probability of the correct directed road and the probability that none of the retained candidates adequately explains the observation.

Calibration features should include:

- Leading candidate score and margin.
- Geographic separation among alternatives.
- Number of independent matched maneuvers.
- Residual scale and yaw corrections.
- Map and observation consistency.
- Retrieval coverage indicators.
- Search truncation flags.
- Stability under repeated matching perturbations.
- Remaining geometrically compatible locations.

Start with logistic calibration and isotonic regression on an independent calibration partition. Evaluate calibration separately by environment and clip length.

### Proposed UI states

| State | Initial operational definition |
|---|---|
| SEARCHING | Insufficient geometric evidence |
| AMBIGUOUS | Multiple geographically distinct plausible solutions |
| REGION IDENTIFIED | Calibrated \(P_{1000}\geq0.95\) |
| ROAD IDENTIFIED | Calibrated correct-road probability ≥0.98 |
| PINPOINT LOCK | Calibrated \(P_{25}\geq0.995\), sustained for five updates with complete trajectory support |
| LOST | Previously accepted hypothesis no longer explains observations |
| OUT OF MAP | Strong evidence of missing or incompatible map coverage |

These thresholds are proposed product requirements. They need validation before being displayed as trustworthy probabilities.

Display a credible region or multiple candidate regions when uncertainty is multimodal. The UI should avoid averaging two geographically distant alternatives into one meaningless coordinate.

---

# 3. Phased execution roadmap

## Phase 0.5 — Correctness and measurement infrastructure

**Duration:** 1–2 engineering weeks  
**Colab:** 0 CU

### Deliverables

- Reproduce the incomplete-path false lock.
- Add a complete-trajectory coverage invariant.
- Replace silent history truncation.
- Separate live and offline output contracts.
- Add prefix-invariance tests.
- Make privacy preview handling fail closed.
- Add stage-level timing and candidate-survival instrumentation.
- Freeze the current Lisbon examples as development regressions.
- Lock dependency versions and benchmark configurations.

### Go/no-go gates

| Metric | Required result |
|---|---:|
| Incomplete-path false locks in constructed cases | 0 |
| Silent history truncation | 0 |
| Privacy fallback to original in privacy mode | 0 |
| Prefix-invariance mismatches in live mode | 0 |
| Existing functional regressions | 0 unexplained |
| Reproducibility across identical seeded runs | 100% |

Do not expand the production search scope until these are resolved.

---

## Phase 1 — Classical motion upgrade

**Duration:** 2–4 engineering weeks  
**Colab:** 0 CU

Implement rotation-compensated ground-plane translation, multi-frame estimation, uncertainty propagation, and compound maneuver extraction.

Build the first real-video benchmark with at least 200 non-overlapping evaluation windows from multiple camera systems, including paired original and blurred versions.

### Go/no-go gates

| Metric | Target |
|---|---:|
| Ideal-flow speed variation across roadside widths, valid ground | ≤5% |
| Median relative 10-second distance error after one scale alignment per clip | ≤10% |
| P90 relative 10-second distance error | ≤25% |
| Median absolute 30-second integrated yaw error | ≤3° |
| P90 integrated yaw error | ≤8° |
| Stop detection F1 | ≥0.95 |
| Compound roundabout event recall | ≥0.85 |
| Compound roundabout precision | ≥0.85 |
| M4 classical throughput | ≥1× real time |

Distance windows should have sufficient actual motion, for example at least 20 reference meters. Stationary performance is evaluated separately.

Also report absolute metric-distance errors without any ground-truth alignment. These remain essential for understanding global scale.

The 35×35 benchmark must pass independently.

---

## Phase 2 — Reliable city-scale localization

**Duration:** 3–5 engineering weeks  
**Colab:** 0–10 CU

Implement the probabilistic verifier, continuous alignment, multi-anchor matching, and independent calibration.

Evaluate against at least 1,000 real windows across a minimum of five urban regions.

### Go/no-go gates

For three-minute windows with sufficient reference quality and map coverage:

| Metric | Target |
|---|---:|
| Ground-truth candidate survival before final refinement | ≥98% |
| Top-5 correct route | ≥95% |
| Top-1 correct route | ≥90% |
| Median endpoint error on correctly identified routes | ≤15 m |
| P90 endpoint error on correctly identified routes | ≤40 m |
| Probability calibration ECE | ≤0.04 |
| Precision among declared pinpoint locks | ≥99% |
| Warm local matcher p95 | ≤3 seconds on M4 |

Publish results for all windows, including ambiguous routes and abstentions. Report the informative-route subset separately using a predefined geometric criterion.

---

## Phase 3 — Country-wide retrieval

**Duration:** 4–6 engineering weeks  
**Colab:** 0 CU for the deterministic index

Start with Portugal.

Portugal is an excellent first country because it offers irregular cities, motorways, dense roundabout networks, mountainous roads, rural roads, and coastal corridors.

Then expand to a geographically different country or US state before indexing the world.

### Deliverables

- PBF ingestion pipeline.
- Partitioned graph format.
- Indexed maneuver primitives.
- Pair-based retrieval.
- Corridor search.
- Country-wide hard-negative mining.
- Retrieval recall diagnostics.

### Go/no-go gates

| Metric | Target |
|---|---:|
| Ideal-motion retrieval recall at 1,000 | ≥99.5% |
| Real-motion retrieval recall at 1,000 on informative clips | ≥97% |
| Real-motion retrieval recall at 100 | ≥92% |
| Country-wide Top-5 on informative three-minute clips | ≥90% |
| Warm retrieval p95 | ≤2 seconds |
| Reduction in Top-1 compared with known-city search | ≤8 percentage points |

Ground-truth retrieval means a returned seed is capable of reconstructing the true route, verified through a forced-seed diagnostic.

This gate isolates retrieval failures from downstream ranking failures.

---

## Phase 4 — Specialized neural improvements

**Duration:** 3–6 engineering weeks, partially parallel with country indexing  
**Colab:** Up to 130 CU

Run controlled comparisons:

1. DIS versus RAFT.
2. Classical ground plane versus depth-assisted geometry.
3. Fixed FOV versus estimated FOV.
4. Classical temporal fusion versus a learned residual model.
5. Classical maneuver detection versus a small trained classifier.

### Adoption gates

A neural component must achieve at least one of the following on geographically held-out data:

- Reduce P90 segment-distance error by at least 20%.
- Improve real-video Top-1 accuracy by at least three percentage points.
- Increase confident localization coverage by at least five percentage points at unchanged accepted precision.

It must also:

- Preserve heavy-blur performance.
- Avoid material regressions in unseen camera domains.
- Preserve uncertainty calibration.
- Meet its assigned inference cost.

If it fails those gates, retain the classical component.

---

## Phase 5 — Continental and worldwide retrieval

**Duration:** 6–12 engineering weeks after successful country validation  
**Colab:** 0–20 CU

Progress through increasingly difficult search scopes.

```text
Portugal
    → Iberian Peninsula
    → Europe
    → Europe + North America
    → Multi-continent index
    → Worldwide index
```

At each expansion, rerun identical queries without supplying a geographic hint.

### Go/no-go gates

| Metric | Worldwide target |
|---|---:|
| Ideal-motion Recall@5000, informative routes | ≥99% |
| Real-motion Recall@5000, informative routes | ≥95% |
| Top-5, informative three-minute clips | ≥90% |
| Top-1, informative three-minute clips | ≥85% |
| Warm search p95 | ≤15 seconds |
| Server working memory | ≤48 GB on a 64 GB deployment |
| Incremental update p95 | ≤250 ms |

These targets are ambitious research gates. The actual feasibility must be established empirically.

Do not silently relax the definition of an informative route to meet them.

---

## Phase 6 — High-confidence release qualification

**Duration:** Continuous, following the first worldwide prototype.

The primary release metric should be:

> Among independent drives where DRIFTGEIST declares a pinpoint lock, the probability of an incorrect lock must remain below 0.5%, supported by an appropriate confidence bound.

Secondary targets:

- At least 80% accepted coverage on predefined geometrically informative three-minute routes.
- At least 90% accepted coverage on informative ten-minute routes.
- Report unconditional coverage separately.
- Expected calibration error ≤0.02.
- No significant geographic or camera subgroup with systematically overconfident predictions.
- Stable behavior under map-version changes.
- No dependence on externally supplied geographic priors in global mode.

The three-minute and ten-minute coverage targets are objectives to test, not forecasts of achievable worldwide performance.

---

## Monthly Colab CU allocation

Country and worldwide indexing should consume desktop CPU and disk resources.

| Activity | Monthly CU ceiling |
|---|---:|
| Hardware profiling and small baseline experiments | 10 |
| RAFT, depth and calibration teacher comparisons | 35 |
| Temporal distance-correction model | 65 |
| Maneuver and uncertainty-model experiments | 30 |
| Independent replication and robustness experiments | 20 |
| Reserved for unexpected findings | 40 |
| **Total** | **200** |

Only spend the reserved 40 CUs when a specific experiment warrants them.

Google dynamically varies Colab hardware availability and resource limits, so a fixed CU-to-GPU-hour conversion would be unreliable. See the [official Colab resource FAQ](https://research.google.com/colaboratory/faq.html).

Every training run should record:

- Actual CU consumption.
- Assigned GPU.
- Frames processed.
- Accuracy improvement.
- Inference cost.
- Dataset and checkpoint versions.

The first useful training decision may be that the improved classical estimator already solves most of the distance instability.

---

# 4. Large-scale multi-video testing and autonomous iteration

## 4.1 Public ground-truth dataset acquisition

Build the evaluation system around synchronized camera and reference-position datasets.

GPS, GNSS, IMU, and reference poses are permitted **exclusively for generating evaluation labels and training supervision**. They must be inaccessible to inference.

### Recommended primary datasets

| Dataset | Useful material | Primary purpose |
|---|---|---|
| [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) | Rectified camera sequences, synchronized GPS/IMU and calibration | Initial odometry and route validation |
| [Oxford RobotCar RTK](https://robotcar-dataset.robots.ox.ac.uk/ground_truth/) | 72 traversals with postprocessed reference trajectories | Weather, lighting, seasonal consistency, left-hand traffic |
| [Boreas](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md) | Camera sequences and high-rate postprocessed Applanix poses | Snow, weather, long-term variation |
| [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset) | Hong Kong urban canyons, tunnels, loops and reference poses | Dense networks, complex junctions, difficult visibility |
| [comma2k19](https://github.com/commaai/comma2k19) | 2,019 one-minute highway segments and global camera poses | Highway ambiguity, smooth roads, speed stability |
| [nuPlan](https://nuplan.org/) | Raw sensor subset covering Boston, Pittsburgh, Las Vegas and Singapore | Diverse road layouts, grids and left-hand traffic |
| [UQ St Lucia](https://asrl.utias.utoronto.ca/~mdw/uqstluciadataset.html) | Australian driving circuit with synchronized stereo and INS/GPS | Additional camera and geographic variation |

### Initial exact sequences

Start with these identifiable recordings.

| Dataset | Sequence | Engineering purpose |
|---|---|---|
| KITTI | `2011_10_03_drive_0027_sync` | Residential turns and variable curvature |
| KITTI | `2011_10_03_drive_0042_sync` | Highway behavior |
| KITTI | `2011_09_30_drive_0028_sync` | Longer urban and residential driving |
| Boreas | `boreas-2020-11-26-13-58` | Reference traversal |
| Boreas | `boreas-2021-01-15-12-17` | Cross-condition comparison |
| UrbanNav | `UrbanNav-HK-Medium-Urban-1` | 785-second urban recording |
| UrbanNav | `UrbanNav-HK-Deep-Urban-1` | 1,536-second recording with loops |
| UrbanNav | `UrbanNav-HK-Tunnel-1` | 398-second tunnel recording |
| UQ St Lucia | `101215_153851` | Australian closed-circuit driving |

The sequence mappings are documented in the [KITTI odometry development material](https://github.com/yfcube/kitti-devkit-odom/blob/master/readme.txt) and [Boreas published splits](https://github.com/utiasASRL/pyboreas/blob/master/pyboreas/data/splits.py).

### Important dataset limitations

- **KITTI:** Account access is required for raw downloads. Use the synchronized OXTS data for absolute geographic evaluation.
- **Oxford:** Repeated traversals of a common route are useful for robustness but provide limited independent geographic diversity.
- **Boreas:** Respect the reference coordinate frame, sensor transformations, and available ground-truth splits.
- **UrbanNav:** Independently assess reference quality inside tunnels and difficult urban canyons.
- **comma2k19:** Its 33-plus hours cover a roughly 20 km California highway corridor. Its fused poses also use vision, so treat them as a separate reference-quality category.
- **nuPlan:** Use the available raw front-camera subset and verify the database coordinate reference before assigning absolute position labels. Its [database schema](https://github.com/motional/nuplan-devkit/blob/master/docs/nuplan_schema.md) documents ego poses and coordinate information.
- **UQ St Lucia:** Older GPS and INS measurements require a less stringent accuracy tier.

I checked dataset documentation and public listings. I have not downloaded or independently verified the integrity of each individual recording.

---

## 4.2 Build a geographically representative video corpus

The primary autonomous-driving datasets are geographically concentrated. A worldwide product requires an additional geographic-generalization program.

Two useful supplementary sources are:

- [NATIX multi-camera driving dataset](https://huggingface.co/datasets/natix-network-org/natix-multi-camera-driving-dataset), which includes front-camera footage and consumer GPS telemetry. Respect its noncommercial licensing and reference-quality limitations.
- [CROWD](https://crowd-dataset.github.io/), which indexes continuous driving footage across many countries and territories.

CROWD provides video identifiers and temporal metadata. It does not supply precise trajectory ground truth or redistribute the underlying videos.

Use suitably licensed material and manually verified route annotations for this category.

For locations poorly represented in public datasets, commission or collect consented drives with a separate reference logger. The original Lisbon clip should remain in the development collection because it has already influenced design decisions.

### Corpus growth targets

| Milestone | Reference footage | Geographic scope | Evaluation windows |
|---|---:|---:|---:|
| Engineering baseline | 15–25 hours | 5 regions | 200–400 |
| City validation | 100 hours | 10+ cities | 1,000+ |
| Country validation | 300 hours | 20+ cities | 3,000+ |
| Continental evaluation | 1,000 hours | 50+ cities | 10,000+ |
| Worldwide qualification | 3,000+ hours | 100+ cities, multiple continents | 30,000+ |

An evaluation window is not necessarily an independent statistical observation. Drives, repeated routes, and overlapping clips must remain grouped.

### Geographic coverage matrix

Explicitly include:

- Portuguese and Spanish roundabouts.
- Historic European street networks.
- Manhattan-style grids.
- Phoenix-style arterial grids.
- British and Japanese left-hand traffic.
- Dense Hong Kong streets.
- North American suburban networks.
- Brazilian and other South American road environments.
- South Asian mixed traffic.
- African urban and rural networks.
- Australian roads.
- Mountain passes.
- Long, nearly straight motorways.
- Regions with incomplete or outdated OSM coverage.

This matrix is as important as total recording duration.

---

## 4.3 Ground-truth quality tiers

| Tier | Reference quality | Permitted evaluation |
|---|---|---|
| A | Validated RTK or high-quality postprocessed GNSS/INS | Fine position, distance, yaw, timing and route accuracy |
| B | Good synchronized automotive GPS/INS | Road identification and moderate positional accuracy |
| C | Consumer GPS or independently reviewed route annotations | Coarse location and route sequence |
| D | Geographic metadata without verified trajectory | Exploratory robustness and qualitative testing |

Each dataset adapter should provide:

- Camera timestamps.
- Reference coordinate frame.
- Camera-to-reference extrinsics.
- Position and orientation uncertainty.
- Missing-data intervals.
- Sensor reliability flags.
- Map acquisition date.
- Verified geographic coverage.

Evaluate against independent physical positions whenever possible.

Map-matching a reference trajectory onto the same OSM graph and then treating the snapped result as perfect ground truth would conceal map errors.

---

## 4.4 Leakage-free experimental design

The split unit must be an independent geographic route family.

### Suggested partition

| Partition | Share | Allowed use |
|---|---:|---|
| Training | 55% | Fit learned motion components |
| Development | 20% | Architecture decisions and tuning |
| Calibration | 10% | Confidence fitting and threshold selection |
| Sealed test | 15% | Final independent evaluation |

Enforce the following rules:

1. All clips from one drive belong to the same partition.
2. Repeated traversals of substantially overlapping corridors remain together for geographic-generalization testing.
3. Original, blurred, compressed and augmented versions remain together.
4. Entire cities are held out.
5. Entire camera systems are held out in a separate experiment.
6. Selected countries are reserved for worldwide qualification.
7. Synthetic training routes exclude the sealed geographic evaluation regions when training a retrieval encoder.
8. Source filenames, chapter titles, embedded location metadata, and reference data are removed from inference inputs.
9. The search engine receives the complete worldwide index even for held-out locations. Access to the road network is part of the intended task.
10. The sealed test cannot be repeatedly consulted during tuning.

Use geographic buffers and directed-edge overlap checks to detect hidden route duplication.

Maintain separate benchmarks for cross-season robustness and genuinely unseen geography.

---

## 4.5 Reproducible degradation testing

For each eligible source clip, generate deterministic variants on the remote PC.

| Dimension | Cases |
|---|---|
| Privacy blur | 0, 15, 25, 35, 51, 71 |
| Input width | 320, 480, 640, 960 |
| Effective FPS | 5, 8, 12, 15 |
| Compression | High, medium, severe |
| Camera FOV | Correct, unknown, deliberately incorrect |
| Camera behavior | Stable, vibration, crop changes, digital stabilization |
| Illumination | Day, dusk, night, glare, tunnels |
| Motion | Congestion, stops, high speed, turns, smooth highway |
| Clip length | 15, 30, 60, 120, 180, 300, 600 seconds |

Maintain a canonical 35×35 test at exactly the current 480-pixel analysis width. A 35×35 kernel applied at 4K produces a materially different degradation level.

Avoid a full Cartesian product across every source. Use paired experiments and a balanced sampling design.

For example, 10,000 base windows with 12 carefully selected variants already generate 120,000 evaluation cases.

---

## 4.6 Metrics that matter

### Motion-estimation metrics

- Integrated yaw error over 5, 10, 30 and 60 seconds.
- Per-maneuver signed angle error.
- Absolute and relative segment-distance error.
- Global distance scale error.
- Local scale variation after one global alignment.
- Distance error on open roads versus narrow streets.
- Stop detection precision, recall and F1.
- Compound maneuver detection and timing error.
- Uncertainty interval coverage.

### Retrieval metrics

- Recall@10, @100, @1,000 and @5,000.
- Rank of the first viable ground-truth seed.
- Candidate survival after each pruning operation.
- Number of decoded postings.
- Candidate counts by environment.
- Cold and warm latency.
- Memory usage.

### Localization metrics

A proposed strict route-success criterion requires all of:

- Endpoint error ≤25 m.
- At least 90% directed-route overlap by distance.
- At least 95% temporal observation coverage.
- No substantial unexplained detour.

Also report:

- Top-1 and Top-5 route success.
- Per-second median, P90 and P95 position errors.
- Along-road and cross-road error.
- Correct direction of travel.
- Time to first correct lock.
- Time to first persistent correct lock.
- False locks per drive and per hour.
- Distance traveled before localization.
- Recovery time after tracking loss.

Use tolerances appropriate to the ground-truth quality tier.

### Calibration metrics

- Reliability diagrams.
- Brier score.
- Negative log-likelihood.
- Expected calibration error.
- Precision versus accepted coverage.
- Empirical coverage of 50%, 90% and 95% geographic credible regions.

The most important visualization for this project will be **precision versus coverage**.

A system that correctly localizes 99.7% of accepted trajectories at 70% coverage may be more valuable than one that returns a location for every clip while making frequent confident errors.

---

## 4.7 Automated failure attribution

Every failed example should automatically trigger controlled diagnostic reruns.

| Diagnostic rerun | What it isolates |
|---|---|
| Ground-truth yaw + ground-truth distance | Map geometry, search algorithm and intrinsic ambiguity |
| Ground-truth yaw + estimated distance | Distance-estimation failure |
| Estimated yaw + ground-truth distance | Rotation-estimation failure |
| True geographic region supplied | Worldwide retrieval failure |
| True route anchor supplied | Anchor initialization failure |
| Expanded beam and relaxed candidate cap | Search-pruning failure |
| Ground-truth route forced into final refinement | Ranking or scoring failure |
| Alternate historical map snapshot | Map-version mismatch |
| Original versus blurred paired input | Privacy degradation sensitivity |
| Exact video prefixes | Future-information leakage |

An example machine-readable diagnostic:

```json
{
  "clip_id": "drive_008431",
  "blur_kernel": 35,
  "search_scope": "world",
  "top1_endpoint_error_m": 1840,
  "ground_truth_retrieved": true,
  "ground_truth_survived_beam": false,
  "oracle_distance_success": true,
  "oracle_yaw_success": false,
  "primary_failure": "LOCAL_DISTANCE_SCALE",
  "secondary_failure": "BEAM_PRUNING"
}
```

The values above illustrate the proposed schema.

Attribute multiple causes where necessary. Replacing one component with its oracle can change which downstream failure becomes visible.

### Recommended failure categories

```text
VIDEO_DECODE
VIDEO_DISCONTINUITY
CAMERA_CALIBRATION
ROTATION_ESTIMATION
GROUND_PLANE_FAILURE
GLOBAL_SCALE
LOCAL_DISTANCE_SCALE
MANEUVER_SEGMENTATION
MAP_MISSING
MAP_TOPOLOGY
INDEX_RECALL
ANCHOR_SELECTION
BEAM_PRUNING
TEMPORAL_ALIGNMENT
FINAL_RANKING
CONFIDENCE_CALIBRATION
INTRINSIC_AMBIGUITY
```

This turns engineering iteration into an evidence-driven process.

---

## 4.8 Autonomous iteration protocol

The remote PC should operate as a controlled evaluation worker.

```text
Versioned experiment configuration
                │
                ▼
      Load immutable benchmark
                │
                ▼
       Run changed components
                │
                ▼
        Collect stage metrics
                │
                ▼
      Run oracle diagnostics
                │
                ▼
     Group failures by root cause
                │
                ▼
     Compare against incumbent
                │
          ┌─────┴─────┐
          ▼           ▼
       Promote      Reject
          │           │
          └─────┬─────┘
                ▼
       Next bounded experiment
```

### Experiment rules

- Maintain one frozen incumbent and separately versioned challengers.
- Change one major component at a time until its effect is understood.
- Use paired comparisons on identical clips.
- Cache intermediate motion outputs so matcher experiments do not require video reprocessing.
- Record code version, map checksum, data split, hardware, runtime and configuration.
- Use geographic or drive-level bootstrap confidence intervals.
- Prevent systematic evaluation against the sealed test set.
- Automatically reject changes exceeding resource or safety gates.
- Allocate additional Colab compute only to promising experiments.

### Promotion criteria

A challenger is promoted when it:

1. Improves the primary development objective by a statistically credible amount.
2. Preserves or improves accepted-location precision.
3. Avoids material deterioration in difficult geographic groups.
4. Meets its resource budget.
5. Passes all correctness and privacy regressions.

### Stopping criteria

Stop tuning a specific component when:

- Three successive adequately powered experiments improve Top-1 by less than 0.5 percentage points and produce no meaningful coverage gain.
- Oracle tests establish that another stage dominates the remaining failures.
- The relevant physical ambiguity ceiling has been approached.
- Continued improvement requires a disproportionate compute increase.
- The allocated experiment budget is exhausted.

Retire and replace a sealed test set after it has materially influenced subsequent engineering decisions.

### Statistical qualification

For zero observed incorrect locks among \(n\) independent accepted drives, the one-sided 95% binomial upper bound is

\[
p_{\text{error,upper}}=1-0.05^{1/n}
\]

| Desired upper bound | Independent accepted drives with zero failures |
|---|---:|
| 1% | 299 |
| 0.5% | 598 |
| 0.1% | 2,995 |

A thousand consecutive timestamps from one successful drive cannot provide this evidence.

Use independent drives, account for route-family correlation, and publish confidence intervals by relevant geographic group.

---

## 4.9 Local Mac disk hygiene

The Mac should remain a development and visualization machine.

### Proposed storage policy

| Asset | Location | Retention |
|---|---|---|
| Source code and environment | Mac | Persistent |
| Small regression fixtures | Mac | Persistent, ≤1 GB |
| City graph cache | Mac | LRU, ≤2 GB |
| Temporary video jobs | Mac | Delete after use by default |
| Small motion-feature cache | Mac | LRU, ≤1 GB |
| Worldwide OSM data | Remote PC | Persistent |
| Raw public datasets | Remote PC or appropriate external storage | Managed by dataset policy |
| Training checkpoints | Remote PC | Retain best and selected reproducibility checkpoints |
| Benchmark outputs | Remote PC | Compressed, versioned |
| Colab runtime datasets | Colab temporary storage | Disposable |

At 8 Hz and roughly 128 bytes per motion frame, one hour of extracted motion represents approximately 3.7 MB before additional compression.

That makes it feasible to keep thousands of hours of motion features available for repeated matching experiments without retaining all source videos on the Mac.

For permitted remote processing, transmit only the required feature packet whenever possible, with authenticated encrypted communication.

---

# 5. Hard physical limits and honest failure modes

## 5.1 Motion does not uniquely determine global position

Suppose two geographically distinct road trajectories satisfy

\[
P_2(s)=R\,P_1(s)+t
\]

where \(R\) is a rotation and \(t\) a translation.

They produce identical relative trajectory geometry.

Without absolute heading or location observations, DRIFTGEIST cannot distinguish them from motion alone.

If global scale is uncertain, an additional family of equivalent trajectories becomes possible:

\[
P_2(s)=aR\,P_1(s)+t
\]

for admissible scale \(a\).

Improving the optical flow cannot resolve an exact geometric equivalence.

## 5.2 Fundamental ambiguity categories

| Situation | Fundamental difficulty | Correct system response |
|---|---|---|
| Straight highway for three minutes | Many equivalent starting positions | Remain ambiguous |
| Perfect rectangular grid | Repeated translated and rotated paths | Return multiple compatible regions |
| Repeated identical intersections | Insufficient distinguishing sequence | Accumulate further motion |
| Vehicle stationary throughout clip | No observed displacement | Insufficient motion |
| Unknown camera height with weak geometry | Absolute scale unobservable | Preserve scale distribution |
| Severe blur with textureless road | Translation poorly observable | Increase uncertainty |
| Edited or accelerated video | Physical timing inconsistency | Detect and segment or reject |
| Camera moving independently | Camera motion differs from vehicle motion | Reject rigid-motion assumptions |
| Road missing from OSM | Correct hypothesis outside index | Report map incompatibility |
| Parallel carriageways | Similar geometry within map and measurement uncertainty | Report road-level ambiguity |

A correct user experience must permit all of these outcomes.

## 5.3 Quantifying geometric identifiability

Construct a geometry-only oracle benchmark.

For each reference trajectory:

1. Use accurate reference motion.
2. Remove absolute location, orientation and metadata.
3. Search the relevant map scope.
4. Identify geographically distinct routes compatible with the measurement tolerances.
5. Repeat with increasingly realistic noise.

Define a compatible route family

\[
\mathcal C_\epsilon(z)=
\{r:D(z,r)\leq\epsilon\}
\]

where \(D\) incorporates allowed distance, curvature, yaw and timing deviations.

Group equivalent route variants before counting candidates.

Report:

- Number of compatible geographic clusters.
- Best-versus-second likelihood ratio.
- Geographic entropy.
- Effective number of hypotheses.
- Credible-region area.
- Observation length required to reject the strongest alternatives.

For a posterior distribution \(p_i\),

\[
H=-\sum_i p_i\log p_i
\]

and

\[
N_{\text{eff}}=e^H
\]

A single dominant solution has an effective hypothesis count close to one. Ten equally supported alternatives produce an effective count of ten.

These statistics must account for unresolved search mass. A search that retains only one survivor does not establish uniqueness.

### The scale of the worldwide problem

Using the proposed 112 million directed road kilometers and a nominal 20-meter starting-position resolution produces approximately 5.6 billion possible starting intervals.

A uniform starting-position model would contain roughly

\[
\log_2(5.6\times10^9)\approx32.4
\]

bits of uncertainty.

Distinctive maneuver combinations can remove a substantial amount of uncertainty. Repeated straight segments and identical grid turns contribute very little.

This is a useful sizing intuition. It is not a universal bound on the number of turns needed because road observations and route priors are strongly correlated.

---

## 5.4 What the Lisbon result specifically suggests

The two leading Lisbon candidates had lengths of approximately:

- Correct route — 1,394 m.
- Alameda dos Oceanos alternative — 985 m.

Their ratio is

\[
\frac{1394}{985}\approx1.415
\]

If an independent distance estimator obtained sufficiently reliable global scale, these candidates would become much easier to separate.

The symmetric fractional uncertainty intervals around their lengths cease to overlap when the uncertainty falls below approximately

\[
\frac{1394-985}{1394+985}=17.2\%
\]

Under an illustrative log-distance model with standard deviation 0.10 and an unbiased measurement centered on the true distance, the length discrepancy alone contributes approximately six log-likelihood units in favor of the correct candidate.

That calculation assumes reliable metric scale and independent evidence. The current video estimator has not demonstrated those properties.

The compound roundabout signatures provide a second opportunity for discrimination even when global scale remains uncertain.

**The immediate Lisbon objective should therefore be to separate those two candidates using stable relative distances, defensible metric uncertainty, and explicitly modeled chicanes.** Increasing arbitrary penalties until the known answer wins would risk overfitting.

---

# 6. Recommended first 30 days

| Week | Primary work | Concrete outcome |
|---|---|---|
| 1 | Correctness, privacy, causality and benchmark instrumentation | Trustworthy measurement baseline |
| 2 | Ground-plane speed, rotation compensation, scale uncertainty | Quantified reduction of open-road and narrow-street speed swings |
| 3 | Compound maneuvers, multi-anchor verification, real-video evaluation | Demonstrated improvement across unseen driving sequences |
| 4 | Portugal PBF ingestion and first maneuver-pair index | First blind country-wide retrieval prototype |

**Recommended Colab expenditure during these first 30 days: 0–10 CU.**

There is enough demonstrated classical and architectural headroom to justify delaying significant neural training.

---

# Final architectural verdict

DRIFTGEIST's strongest opportunity is the combination of three capabilities:

1. **Recover a stable geometric trajectory from strongly degraded video.**
2. **Retrieve plausible locations from a worldwide road index without a user-provided geographic hint.**
3. **Determine reliably when the available evidence identifies one location.**

The current implementation has already demonstrated a promising portion of the first capability and a useful local matching engine.

The most actionable finding is the perfect-flow experiment. It establishes a concrete explanation for much of the observed speed instability and gives a relatively inexpensive path toward improvement.

The largest remaining research risk is worldwide candidate discrimination, particularly on repetitive road networks.

I would prioritize the engineering work in this order:

**Correctness → ground-plane distance → compound maneuvers → real-video benchmark → probabilistic verification → country retrieval → worldwide indexing → specialized neural improvements.**

The eventual success criterion should be that DRIFTGEIST can accept a blurred driving video from anywhere on Earth, independently search the available road network, return an accurate location when supported by the evidence, and explicitly communicate uncertainty when the geometry remains non-unique.