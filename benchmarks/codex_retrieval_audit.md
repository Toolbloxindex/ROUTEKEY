Implemented the retrieval and calibration upgrade within the four authorized files.

**Both requested shards achieved 5/5 strict Top-1, 5/5 Top-5, and zero false locks. All three cross-country negatives returned `OUT_OF_MAP`.**

One unrelated video-motion regression prevents a fully green test suite.

## Benchmark results

Fixed +15% speed bias, 3.5°/s yaw noise, and the repository benchmark seeds.

| Metric | Luxembourg | Karlsruhe-Regbez |
|---|---:|---:|
| Originally reported Top-1 | 3/5 | 0/5 |
| New strict Top-1 | **5/5** | **5/5** |
| New Top-5 | **5/5** | **5/5** |
| Correct PINPOINT_LOCKs | 3 | 4 |
| False locks | **0** | **0** |
| Mean query time | **0.6092 s** | **1.0214 s** |
| Maximum query time | 0.8601 s | 1.4985 s |
| Directed overlap | 100% | 100% |

All ten winning routes had endpoint errors between **0.03 and 3.88 metres**.

I also ran the checked-in `run_multi_continent_blind_suite(5)` with its original randomized speed-bias recipe.

| Shard | Top-1 | Top-5 | False locks | Mean query |
|---|---:|---:|---:|---:|
| Luxembourg | 5/5 | 5/5 | 0 | 605.1 ms |
| Karlsruhe-Regbez | 5/5 | 5/5 | 0 | 1,033.4 ms |

The original five-route command was unavailable. Using seeds `1000 + 37i`, my independently measured pre-change fixed-bias baseline was 4/5 Luxembourg and 2/5 Karlsruhe, with mean query times of 10.2896 s and 17.0926 s respectively.

## Stage 1 diagnosis

Karlsruhe true-tile ranks before editing, using the best-ranked ground-truth tile when a route crossed boundaries.

| Seed | A | B | C | Old RRF | New B2 | New RRF | Final corridor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 215 | 43 | 120 | 60 | 5 | 12 | **1** |
| 1037 | 219 | 61 | 109 | 79 | 62 | 41 | **1** |
| 1074 | 62 | 509 | 102 | 195 | 68 | 57 | **1** |
| 1111 | 68 | 44 | 404 | 31 | 11 | 13 | **1** |
| 1148 | — | 29 | 81 | 27 | 56 | 72 | **1** |

Raw RRF still misses some true tiles. The decisive improvement came from verifying connected road geometry across the shard before selecting corridors.

Implemented:

- BM25-style turn-density normalization.
- Numba-compiled connected turn triples with scale-invariant log-distance ratios.
- Parallel bidirectional junction screening and fine scale refinement.
- Ten spatially distinct corridors with a shared verification beam.
- Schema version 2 with automatic stale-cache rejection.

## Index performance

Measured with warmed Numba kernels. All three indexes passed persistence and reload equivalence checks.

| Shard | Edges | Triple postings | Build | Reload |
|---|---:|---:|---:|---:|
| Luxembourg | 102,400 | 327,400 | 0.5852 s | 0.0506 s |
| Karlsruhe | 477,406 | 1,963,640 | **2.1070 s** | 0.1414 s |
| Portugal | 2,379,767 | 11,757,441 | **7.7953 s** | 1.2355 s |

An additional Portugal stress run achieved 4/5 strict Top-1, four correct locks, and zero false locks.

## False-lock calibration

The new posterior accounts for full-region size, absolute Stage 3 errors, local turn alignment, coverage, and competing spatial modes. Duplicate scale hypotheses no longer inflate confidence.

The three Karlsruhe-to-Luxembourg negatives produced the following results.

| Seed | Score | Stage 3 | Heading MAE | RMS | Relative error | p_null | N_eff |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1000 | −47.91 | −28.17 | 10.0° | 13.3 m | 0.0606 | 0.9511 | 1.00 |
| 1037 | −60.36 | −47.38 | 10.7° | 20.4 m | 0.1164 | 1.0000 | 1.22 |
| 1074 | −68.76 | −53.73 | 10.5° | 23.6 m | 0.1914 | 0.9999 | 1.00 |

**False locks dropped from 2/3 to 0/3** on these negatives.

The first negative demonstrates why the additional local turn-alignment gate matters. Its heading and relative shape errors passed the proposed thresholds, but its local bend error was 8.99°.

## Test results

**31 passed, 1 failed in 55.01 seconds.**

- All nine retrieval tests passed.
- All matcher and OSM tests passed.
- Both server privacy tests passed.
- All standalone video VO tests passed.

The remaining failure was `test_phase05_and_phase1.py::test_wall_width_speed_invariance`. It reproduced in isolation with a **1.2627×** speed swing against the 1.12× limit. It calls `extract_video_motion` directly. I preserved your explicit restriction on editing `video_vo.py` and that test.

The sandbox also blocked FastAPI's local socket wakeup. Escalation requests failed, so I ran the unchanged suite with a test-process-only asyncio polling configuration.

## Files changed

- `driftgeist/retrieval.py`
- `driftgeist/matcher.py`
- `driftgeist/server.py`
- `tests/test_retrieval.py`

No edits outside the authorized scope. Zero false locks is the measured result across the reported benchmarks, not a guarantee for every possible trajectory.