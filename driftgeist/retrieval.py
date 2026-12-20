"""3-Channel Hybrid Global/Country Retrieval Engine for DRIFTGEIST.

Rapidly narrows a city or country-scale ``RoadGraph`` (2k to 500k+ directed edges)
down to a handful of spatially connected multi-tile corridor ``RoadGraph`` subgraphs
suitable for exact Numba Turn-Anchored Beam Search — using zero GPS and zero visual OCR.

Architecture:
  * Channel A — Structural Anchor Index (roundabouts, sharp hairpins >= 115 deg, tunnels)
    with soft driving-side compatibility bonus (RHT -> CCW +1, LHT -> CW -1).
  * Channel B — Tile-Deduplicated Turn-Pair WAND Inverted Index (15 deg angle bins x
    20 log-distance bins 25..1200 m, exact tile-level IDF, 5 global speed-scale probes
    with +-1 neighbor smoothing, scale-consistent max pooling and tile length normalization).
  * Channel B2 — Connected triples of legal turns indexed by signed angles and
    log distance ratio, independent of global speed scale.
  * Channel C — Corridor Geometric Signature FAISS Index (12-D L2-normalized multiscale
    curvature / signed bend / sin-cos turn-density / roundabout & tunnel descriptors over
    ~350 m greedy straightest-continuation road corridors).
  * Reciprocal Rank Fusion (RRF), bidirectional junction screening, and dynamic
    halo expansion around spatially distinct seeds.
"""

from __future__ import annotations

import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

# On macOS (Darwin), importing faiss-cpu alongside OpenCV/NumPy triggers a fatal
# duplicate libomp.dylib abort (OMP Error #15). Use pure NumPy BLAS (Apple Accelerate)
# on macOS, or whenever faiss is not installed.
if sys.platform == "darwin":
    faiss = None
else:
    try:
        import faiss
    except Exception:
        faiss = None

from driftgeist.matcher import _curve_pivots
from driftgeist.osm_graph import EARTH_RADIUS_M, RoadGraph, latlon_to_enu


class _NumpyFlatIPIndex:
    """Exact inner-product index using NumPy BLAS (Apple Accelerate on macOS; zero libomp conflict)."""

    def __init__(self, vecs: np.ndarray) -> None:
        self._vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        self.ntotal = int(self._vecs.shape[0])

    def search(self, q_mat: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        n_q = int(q_mat.shape[0])
        if self.ntotal == 0 or n_q == 0 or k <= 0:
            return np.empty((n_q, 0), dtype=np.float32), np.empty((n_q, 0), dtype=np.int64)
        k_eff = min(int(k), self.ntotal)
        sims = np.asarray(q_mat, dtype=np.float32) @ self._vecs.T
        if k_eff < self.ntotal:
            part = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
            part_vals = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-part_vals, axis=1)
            idxs = np.take_along_axis(part, order, axis=1).astype(np.int64)
            dists = np.take_along_axis(part_vals, order, axis=1).astype(np.float32)
        else:
            idxs = np.argsort(-sims, axis=1).astype(np.int64)
            dists = np.take_along_axis(sims, idxs, axis=1).astype(np.float32)
        return dists, idxs

SCHEMA_VERSION = 2

# RRF fusion parameters
RRF_K = 60.0
CHANNEL_A_WEIGHT = 1.20
CHANNEL_B_WEIGHT = 2.20
CHANNEL_B2_WEIGHT = 3.0
CHANNEL_C_WEIGHT = 0.18
CHANNEL_C_FALLBACK_WEIGHT = 0.75

# Channel A constants
HAIRPIN_MIN_DEG = 115.0
HAIRPIN_MAX_DEG = 172.0
ROUNDABOUT_ABS_TURN_MIN_DEG = 95.0

# Channel B constants (Turn-Pair Inverted Index)
TP_MIN_TURN_DEG = 22.0
TP_MAX_TURN_DEG = 180.0
TP_STRAIGHT_DEG = 18.0
TP_MIN_DIST_M = 12.0
TP_MAX_DIST_M = 1200.0
TP_MAX_HOPS = 18
TP_MAX_PAIRS_PER_TURN = 6
# Postings already deduplicate each tile, and a dense tile may have eight
# times the average number of turns. Temper the remaining length advantage.
TP_DENSITY_B = 0.04

TP_ANGLE_STEP_DEG = 15.0
TP_ANGLE_BIN_MIN = -12
TP_ANGLE_BIN_MAX = 12
TP_N_ANGLE_BINS = TP_ANGLE_BIN_MAX - TP_ANGLE_BIN_MIN + 1  # 25
TP_DIST_MIN_M = 25.0
TP_DIST_MAX_M = 1200.0
TP_N_DIST_BINS = 20
TP_TOTAL_KEYS = 1 << 15  # bit-packed: ((b1+12) << 10) | ((b2+12) << 5) | bd (max 25,363)

TP_LOG_DIST_MIN = math.log(TP_DIST_MIN_M)
TP_LOG_DIST_SPAN = math.log(TP_DIST_MAX_M) - TP_LOG_DIST_MIN
TT_LOG_STEP = 0.13
TT_RATIO_CENTER = 31
TT_TOTAL_KEYS = 1 << 21  # three signed 5-bit angle bins and a 6-bit log ratio
SPEED_SCALES_B = np.array([0.72, 0.86, 1.0, 1.18, 1.38], dtype=np.float32)
SPEED_SCALE_PRIOR_B = np.array([0.94, 0.98, 1.0, 0.98, 0.94], dtype=np.float32)

# Channel C constants (Corridor FAISS Index)
CORRIDOR_STEP_M = 8.0
CORRIDOR_N_BINS = 44  # 44 * 8 m = 352 m (~350 m)
CORRIDOR_LEN_M = CORRIDOR_STEP_M * CORRIDOR_N_BINS
CORRIDOR_MIN_LEN_M = 210.0
CORRIDOR_SPACING_M = 250.0
CORRIDOR_DESC_DIM = 12
MAX_CORRIDORS = 60_000
MAX_RAW_CORRIDORS = 180_000
IVF_THRESHOLD = 25_000
SPEED_SCALES_C = (0.8, 1.0, 1.25)
FAISS_TOPK = 256

# Neighbor offsets (db1, db2, dbd, weight) for Channel B smoothing:
# exact=1.0, +-1 single-axis adjacent angle/distance bin=0.5
def _build_neighbor_offsets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o1: list[int] = []
    o2: list[int] = []
    od: list[int] = []
    ow: list[float] = []
    for d1, d2, dd, w in (
        (0, 0, 0, 1.0),
        (-1, 0, 0, 0.5),
        (1, 0, 0, 0.5),
        (0, -1, 0, 0.5),
        (0, 1, 0, 0.5),
        (0, 0, -1, 0.5),
        (0, 0, 1, 0.5),
    ):
        o1.append(d1)
        o2.append(d2)
        od.append(dd)
        ow.append(w)
    return (
        np.array(o1, dtype=np.int32),
        np.array(o2, dtype=np.int32),
        np.array(od, dtype=np.int32),
        np.array(ow, dtype=np.float32),
    )


_NB_DB1, _NB_DB2, _NB_DBD, _NB_W = _build_neighbor_offsets()


# ---------------------------------------------------------------------------
# Tile helpers
# ---------------------------------------------------------------------------

def _tile_iy(tile_id: int) -> int:
    return (int(tile_id) >> 16) & 0xFFFF


def _tile_ix(tile_id: int) -> int:
    return int(tile_id) & 0xFFFF


def _pack_tile(iy: int, ix: int) -> int:
    return ((int(iy) & 0xFFFF) << 16) | (int(ix) & 0xFFFF)


def _tile_center_latlon(tile_id: int, tile_deg: float) -> tuple[float, float]:
    iy = _tile_iy(tile_id)
    ix = _tile_ix(tile_id)
    lat = (iy + 0.5) * tile_deg - 90.0
    lon = (ix + 0.5) * tile_deg - 180.0
    return lat, lon


def _tile_size_m(tile_deg: float, origin_lat: float) -> float:
    height_m = math.radians(tile_deg) * EARTH_RADIUS_M
    cos_lat = max(math.cos(math.radians(origin_lat)), 0.05)
    width_m = height_m * cos_lat
    return max(200.0, min(height_m, width_m))


def compute_dynamic_halo_rings(est_dist_m: float, tile_deg: float, origin_lat: float) -> int:
    """Dynamic multi-ring halo expansion sized to cover ``1.65x`` the estimated route length."""
    tile_m = _tile_size_m(tile_deg, origin_lat)
    rings = int(math.ceil((max(0.0, float(est_dist_m)) * 1.65) / tile_m))
    return max(1, min(4, rings))


def _highway_priority_tier(hw: str, is_rb: int, is_tun: int) -> int:
    if is_rb > 0 or is_tun > 0:
        return 0
    if hw in (
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary_link",
        "tertiary_link",
    ):
        return 0
    if hw in ("unclassified", "residential"):
        return 1
    return 2


def _quantize_angle_bin(angle_deg: float) -> int:
    b = int(round(angle_deg / TP_ANGLE_STEP_DEG))
    if b < TP_ANGLE_BIN_MIN:
        return TP_ANGLE_BIN_MIN
    if b > TP_ANGLE_BIN_MAX:
        return TP_ANGLE_BIN_MAX
    return b


def _quantize_dist_bin(dist_m: float) -> int:
    d = max(TP_DIST_MIN_M, min(TP_DIST_MAX_M, dist_m))
    frac = (math.log(d) - TP_LOG_DIST_MIN) / TP_LOG_DIST_SPAN
    bd = int(round(frac * (TP_N_DIST_BINS - 1)))
    if bd < 0:
        return 0
    if bd >= TP_N_DIST_BINS:
        return TP_N_DIST_BINS - 1
    return bd


def _pack_turn_pair_key(b1: int, b2: int, bd: int) -> int:
    return ((b1 - TP_ANGLE_BIN_MIN) << 10) | ((b2 - TP_ANGLE_BIN_MIN) << 5) | bd


# ---------------------------------------------------------------------------
# Numba JIT kernels
# ---------------------------------------------------------------------------

@njit(cache=True)
def _wrap_angle_nb(a: float) -> float:
    twopi = 2.0 * math.pi
    r = (a + math.pi) % twopi
    if r < 0.0:
        r += twopi
    return r - math.pi


@njit(cache=True)
def _is_forbidden_nb(from_e: int, to_e: int, forbidden_packed: np.ndarray) -> bool:
    n = len(forbidden_packed)
    if n == 0:
        return False
    target = (np.int64(from_e) << 32) | (np.int64(to_e) & np.int64(0xFFFFFFFF))
    lo = 0
    hi = n - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        val = forbidden_packed[mid]
        if val == target:
            return True
        if val < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


@njit(cache=True)
def _pack_tp_key_nb(turn1_deg: float, turn2_deg: float, dist_m: float) -> np.int32:
    b1 = int(math.floor(turn1_deg / 15.0 + 0.5))
    if b1 < -12:
        b1 = -12
    elif b1 > 12:
        b1 = 12
    b2 = int(math.floor(turn2_deg / 15.0 + 0.5))
    if b2 < -12:
        b2 = -12
    elif b2 > 12:
        b2 = 12
    d = dist_m
    if d < 25.0:
        d = 25.0
    elif d > 1200.0:
        d = 1200.0
    log_min = math.log(25.0)
    log_span = math.log(1200.0) - log_min
    bd = int(math.floor(((math.log(d) - log_min) / log_span) * 19.0 + 0.5))
    if bd < 0:
        bd = 0
    elif bd > 19:
        bd = 19
    return np.int32(((b1 + 12) << 10) | ((b2 + 12) << 5) | bd)


@njit(cache=True)
def _extract_hairpins_nb(
    node_out_offsets: np.ndarray,
    node_out_edges: np.ndarray,
    edge_v: np.ndarray,
    edge_rev: np.ndarray,
    edge_start_heading: np.ndarray,
    edge_end_heading: np.ndarray,
    edge_is_roundabout: np.ndarray,
    edge_tile_id: np.ndarray,
    forbidden_packed: np.ndarray,
    min_deg: float,
    max_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_edges = len(edge_v)
    min_rad = min_deg * math.pi / 180.0
    max_rad = max_deg * math.pi / 180.0
    rad2deg = 180.0 / math.pi

    # Pass 1: count
    cnt = 0
    for e_in in range(n_edges):
        if edge_is_roundabout[e_in] > 0:
            continue
        v = edge_v[e_in]
        rev_in = edge_rev[e_in]
        h_in = float(edge_end_heading[e_in])
        o0 = node_out_offsets[v]
        o1 = node_out_offsets[v + 1]
        for oo in range(o0, o1):
            e_out = node_out_edges[oo]
            if e_out == e_in or e_out == rev_in or edge_is_roundabout[e_out] > 0:
                continue
            if _is_forbidden_nb(e_in, e_out, forbidden_packed):
                continue
            dt = abs(_wrap_angle_nb(float(edge_start_heading[e_out]) - h_in))
            if min_rad <= dt <= max_rad:
                cnt += 1

    out_tile = np.empty(cnt, dtype=np.uint32)
    out_deg = np.empty(cnt, dtype=np.float32)
    idx = 0
    for e_in in range(n_edges):
        if edge_is_roundabout[e_in] > 0:
            continue
        v = edge_v[e_in]
        rev_in = edge_rev[e_in]
        h_in = float(edge_end_heading[e_in])
        t_in = edge_tile_id[e_in]
        o0 = node_out_offsets[v]
        o1 = node_out_offsets[v + 1]
        for oo in range(o0, o1):
            e_out = node_out_edges[oo]
            if e_out == e_in or e_out == rev_in or edge_is_roundabout[e_out] > 0:
                continue
            if _is_forbidden_nb(e_in, e_out, forbidden_packed):
                continue
            dt = _wrap_angle_nb(float(edge_start_heading[e_out]) - h_in)
            adt = abs(dt)
            if min_rad <= adt <= max_rad:
                out_tile[idx] = t_in
                out_deg[idx] = np.float32(dt * rad2deg)
                idx += 1
    return out_tile, out_deg


@njit(cache=True)
def _pack_tt_key_nb(a: float, b: float, c: float, d12: float, d23: float) -> int:
    b1 = int(math.floor(a / TP_ANGLE_STEP_DEG + 0.5)) + 12
    b2 = int(math.floor(b / TP_ANGLE_STEP_DEG + 0.5)) + 12
    b3 = int(math.floor(c / TP_ANGLE_STEP_DEG + 0.5)) + 12
    br = int(math.floor(math.log(d23 / d12) / TT_LOG_STEP + 0.5)) + TT_RATIO_CENTER
    return (b1 << 16) | (b2 << 11) | (b3 << 6) | br


@njit(cache=True)
def _turn_successors_nb(out_offsets, out_edges, edge_v, rev, length, start_h, end_h, forbidden):
    """For each departing edge, cache legal next turns along its straightest continuation."""
    n = len(edge_v)
    shape = (n, TP_MAX_PAIRS_PER_TURN)
    next_edge = np.empty(shape, np.int32)
    angle = np.empty(shape, np.float32)
    distance = np.empty(shape, np.float32)
    count = np.zeros(n, np.int8)
    for first in range(n):
        e = first
        d = 0.0
        found = 0
        for _ in range(TP_MAX_HOPS):
            d += length[e]
            if d > TP_MAX_DIST_M:
                break
            v = edge_v[e]
            straight = -1
            best = TP_STRAIGHT_DEG
            for oi in range(out_offsets[v], out_offsets[v + 1]):
                ne = out_edges[oi]
                if ne == e or ne == rev[e] or _is_forbidden_nb(e, ne, forbidden):
                    continue
                a = math.degrees(_wrap_angle_nb(start_h[ne] - end_h[e]))
                if abs(a) < best:
                    straight = ne
                    best = abs(a)
                elif TP_MIN_TURN_DEG <= abs(a) <= TP_MAX_TURN_DEG and d >= TP_MIN_DIST_M:
                    next_edge[first, found] = ne
                    angle[first, found] = a
                    distance[first, found] = d
                    found += 1
                    if found == TP_MAX_PAIRS_PER_TURN:
                        break
            if straight < 0 or straight == first or found == TP_MAX_PAIRS_PER_TURN:
                break
            e = straight
        count[first] = found
    return next_edge, angle, distance, count


@njit(cache=True)
def _turn_postings_nb(tile_offsets, tile_edges, tiles, out_offsets, out_edges, edge_v,
                      rev, start_h, end_h, forbidden, successors):
    """Join two walks at the *same directed edge*. Deduplicate before sorting by key."""
    next_edge, angle, distance, count = successors
    seen_b = np.full(TP_TOTAL_KEYS, -1, np.int32)
    seen_b2 = np.full(TT_TOTAL_KEYS, -1, np.int32)
    turn_count = np.zeros(len(tiles), np.int32)
    turn_masks = np.zeros(len(edge_v), np.uint32)
    pairs = np.empty(max(len(edge_v), 256), np.int64)
    triples = np.empty(max(2 * len(edge_v), 256), np.int64)
    npair = ntriple = 0
    for ti in range(len(tiles)):
        tid = np.int64(tiles[ti])
        for ei in range(tile_offsets[ti], tile_offsets[ti + 1]):
            e0 = tile_edges[ei]
            v = edge_v[e0]
            for oi in range(out_offsets[v], out_offsets[v + 1]):
                e1 = out_edges[oi]
                if e1 == e0 or e1 == rev[e0] or _is_forbidden_nb(e0, e1, forbidden):
                    continue
                a = math.degrees(_wrap_angle_nb(start_h[e1] - end_h[e0]))
                # Keep the legal single-turn vocabulary too. A curved link can
                # spoil both longer keys without invalidating the junction.
                angle_bin = int(math.floor(a / TP_ANGLE_STEP_DEG + 0.5)) + 12
                turn_masks[e0] |= 1 << angle_bin
                if not TP_MIN_TURN_DEG <= abs(a) <= TP_MAX_TURN_DEG:
                    continue
                turn_count[ti] += 1
                for j in range(count[e1]):
                    e2 = next_edge[e1, j]
                    if e2 == e0 or e2 == rev[e0]:
                        continue
                    b = angle[e1, j]
                    d12 = distance[e1, j]
                    key = _pack_tp_key_nb(a, b, d12)
                    if seen_b[key] != ti:
                        seen_b[key] = ti
                        if npair == len(pairs):
                            pairs = np.concatenate((pairs, np.empty_like(pairs)))
                        pairs[npair] = (np.int64(key) << 32) | tid
                        npair += 1
                    if d12 < TP_DIST_MIN_M:
                        continue
                    for k in range(count[e2]):
                        d23 = distance[e2, k]
                        if d23 < TP_DIST_MIN_M:
                            continue
                        key = _pack_tt_key_nb(a, b, angle[e2, k], d12, d23)
                        if seen_b2[key] == ti:
                            continue
                        seen_b2[key] = ti
                        if ntriple == len(triples):
                            triples = np.concatenate((triples, np.empty_like(triples)))
                        triples[ntriple] = (np.int64(key) << 32) | tid
                        ntriple += 1
    return pairs[:npair], triples[:ntriple], turn_count, turn_masks


def _posting_csr(packed: np.ndarray, n_tiles: int) -> tuple[np.ndarray, ...]:
    packed.sort()
    keys = (packed >> 32).astype(np.int32)
    starts = np.flatnonzero(np.diff(keys, prepend=np.int32(-1))).astype(np.int32)
    offsets = np.append(starts, np.int32(len(keys)))
    idf = np.log((n_tiles + 1.0) / (np.diff(offsets) + 1.0)).astype(np.float32)
    return keys[starts], offsets, packed.astype(np.uint32), idf


@njit(cache=True)
def _query_channel_b2_nb(triples, key_to_slot, offsets, tile_idx, idf, n_tiles):
    """Pool adjacent bins once per query triple and tile, including across angle boundaries."""
    scores = np.zeros(n_tiles, np.float64)
    best = np.zeros(n_tiles, np.float64)
    for i in range(len(triples)):
        a, b, c, ratio = triples[i]
        best.fill(0.0)
        x, y = int(math.floor(a + 0.5)), int(math.floor(b + 0.5))
        z, r = int(math.floor(c + 0.5)), int(math.floor(ratio + 0.5))
        for b1 in range(max(-12, x - 1), min(12, x + 1) + 1):
            for b2 in range(max(-12, y - 1), min(12, y + 1) + 1):
                for b3 in range(max(-12, z - 1), min(12, z + 1) + 1):
                    prefix = ((b1 + 12) << 16) | ((b2 + 12) << 11) | ((b3 + 12) << 6)
                    err = (a - b1)**2 + (b - b2)**2 + (c - b3)**2
                    for br in range(max(-31, r - 2), min(31, r + 2) + 1):
                        slot = key_to_slot[prefix | (br + TT_RATIO_CENTER)]
                        if slot < 0:
                            continue
                        weight = (1.0 + idf[slot]) * math.exp(-err - 0.6 * (ratio - br)**2)
                        for j in range(offsets[slot], offsets[slot + 1]):
                            ti = tile_idx[j]
                            best[ti] = max(best[ti], weight)
        scores += best
    return scores


@njit(cache=True)
def _query_channel_b_nb(
    q_t1_deg: np.ndarray,
    q_t2_deg: np.ndarray,
    q_dist_m: np.ndarray,
    q_weight: np.ndarray,
    scales: np.ndarray,
    scale_priors: np.ndarray,
    nb_db1: np.ndarray,
    nb_db2: np.ndarray,
    nb_dbd: np.ndarray,
    nb_w: np.ndarray,
    key_to_slot: np.ndarray,
    tp_offsets: np.ndarray,
    tp_postings_idx: np.ndarray,
    tp_idf: np.ndarray,
    n_tiles: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale-consistent max-pooled IDF scoring with per-(scale, pair) max-contribution dedup."""
    n_scales = len(scales)
    n_pairs = len(q_t1_deg)
    n_nb = len(nb_w)

    scores_by_scale = np.zeros((n_scales, n_tiles), dtype=np.float32)
    stamp = np.zeros(n_tiles, dtype=np.int32)
    pair_best = np.zeros(n_tiles, dtype=np.float32)
    cur_stamp = 0

    log_min = math.log(25.0)
    log_span = math.log(1200.0) - log_min

    for s_idx in range(n_scales):
        sc = float(scales[s_idx])
        for p_idx in range(n_pairs):
            d_scaled = float(q_dist_m[p_idx]) * sc
            if d_scaled < 15.0 or d_scaled > 1500.0:
                continue
            pw = float(q_weight[p_idx])
            t1 = float(q_t1_deg[p_idx])
            t2 = float(q_t2_deg[p_idx])

            f1 = t1 / 15.0
            f2 = t2 / 15.0
            b1_c = int(math.floor(f1 + 0.5))
            if b1_c < -12:
                b1_c = -12
            elif b1_c > 12:
                b1_c = 12
            b2_c = int(math.floor(f2 + 0.5))
            if b2_c < -12:
                b2_c = -12
            elif b2_c > 12:
                b2_c = 12
            d_clamped = d_scaled
            if d_clamped < 25.0:
                d_clamped = 25.0
            elif d_clamped > 1200.0:
                d_clamped = 1200.0
            fd = ((math.log(d_clamped) - log_min) / log_span) * 19.0
            bd_c = int(math.floor(fd + 0.5))
            if bd_c < 0:
                bd_c = 0
            elif bd_c > 19:
                bd_c = 19

            cur_stamp += 1
            for k in range(n_nb):
                b1 = b1_c + int(nb_db1[k])
                if b1 < -12 or b1 > 12:
                    continue
                b2 = b2_c + int(nb_db2[k])
                if b2 < -12 or b2 > 12:
                    continue
                bd = bd_c + int(nb_dbd[k])
                if bd < 0 or bd > 19:
                    continue
                key = ((b1 + 12) << 10) | ((b2 + 12) << 5) | bd
                slot = key_to_slot[key]
                if slot < 0:
                    continue
                idf = float(tp_idf[slot])
                if idf < 0.02 and n_tiles >= 50:
                    continue
                # Continuous Gaussian bin weighting avoids hard 15-deg boundary cliffs while staying
                # strictly within +-1 adjacent bins; tempered IDF keeps matched-pair count dominant.
                e2 = (f1 - float(b1)) ** 2 + (f2 - float(b2)) ** 2 + (fd - float(bd)) ** 2
                gw = math.exp(-0.5 * e2 / (0.65 * 0.65))
                contrib = np.float32((1.0 + 0.5 * idf) * pw * gw)
                o0 = tp_offsets[slot]
                o1 = tp_offsets[slot + 1]
                for ii in range(o0, o1):
                    ti = tp_postings_idx[ii]
                    if stamp[ti] != cur_stamp:
                        stamp[ti] = cur_stamp
                        pair_best[ti] = contrib
                        scores_by_scale[s_idx, ti] += contrib
                    elif contrib > pair_best[ti]:
                        scores_by_scale[s_idx, ti] += contrib - pair_best[ti]
                        pair_best[ti] = contrib

        sp = np.float32(scale_priors[s_idx])
        for ti in range(n_tiles):
            scores_by_scale[s_idx, ti] *= sp

    best_score = np.zeros(n_tiles, dtype=np.float32)
    best_scale_idx = np.full(n_tiles, -1, dtype=np.int8)
    for ti in range(n_tiles):
        mx = np.float32(0.0)
        ms = np.int8(-1)
        for s_idx in range(n_scales):
            v = scores_by_scale[s_idx, ti]
            if v > mx:
                mx = v
                ms = np.int8(s_idx)
        best_score[ti] = mx
        best_scale_idx[ti] = ms
    return best_score, best_scale_idx


@njit(cache=True)
def _descriptor_from_bins_nb(
    dh_bins: np.ndarray,
    rb_bins: np.ndarray,
    tun_bins: np.ndarray,
    w_bins: np.ndarray,
    n_valid: int,
    out_vec: np.ndarray,
) -> None:
    """Compute the shared 12-D L2-normalized corridor geometric signature."""
    for j in range(12):
        out_vec[j] = np.float32(0.0)
    if n_valid < 4:
        out_vec[7] = np.float32(1.0)
        return

    # Cumulative unwrapped heading change across valid bins
    cum_h = np.empty(n_valid, dtype=np.float64)
    acc = 0.0
    for k in range(n_valid):
        acc += float(dh_bins[k])
        cum_h[k] = acc

    # Multiscale windows: 3 (~24 m), 7 (~56 m), 14 (~112 m)
    sum_abs1 = 0.0
    max_abs1 = 0.0
    peak_d1 = 0.0
    turn_energy = 0.0
    cnt1 = 0
    w1 = 3
    if n_valid > w1:
        for k in range(n_valid - w1):
            d1 = cum_h[k + w1] - cum_h[k]
            ad1 = abs(d1)
            sum_abs1 += ad1
            if ad1 > max_abs1:
                max_abs1 = ad1
                peak_d1 = d1
            if ad1 > 0.25:
                turn_energy += ad1 - 0.25
            cnt1 += 1
    mean_abs1 = sum_abs1 / cnt1 if cnt1 > 0 else 0.0

    sum_abs2 = 0.0
    sum_sgn2 = 0.0
    cnt2 = 0
    w2 = 7
    if n_valid > w2:
        for k in range(n_valid - w2):
            d2 = cum_h[k + w2] - cum_h[k]
            sum_abs2 += abs(d2)
            sum_sgn2 += d2
            cnt2 += 1
    mean_abs2 = sum_abs2 / cnt2 if cnt2 > 0 else 0.0
    mean_sgn2 = sum_sgn2 / cnt2 if cnt2 > 0 else 0.0

    sum_abs3 = 0.0
    cnt3 = 0
    w3 = 14
    if n_valid > w3:
        for k in range(n_valid - w3):
            d3 = cum_h[k + w3] - cum_h[k]
            sum_abs3 += abs(d3)
            cnt3 += 1
    mean_abs3 = sum_abs3 / cnt3 if cnt3 > 0 else mean_abs2 * 1.35

    net_h = cum_h[n_valid - 1]
    len_ratio = max(0.35, float(n_valid) / 44.0)
    turn_density = turn_energy / (2.5 * len_ratio)
    td_clamped = turn_density if turn_density < 1.5 else 1.5
    phase = math.pi * td_clamped

    # Directional dispersion (tortuosity): 0 on straight road, larger on loops/U-turns
    sum_c = 0.0
    sum_s = 0.0
    rb_sum = 0.0
    tun_sum = 0.0
    w_sum = 0.0
    for k in range(n_valid):
        h = cum_h[k]
        sum_c += math.cos(h)
        sum_s += math.sin(h)
        wk = float(w_bins[k])
        rb_sum += float(rb_bins[k])
        tun_sum += float(tun_bins[k])
        w_sum += wk
    inv_n = 1.0 / float(n_valid)
    r_len = math.hypot(sum_c * inv_n, sum_s * inv_n)
    dispersion = max(0.0, 1.0 - r_len) * 2.0
    rb_frac = rb_sum / w_sum if w_sum > 1e-6 else 0.0
    tun_frac = tun_sum / w_sum if w_sum > 1e-6 else 0.0

    f0 = mean_abs1 / 0.25
    f1 = mean_abs2 / 0.45
    f2 = mean_abs3 / 0.70
    f3 = net_h / (1.50 * max(0.5, math.sqrt(len_ratio)))
    f4 = mean_sgn2 / 0.45
    f5 = max_abs1 / 1.57
    f6 = peak_d1 / 1.57
    f7 = 0.45 * math.cos(phase)
    f8 = 0.45 * math.sin(phase)
    f9 = dispersion
    f10 = rb_frac * 3.0
    f11 = tun_frac * 3.0

    norm = math.sqrt(
        f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3
        + f4 * f4 + f5 * f5 + f6 * f6 + f7 * f7
        + f8 * f8 + f9 * f9 + f10 * f10 + f11 * f11
    )
    if norm < 1e-8:
        out_vec[7] = np.float32(1.0)
        return
    inv_norm = 1.0 / norm
    out_vec[0] = np.float32(f0 * inv_norm)
    out_vec[1] = np.float32(f1 * inv_norm)
    out_vec[2] = np.float32(f2 * inv_norm)
    out_vec[3] = np.float32(f3 * inv_norm)
    out_vec[4] = np.float32(f4 * inv_norm)
    out_vec[5] = np.float32(f5 * inv_norm)
    out_vec[6] = np.float32(f6 * inv_norm)
    out_vec[7] = np.float32(f7 * inv_norm)
    out_vec[8] = np.float32(f8 * inv_norm)
    out_vec[9] = np.float32(f9 * inv_norm)
    out_vec[10] = np.float32(f10 * inv_norm)
    out_vec[11] = np.float32(f11 * inv_norm)


@njit(cache=True)
def _sample_corridors_nb(
    seed_edges: np.ndarray,
    node_out_offsets: np.ndarray,
    node_out_edges: np.ndarray,
    edge_v: np.ndarray,
    edge_rev: np.ndarray,
    edge_length: np.ndarray,
    edge_start_heading: np.ndarray,
    edge_end_heading: np.ndarray,
    edge_is_roundabout: np.ndarray,
    edge_is_tunnel: np.ndarray,
    edge_tile_id: np.ndarray,
    edge_pt_offsets: np.ndarray,
    pts_s: np.ndarray,
    pts_heading: np.ndarray,
    forbidden_packed: np.ndarray,
    max_raw: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy straightest-continuation ~350 m corridor sampler emitting 12-D L2-normalized vectors."""
    n_edges = len(edge_v)
    used = np.zeros(n_edges, dtype=np.uint8)
    out_vecs = np.empty((max_raw, 12), dtype=np.float32)
    out_tiles = np.empty(max_raw, dtype=np.uint32)
    n_emitted = 0

    dh_bins = np.empty(44, dtype=np.float64)
    rb_bins = np.empty(44, dtype=np.float64)
    tun_bins = np.empty(44, dtype=np.float64)
    w_bins = np.empty(44, dtype=np.float64)
    desc_buf = np.empty(12, dtype=np.float32)

    step_m = 8.0
    target_m = 352.0
    min_len_m = 210.0
    spacing_m = 250.0

    for idx in range(len(seed_edges)):
        if n_emitted >= max_raw:
            break
        e0 = seed_edges[idx]
        if used[e0] != 0 or float(edge_length[e0]) < 5.0:
            continue

        for b in range(44):
            dh_bins[b] = 0.0
            rb_bins[b] = 0.0
            tun_bins[b] = 0.0
            w_bins[b] = 0.0

        cur_e = e0
        s_acc = 0.0
        has_prev_h = False
        prev_h = 0.0
        hops = 0

        while s_acc < target_m and hops < 48:
            if s_acc < spacing_m:
                used[cur_e] = 1
            p0 = edge_pt_offsets[cur_e]
            p1 = edge_pt_offsets[cur_e + 1]
            rb_flag = float(edge_is_roundabout[cur_e])
            tun_flag = float(edge_is_tunnel[cur_e])

            for p in range(p0, p1 - 1):
                ds_seg = float(pts_s[p + 1]) - float(pts_s[p])
                if ds_seg <= 1e-4:
                    continue
                h_seg = float(pts_heading[p])
                b_idx = int(s_acc / step_m)
                if b_idx >= 44:
                    b_idx = 43
                if has_prev_h:
                    dh_bins[b_idx] += _wrap_angle_nb(h_seg - prev_h)
                else:
                    has_prev_h = True
                prev_h = h_seg

                rem = ds_seg
                pos = s_acc
                if pos + rem > target_m:
                    rem = target_m - pos
                while rem > 1e-6 and pos < target_m:
                    bi = int(pos / step_m)
                    if bi >= 44:
                        bi = 43
                    bin_end = (bi + 1) * step_m
                    take = bin_end - pos
                    if take > rem:
                        take = rem
                    rb_bins[bi] += rb_flag * take
                    tun_bins[bi] += tun_flag * take
                    w_bins[bi] += take
                    pos += take
                    rem -= take

                s_acc += ds_seg
                if s_acc >= target_m:
                    break

            if s_acc >= target_m:
                break

            # Advance along greedy straightest legal continuation
            w = edge_v[cur_e]
            rev_cur = edge_rev[cur_e]
            h_cur = float(edge_end_heading[cur_e])
            o0 = node_out_offsets[w]
            o1 = node_out_offsets[w + 1]
            best_ne = -1
            best_abs = 1e9
            for oo in range(o0, o1):
                ne = node_out_edges[oo]
                if ne == cur_e or ne == rev_cur or ne == e0:
                    continue
                if _is_forbidden_nb(cur_e, ne, forbidden_packed):
                    continue
                adt = abs(_wrap_angle_nb(float(edge_start_heading[ne]) - h_cur))
                if adt < 1.85 and adt < best_abs:
                    best_abs = adt
                    best_ne = ne
            if best_ne < 0:
                break
            cur_e = best_ne
            hops += 1

        if s_acc >= min_len_m:
            n_valid = int(math.ceil(min(s_acc, target_m) / step_m))
            if n_valid > 44:
                n_valid = 44
            _descriptor_from_bins_nb(dh_bins, rb_bins, tun_bins, w_bins, n_valid, desc_buf)
            for j in range(12):
                out_vecs[n_emitted, j] = desc_buf[j]
            out_tiles[n_emitted] = edge_tile_id[e0]
            n_emitted += 1

    return out_vecs[:n_emitted].copy(), out_tiles[:n_emitted].copy()


@njit(cache=True)
def _build_query_window_desc_nb(
    step_ds: np.ndarray,
    step_dtheta: np.ndarray,
    step_rb: np.ndarray,
    step_tun: np.ndarray,
    scale: float,
    start_s: float,
    win_len_m: float,
    out_vec: np.ndarray,
) -> float:
    """Resample a scaled sliding window ``[start_s, start_s + win_len_m]`` into the 12-D descriptor."""
    dh_bins = np.zeros(44, dtype=np.float64)
    rb_bins = np.zeros(44, dtype=np.float64)
    tun_bins = np.zeros(44, dtype=np.float64)
    w_bins = np.zeros(44, dtype=np.float64)

    step_m = 8.0
    end_s = start_s + win_len_m
    cum = 0.0
    covered = 0.0
    for i in range(len(step_ds)):
        ds_i = float(step_ds[i]) * scale
        s0 = cum
        s1 = cum + ds_i
        cum = s1
        if s1 <= start_s:
            continue
        if s0 >= end_s:
            break
        ov0 = s0 if s0 > start_s else start_s
        ov1 = s1 if s1 < end_s else end_s
        ov = ov1 - ov0
        if ov <= 1e-6 or ds_i <= 1e-6:
            continue
        frac = ov / ds_i
        dh_ov = float(step_dtheta[i]) * frac
        rb_flag = float(step_rb[i])
        tun_flag = float(step_tun[i])

        # Place turning angle at the midpoint of the overlapped segment
        mid_rel = 0.5 * (ov0 + ov1) - start_s
        bi_mid = int(mid_rel / step_m)
        if bi_mid >= 44:
            bi_mid = 43
        elif bi_mid < 0:
            bi_mid = 0
        dh_bins[bi_mid] += dh_ov

        pos = ov0 - start_s
        rem = ov
        while rem > 1e-6 and pos < win_len_m:
            bi = int(pos / step_m)
            if bi >= 44:
                bi = 43
            elif bi < 0:
                bi = 0
            bin_end = (bi + 1) * step_m
            take = bin_end - pos
            if take > rem:
                take = rem
            rb_bins[bi] += rb_flag * take
            tun_bins[bi] += tun_flag * take
            w_bins[bi] += take
            pos += take
            rem -= take
        covered += ov

    n_valid = int(math.ceil(min(covered, 352.0) / step_m))
    if n_valid > 44:
        n_valid = 44
    _descriptor_from_bins_nb(dh_bins, rb_bins, tun_bins, w_bins, n_valid, out_vec)
    return covered


# ---------------------------------------------------------------------------
# Channel A extraction helpers
# ---------------------------------------------------------------------------

def _extract_tunnel_clusters(graph: RoadGraph, edge_tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract connected tunnel clusters mapped to ``(tun_tile_id, tun_len_m)``."""
    tun_mask = graph.edge_is_tunnel > 0
    tun_edges = np.where(tun_mask)[0]
    if len(tun_edges) == 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32)

    node_in_offsets, node_in_edges = graph.get_reverse_adjacency()
    visited = np.zeros(graph.num_edges, dtype=np.uint8)
    best_by_tile_bin: dict[tuple[int, int], float] = {}

    for start_e_np in tun_edges:
        start_e = int(start_e_np)
        if visited[start_e]:
            continue
        q: deque[int] = deque([start_e])
        visited[start_e] = 1
        comp_tiles: set[int] = set()
        comp_len = 0.0
        while q:
            e = q.popleft()
            comp_tiles.add(int(edge_tiles[e]))
            rev_e = int(graph.edge_rev[e])
            if rev_e < 0:
                comp_len += float(graph.edge_length[e])
            else:
                comp_len += 0.5 * float(graph.edge_length[e])
                if not visited[rev_e]:
                    visited[rev_e] = 1
                    q.append(rev_e)
            for node_id in (int(graph.edge_u[e]), int(graph.edge_v[e])):
                for oo in range(int(graph.node_out_offsets[node_id]), int(graph.node_out_offsets[node_id + 1])):
                    ne = int(graph.node_out_edges[oo])
                    if tun_mask[ne] and not visited[ne]:
                        visited[ne] = 1
                        q.append(ne)
                for ii in range(int(node_in_offsets[node_id]), int(node_in_offsets[node_id + 1])):
                    ie = int(node_in_edges[ii])
                    if tun_mask[ie] and not visited[ie]:
                        visited[ie] = 1
                        q.append(ie)

        if comp_len < 10.0:
            continue
        len_bin = int(round(math.log(max(comp_len, 10.0)) / 0.35))
        for tid in comp_tiles:
            key = (tid, len_bin)
            if comp_len > best_by_tile_bin.get(key, 0.0):
                best_by_tile_bin[key] = comp_len

    if not best_by_tile_bin:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float32)

    items = sorted(best_by_tile_bin.items())
    tun_tiles = np.array([k[0] for k, _ in items], dtype=np.uint32)
    tun_lens = np.array([v for _, v in items], dtype=np.float32)
    return tun_tiles, tun_lens


def _extract_roundabout_arrays(
    graph: RoadGraph,
    edge_tiles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compile ``RoundaboutSuperNode`` objects into compact flat NumPy arrays."""
    supernodes = graph.get_roundabout_supernodes()
    if not supernodes:
        return (
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    rb_tile: list[int] = []
    rb_spin: list[int] = []
    rb_rad: list[float] = []
    arm_idx: list[int] = []
    arm_net: list[float] = []
    arm_abs: list[float] = []
    arm_arc: list[float] = []

    for sn in supernodes:
        if not sn.ring_edges:
            continue
        ring_tiles = sorted({int(edge_tiles[e]) for e in sn.ring_edges})
        for tid in ring_tiles:
            r_idx = len(rb_tile)
            rb_tile.append(tid)
            rb_spin.append(int(sn.spin_ccw))
            rb_rad.append(float(sn.radius_m))
            for _en, _ex, net_rad, abs_rad, arc_m in sn.arm_transitions:
                arm_idx.append(r_idx)
                arm_net.append(math.degrees(float(net_rad)))
                arm_abs.append(math.degrees(float(abs_rad)))
                arm_arc.append(float(arc_m))

    return (
        np.array(rb_tile, dtype=np.uint32),
        np.array(rb_spin, dtype=np.int8),
        np.array(rb_rad, dtype=np.float32),
        np.array(arm_idx, dtype=np.int32),
        np.array(arm_net, dtype=np.float32),
        np.array(arm_abs, dtype=np.float32),
        np.array(arm_arc, dtype=np.float32),
    )


def _extract_query_roundabouts(
    step_ds: np.ndarray,
    step_dtheta: np.ndarray,
    step_rb: np.ndarray,
) -> tuple[list[tuple[float, float, float, int]], list[tuple[int, int]]]:
    """Detect observed roundabout/chicane loops (``A_abs >= 95 deg``) from tagged hints and geometry.

    Returns ``(events, intervals)`` where each event is ``(net_turn_deg, abs_turn_deg, arc_len_m, spin_hint)``.
    """
    n = len(step_ds)
    events: list[tuple[float, float, float, int]] = []
    intervals: list[tuple[int, int]] = []
    covered = np.zeros(n, dtype=np.uint8)

    # 1) Explicit tagged roundabout runs (from VO/label hints)
    if np.any(step_rb > 0.35):
        in_run = False
        s0 = 0
        for i in range(n + 1):
            active = i < n and float(step_rb[i]) > 0.35
            if active and not in_run:
                in_run = True
                s0 = i
            elif not active and in_run:
                in_run = False
                # Expand slightly to capture entry/exit deflection
                a = max(0, s0 - 1)
                b = min(n, i + 1)
                dh = step_dtheta[a:b]
                abs_deg = math.degrees(float(np.sum(np.abs(dh))))
                net_deg = math.degrees(float(np.sum(dh)))
                arc_m = float(np.sum(step_ds[a:b]))
                if abs_deg >= 60.0 and arc_m >= 12.0:
                    # Dominant sign in the interior ring segment estimates spin_ccw
                    core = step_dtheta[s0:i]
                    core_sum = float(np.sum(core))
                    spin = 1 if core_sum > 0.2 else (-1 if core_sum < -0.2 else 0)
                    events.append((net_deg, abs_deg, arc_m, spin))
                    intervals.append((a, b))
                    covered[a:b] = 1

    # 2) Untagged geometric roundabout loops / chicanes (A_abs >= 95 deg with sign deflection)
    # Scan contiguous turning windows up to ~240 m
    cum_s = np.concatenate(([0.0], np.cumsum(step_ds.astype(np.float64))))
    abs_dh = np.abs(step_dtheta.astype(np.float64))
    i = 0
    while i < n:
        if covered[i] or abs_dh[i] < math.radians(6.0):
            i += 1
            continue
        # Extend through turning region allowing short straight gaps (<= 2 steps)
        j = i
        gap = 0
        while j < n and not covered[j] and (cum_s[j] - cum_s[i]) <= 260.0:
            if abs_dh[j] >= math.radians(5.0):
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
            j += 1
        end = j - gap
        if end > i + 1:
            dh_win = step_dtheta[i:end]
            abs_deg = math.degrees(float(np.sum(np.abs(dh_win))))
            net_deg = math.degrees(float(np.sum(dh_win)))
            arc_m = float(cum_s[end] - cum_s[i])
            pos_deg = math.degrees(float(np.sum(dh_win[dh_win > 0])))
            neg_deg = math.degrees(float(np.sum(-dh_win[dh_win < 0])))
            has_deflection = min(pos_deg, neg_deg) >= 12.0
            if abs_deg >= ROUNDABOUT_ABS_TURN_MIN_DEG and arc_m <= 260.0 and (has_deflection or abs_deg >= 145.0):
                # Estimate ring spin from the larger magnitude turning direction
                spin = 1 if pos_deg > neg_deg + 15.0 else (-1 if neg_deg > pos_deg + 15.0 else 0)
                events.append((net_deg, abs_deg, arc_m, spin))
                intervals.append((i, end))
                covered[i:end] = 1
                i = end
                continue
        i += 1

    return events, intervals


def _extract_query_tunnels(step_ds: np.ndarray, step_tun: np.ndarray) -> list[float]:
    n = len(step_ds)
    lengths: list[float] = []
    if not np.any(step_tun > 0.35):
        return lengths
    in_run = False
    s0 = 0
    for i in range(n + 1):
        active = i < n and float(step_tun[i]) > 0.35
        if active and not in_run:
            in_run = True
            s0 = i
        elif not active and in_run:
            in_run = False
            run_len = float(np.sum(step_ds[s0:i]))
            if run_len >= 12.0:
                lengths.append(run_len)
    return lengths


# ---------------------------------------------------------------------------
# HybridRegionIndex
# ---------------------------------------------------------------------------

# A pair or triple in a tile is still a bag-of-words match. Check the continuous
# heading trace on both sides of one sharp junction before allocating a beam.
# A worker owns its stack and a disjoint range of output rows.
@njit(cache=True)
def _walk_leg_nb(first, samples, step, shift, adjacency, geometry, reverse, stack, offset, wide, allow_uturn):
    edges, offsets, nodes = adjacency
    rev, length, point_offsets, point_s, point_h, forbidden = geometry
    stack[0, 0] = first
    stack[0, 1:] = 0.0
    stack[0, 1] = -offset
    top = 1
    best = np.inf
    for _ in range(128):  # bound branching at complex junctions
        if not top:
            break
        top -= 1
        e = int(stack[top, 0])
        base = stack[top, 1]
        loss = stack[top, 2]
        bias = stack[top, 3]
        end = base + length[e]
        j = max(0, int(math.ceil(base / step - 0.5)))
        p0, p1 = point_offsets[e], point_offsets[e + 1]
        if p1 <= p0 or length[e] <= 0.0:
            continue
        while j < len(samples) and (j + 0.5) * step < end:
            pos = (j + 0.5) * step - base
            if reverse:
                pos = length[e] - pos
            # Start at the uniform-sampling estimate, then correct for uneven OSM vertices.
            p = p0 + int(pos * (p1 - p0 - 1) / length[e] + 0.5)
            while p > p0 and point_s[p] > pos:
                p -= 1
            while p + 1 < p1 and point_s[p + 1] <= pos:
                p += 1
            if p + 1 < p1 and pos - point_s[p] > point_s[p + 1] - pos:
                p += 1
            err = _wrap_angle_nb(point_h[p] - shift - samples[j, 0] - bias)
            residual = max(0.0, err - samples[j, 2], samples[j, 1] - err)
            loss += min(1.0, residual * residual + 0.08 * err * err)
            gain = min(0.18, step / 85.0) if wide else 0.09
            bias = max(-0.85, min(0.85, bias + gain * max(-0.35, min(0.35, err))))
            j += 1
            if loss > min(best, 0.50 + 0.037 * j):
                break
        if loss > min(best, 0.50 + 0.037 * j):
            continue
        if j >= len(samples):
            best = loss
            continue
        node = nodes[e]
        for k in range(offsets[node], offsets[node + 1]):
            ne = edges[k]
            if ne == e or (ne == rev[e] and not allow_uturn) or top >= len(stack):
                continue
            src, dst = (ne, e) if reverse else (e, ne)
            if _is_forbidden_nb(src, dst, forbidden):
                continue
            stack[top, 0] = ne
            stack[top, 1] = end
            stack[top, 2] = loss
            stack[top, 3] = bias
            top += 1
    return best


@njit(cache=True, nogil=True)
def _screen_turns_nb(indices, edge_ids, points, turn, mid, front, back, ns, step, forward, backward,
                     start_h, end_h, geometry, scores, best_out, best_scale, wide, allow_uturn):
    out_edges, offsets, edge_v = forward
    rev, length, _, point_s, point_h, forbidden = geometry
    stack = np.empty((48, 4), np.float64)
    for idx in indices:
        e, p = edge_ids[idx], points[idx]
        node = edge_v[e]
        lo, hi = offsets[node], offsets[node + 1]
        if p >= 0:
            lo, hi = 0, 1
        for oi in range(lo, hi):
            if p >= 0:
                ne = e
                shift = point_h[p] - mid
                f0, b0 = point_s[p], length[e] - point_s[p]
            else:
                ne = out_edges[oi]
                if ne == e or (ne == rev[e] and not allow_uturn):
                    continue
                a = _wrap_angle_nb(start_h[ne] - end_h[e])
                if ne == rev[e]:
                    a = math.pi if turn > 0.0 else -math.pi
                if abs(_wrap_angle_nb(a - turn)) > (0.46 if wide else 0.34) or (abs(turn) < 2.60 and a * turn <= 0) or abs(a) < 0.24:
                    continue
                if _is_forbidden_nb(e, ne, forbidden):
                    continue
                shift = end_h[e] + 0.5 * a - mid
                f0 = b0 = 0.0
            for si in range(len(ns)):
                nf, nb = ns[si]
                f = _walk_leg_nb(ne, front[si, :nf], step, shift, forward, geometry, False, stack, f0, wide, allow_uturn)
                if not math.isfinite(f):
                    continue
                b = _walk_leg_nb(e, back[si, :nb], step, shift, backward, geometry, True, stack, b0, wide, allow_uturn)
                score = (f + b) / (nf + nb)
                if score < scores[idx]:
                    scores[idx] = score
                    best_out[idx] = ne
                    best_scale[idx] = si


def _screen_junctions(graph: RoadGraph, motion: dict[str, Any], turn_masks: np.ndarray | None = None) -> dict[str, Any] | None:
    """Return full-graph anchor proposals surviving a bounded bidirectional heading walk."""
    xy = motion.get("ghost_xy")
    det_turns = motion.get("detected_turns", ())
    if xy is None or len(det_turns) < 1:
        return None
    delta = np.diff(xy, axis=0)
    d = np.hypot(*delta.T)
    moving = d > 0.0
    arc = (np.cumsum(d) - d * 0.5)[moving]
    if not len(arc) or arc[-1] < 160.0 or arc[-1] > 5500.0:
        return None
    if len(det_turns) == 1 and arc[-1] < 350.0:
        return None
    h = np.unwrap(np.arctan2(delta[moving, 1], delta[moving, 0]))
    x = np.arange(0.0, arc[-1], 2.0)
    hg = np.interp(x, arc, h)
    dh = np.abs(np.diff(hg))
    has_uturn = any(abs(float(t.get("angle_deg", 0.0))) >= 135.0 for t in det_turns)
    pivots = []
    for t in range(8, len(dh) - 9):
        if dh[t] < 0.035 or dh[t] < np.max(dh[t - 6:t + 7]):
            continue
        a = hg[t + 9] - hg[t - 8]
        if 0.40 < abs(a) < 3.25:
            # Concentrated bends are better junction anchors than gradual road curvature.
            concentration = abs(hg[t + 4] - hg[t - 3]) / abs(a)
            quality = concentration - 0.3 * abs(abs(a) - 1.65) - 0.35 * x[t] / x[-1]
            pivots.append((quality, x[t] + 1.0, a, 0.5 * (hg[t + 9] + hg[t - 8])))
    if not pivots:
        return None

    in_offsets, in_edges = graph.get_reverse_adjacency()
    forward = (graph.node_out_edges, graph.node_out_offsets, graph.edge_v)
    backward = (in_edges, in_offsets, graph.edge_u)
    geometry = (graph.edge_rev, graph.edge_length, graph.edge_pt_offsets, graph.pts_s,
                graph.pts_heading, graph.get_forbidden_packed())

    def scan(s: float, angle: float, mid: float, step: float, scales: np.ndarray,
             candidates: np.ndarray, points: np.ndarray, wide: bool) -> dict[str, Any] | None:
        scores = np.full(len(candidates), np.inf)
        best_out = np.full(len(candidates), -1, np.int32)
        best_scale = np.full(len(candidates), -1, np.int32)
        lengths = np.array([arc[-1] - s, s])
        ns = np.rint(scales[:, None] * lengths / step).astype(np.int32)
        # Allow longitudinal error from pivot sampling and half a scale bin.
        distance = (np.arange(ns.max()) + 0.5) * step / scales[:, None]
        radius = 0.5 * step + distance * 0.5 * (scales[1] - scales[0])
        if wide:
            radius = radius / scales[:, None] + np.minimum(14.0, distance * 0.045)
        samples = []
        for loc in (s + distance, s - distance):
            center = np.interp(loc, arc, h)
            lo = np.interp(loc - radius, arc, h) - center
            hi = np.interp(loc + radius, arc, h) - center
            samples.append(np.stack([center, np.minimum(lo, hi), np.maximum(lo, hi)], axis=-1))

        rows = np.arange(len(candidates), dtype=np.int32)
        allow_u = bool(has_uturn or abs(angle) > 2.30)
        args = (candidates, points, angle, mid, *samples, ns, step, forward, backward, graph.edge_start_heading,
                graph.edge_end_heading, geometry, scores, best_out, best_scale, wide, allow_u)
        if len(candidates) < 4000:
            _screen_turns_nb(rows, *args)
        else:
            with ThreadPoolExecutor(max_workers=8) as pool:
                jobs = [pool.submit(_screen_turns_nb, chunk, *args) for chunk in np.array_split(rows, 8)]
                for job in jobs:
                    job.result()
        found = np.flatnonzero(np.isfinite(scores))
        if not len(found):
            return None
        ids = found[np.argsort(scores[found])[:512]]
        return {"distance": s, "pre_heading": mid - angle * 0.5,
                "in": candidates[ids], "out": best_out[ids], "scale": scales[best_scale[ids]],
                "cost": scores[ids], "points": points[ids], "angle": angle,
                "pos": np.where(points[ids] < 0, 0.0, graph.pts_s[points[ids]])}

    def probe(pivot, wide):
        _, s, angle, mid = pivot
        if turn_masks is None or abs(angle) > 2.30:
            edge_ids = np.arange(graph.num_edges, dtype=np.int32)
        else:
            center = int(math.floor(math.degrees(angle) / TP_ANGLE_STEP_DEG + 0.5)) + 12
            edge_ids = np.flatnonzero(turn_masks & (0b11111 << (center - 2))).astype(np.int32)
        points = np.full(len(edge_ids), -1, dtype=np.int32)
        if wide:
            curves = _curve_pivots(angle, 0.46, graph.edge_pt_offsets, graph.pts_s, graph.pts_heading)
            if curves:
                bends = np.asarray(curves, dtype=np.int32)
                edge_ids = np.concatenate((edge_ids, bends[:, 0]))
                points = np.concatenate((points, bends[:, 1]))
            # A short, curving connector may split the maneuver across its
            # two junctions. The walk verifies both legal continuations.
            delta_h = graph.edge_end_heading - graph.edge_start_heading
            sweep = np.arctan2(np.sin(delta_h), np.cos(delta_h))
            links = np.flatnonzero((graph.edge_length < 55.0) & (sweep * angle > 0)
                                   & (np.abs(sweep) > 0.38) & (np.abs(sweep - angle) < 0.75))
            mids = (graph.edge_pt_offsets[links] + graph.edge_pt_offsets[links + 1]) // 2
            keep = mids + 1 < graph.edge_pt_offsets[links + 1]
            edge_ids = np.concatenate((edge_ids, links[keep].astype(np.int32)))
            points = np.concatenate((points, mids[keep]))
        lo, hi, stride = (0.58, 1.901, 0.06) if wide else (0.68, 1.361, 0.04)
        if wide and arc[-1] < 5.0 * motion.get("duration_sec", 0.0):
            lo, hi, stride = 0.50, 2.61, 0.08
        coarse = scan(s, angle, mid, 12.0, np.arange(lo, hi, stride), edge_ids, points, wide)
        if coarse and len(coarse["in"]) > (1 if wide else 10):
            fine = scan(s, angle, mid, 6.0, np.arange(lo, hi, 0.01), coarse["in"], coarse["points"], wide)
            if fine:
                return fine
        return coarse

    shortlist_cap = 96 if graph.num_edges >= 500_000 else 48

    def shortlist(group):
        return {key: value[:shortlist_cap] if isinstance(value, np.ndarray) else value
                for key, value in group.items() if key != "points"}

    # Fast path for clear, sharp intersections. If uncertain, compare several
    # pivots in the verifier rather than trusting a single coarse walk.
    ranked = sorted(pivots, reverse=True)
    sharp = next((p for p in ranked if 0.68 < abs(p[2]) < 2.35
                  and dh[int(p[1] / 2)] >= 0.08), None)
    if sharp is not None and sum(abs(t["angle_deg"]) >= 60 for t in motion["detected_turns"]) >= 3:
        quick = probe(sharp, False)
        if quick and quick["cost"][0] < 0.006:
            return shortlist(quick)

    groups = []
    for pivot in ranked[:3]:
        group = probe(pivot, True)
        if group:
            groups.append(shortlist(group))
            if group["cost"][0] < 0.0035:
                break
    if not groups:
        return None
    groups.sort(key=lambda g: g["cost"][0])
    groups[0]["alternatives"] = groups[1:]
    return groups[0]


@dataclass
class HybridRegionIndex:
    """Disk-cacheable 3-channel hybrid retrieval index for a ``RoadGraph``."""

    cache_key: str
    num_edges: int
    origin_lat: float
    origin_lon: float
    tile_deg: float
    unique_tiles: np.ndarray  # sorted uint32 (N_tiles,)

    # Tile -> edge CSR (rebuilt quickly from graph if not attached)
    tile_edge_offsets: np.ndarray | None
    tile_edges: np.ndarray | None

    # Channel A: Structural anchors
    rb_tile_id: np.ndarray
    rb_spin_ccw: np.ndarray
    rb_radius_m: np.ndarray
    rb_arm_rb_idx: np.ndarray
    rb_arm_net_turn_deg: np.ndarray
    rb_arm_abs_turn_deg: np.ndarray
    rb_arm_arc_len_m: np.ndarray
    hp_tile_id: np.ndarray
    hp_angle_deg: np.ndarray
    tun_tile_id: np.ndarray
    tun_len_m: np.ndarray

    # Channel B: Tile-deduplicated turn-pair inverted index (CSR)
    tp_keys: np.ndarray  # int32 (N_active_keys,)
    tp_offsets: np.ndarray  # int32 (N_active_keys + 1,)
    tp_postings: np.ndarray  # uint32 sorted unique tile_ids per key
    tp_idf: np.ndarray  # float32 (N_active_keys,)

    tile_turn_count: np.ndarray
    turn_masks: np.ndarray  # one bit per legal turn angle bin for each incoming edge

    # Channel B2: same tile-deduplicated CSR layout, keyed by signed triples and log ratio.
    tt_keys: np.ndarray
    tt_offsets: np.ndarray
    tt_postings: np.ndarray
    tt_idf: np.ndarray

    # Channel C: Corridor FAISS index
    corridor_vecs: np.ndarray  # float32 (M, 12)
    corridor_tiles: np.ndarray  # uint32 (M,)
    faiss_index: Any | None

    # Derived fast lookup structures (populated in __post_init__)
    loaded_from_cache: bool = False
    build_time_ms: float = 0.0

    def __post_init__(self) -> None:
        self.n_tiles = int(len(self.unique_tiles))
        if self.turn_masks.shape != (self.num_edges,) or self.tile_turn_count.shape != (self.n_tiles,):
            raise ValueError("Inconsistent edge or tile counts in turn index")
        for keys, offsets, postings, idf in (
            (self.tp_keys, self.tp_offsets, self.tp_postings, self.tp_idf),
            (self.tt_keys, self.tt_offsets, self.tt_postings, self.tt_idf),
        ):
            if (len(offsets) != len(keys) + 1 or len(idf) != len(keys) or offsets[0] != 0
                    or offsets[-1] != len(postings) or np.any(offsets[1:] < offsets[:-1])):
                raise ValueError("Inconsistent turn postings")
        # Channel B O(1) key -> slot LUT and dense tile indices
        self._tp_key_to_slot = np.full(TP_TOTAL_KEYS, -1, dtype=np.int32)
        if len(self.tp_keys) > 0:
            self._tp_key_to_slot[self.tp_keys] = np.arange(len(self.tp_keys), dtype=np.int32)
        if len(self.tp_postings) > 0 and self.n_tiles > 0:
            self._tp_postings_idx = np.searchsorted(self.unique_tiles, self.tp_postings).astype(np.int32)
        else:
            self._tp_postings_idx = np.empty(0, dtype=np.int32)

        avg_count = float(self.tile_turn_count.sum()) / max(1, self.n_tiles) or 1.0
        self._density_norm = 1.0 / (1.0 - TP_DENSITY_B + TP_DENSITY_B * self.tile_turn_count / avg_count)
        self._tt_key_to_slot = np.full(TT_TOTAL_KEYS, -1, dtype=np.int32)
        self._tt_key_to_slot[self.tt_keys] = np.arange(len(self.tt_keys), dtype=np.int32)
        self._tt_postings_idx = np.searchsorted(self.unique_tiles, self.tt_postings).astype(np.int32)
        if self.loaded_from_cache:
            for postings, indices in ((self.tp_postings, self._tp_postings_idx),
                                      (self.tt_postings, self._tt_postings_idx)):
                if not np.array_equal(self.unique_tiles[indices], postings):
                    raise ValueError("Unknown tile in turn index")

        # Channel A dense tile indices & IDF weights
        self._rb_tile_idx = (
            np.searchsorted(self.unique_tiles, self.rb_tile_id).astype(np.int32)
            if len(self.rb_tile_id) > 0 and self.n_tiles > 0
            else np.empty(0, dtype=np.int32)
        )
        self._hp_tile_idx = (
            np.searchsorted(self.unique_tiles, self.hp_tile_id).astype(np.int32)
            if len(self.hp_tile_id) > 0 and self.n_tiles > 0
            else np.empty(0, dtype=np.int32)
        )
        self._tun_tile_idx = (
            np.searchsorted(self.unique_tiles, self.tun_tile_id).astype(np.int32)
            if len(self.tun_tile_id) > 0 and self.n_tiles > 0
            else np.empty(0, dtype=np.int32)
        )

        self._rb_df = int(len(np.unique(self._rb_tile_idx))) if len(self._rb_tile_idx) > 0 else 0
        self._rb_idf = math.log((self.n_tiles + 1.0) / (self._rb_df + 1.0)) if self._rb_df > 0 else 0.0
        self._hp_df = int(len(np.unique(self._hp_tile_idx))) if len(self._hp_tile_idx) > 0 else 0
        self._hp_idf = math.log((self.n_tiles + 1.0) / (self._hp_df + 1.0)) if self._hp_df > 0 else 0.0
        self._tun_df = int(len(np.unique(self._tun_tile_idx))) if len(self._tun_tile_idx) > 0 else 0
        self._tun_idf = math.log((self.n_tiles + 1.0) / (self._tun_df + 1.0)) if self._tun_df > 0 else 0.0

        # Group roundabout arms by rb_idx via CSR for fast querying
        n_rb = len(self.rb_tile_id)
        if n_rb > 0 and len(self.rb_arm_rb_idx) > 0:
            order = np.argsort(self.rb_arm_rb_idx, kind="mergesort")
            self._rb_arm_rb_idx_s = self.rb_arm_rb_idx[order]
            self._rb_arm_net_s = self.rb_arm_net_turn_deg[order]
            self._rb_arm_abs_s = self.rb_arm_abs_turn_deg[order]
            self._rb_arm_arc_s = self.rb_arm_arc_len_m[order]
            counts = np.bincount(self._rb_arm_rb_idx_s, minlength=n_rb).astype(np.int32)
            offs = np.zeros(n_rb + 1, dtype=np.int32)
            np.cumsum(counts, out=offs[1:])
            self._rb_arm_offsets = offs
        else:
            self._rb_arm_rb_idx_s = np.empty(0, dtype=np.int32)
            self._rb_arm_net_s = np.empty(0, dtype=np.float32)
            self._rb_arm_abs_s = np.empty(0, dtype=np.float32)
            self._rb_arm_arc_s = np.empty(0, dtype=np.float32)
            self._rb_arm_offsets = np.zeros(n_rb + 1, dtype=np.int32)

        # Channel C dense tile indices
        if len(self.corridor_tiles) > 0 and self.n_tiles > 0:
            self._corridor_tile_idx = np.searchsorted(self.unique_tiles, self.corridor_tiles).astype(np.int32)
        else:
            self._corridor_tile_idx = np.empty(0, dtype=np.int32)

        # Fast tile_id -> dense index lookup for clustering/halo expansion
        self._tile_id_to_idx: dict[int, int] = {int(tid): i for i, tid in enumerate(self.unique_tiles.tolist())}

    @staticmethod
    def _build_faiss_index(vecs: np.ndarray) -> Any | None:
        n_vec = int(vecs.shape[0])
        if n_vec == 0:
            return None
        v = np.ascontiguousarray(vecs, dtype=np.float32)
        if faiss is None:
            return _NumpyFlatIPIndex(v)
        if n_vec <= IVF_THRESHOLD:
            idx = faiss.IndexFlatIP(CORRIDOR_DESC_DIM)
            idx.add(v)
            return idx
        nlist = min(256, max(32, int(math.sqrt(n_vec))))
        quantizer = faiss.IndexFlatIP(CORRIDOR_DESC_DIM)
        idx = faiss.IndexIVFFlat(quantizer, CORRIDOR_DESC_DIM, nlist, faiss.METRIC_INNER_PRODUCT)
        idx.train(v)
        idx.add(v)
        idx.nprobe = min(24, max(8, nlist // 8))
        return idx

    @staticmethod
    def _build_tile_edge_csr(edge_tiles: np.ndarray, unique_tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_tiles = len(unique_tiles)
        if len(edge_tiles) == 0 or n_tiles == 0:
            return np.zeros(n_tiles + 1, dtype=np.int32), np.empty(0, dtype=np.int32)
        tile_idx = np.searchsorted(unique_tiles, edge_tiles).astype(np.int32)
        counts = np.bincount(tile_idx, minlength=n_tiles).astype(np.int32)
        offsets = np.zeros(n_tiles + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        edges = np.argsort(tile_idx, kind="mergesort").astype(np.int32)
        return offsets, edges

    def _ensure_tile_edge_csr(self, graph: RoadGraph) -> tuple[np.ndarray, np.ndarray]:
        if self.tile_edge_offsets is None or self.tile_edges is None:
            edge_tiles = graph.get_edge_tiles()
            self.tile_edge_offsets, self.tile_edges = self._build_tile_edge_csr(edge_tiles, self.unique_tiles)
        return self.tile_edge_offsets, self.tile_edges

    @classmethod
    def build(cls, graph: RoadGraph) -> "HybridRegionIndex":
        """Build the 3-channel hybrid retrieval index directly from a ``RoadGraph``."""
        t0 = time.perf_counter()
        edge_tiles = np.ascontiguousarray(graph.get_edge_tiles(), dtype=np.uint32)
        unique_tiles = np.unique(edge_tiles).astype(np.uint32)
        n_tiles = int(len(unique_tiles))
        forbidden_packed = np.ascontiguousarray(graph.get_forbidden_packed(), dtype=np.int64)
        tile_edge_offsets, tile_edges = cls._build_tile_edge_csr(edge_tiles, unique_tiles)

        # ----- Channel A: Structural Anchors -----
        rb_tile, rb_spin, rb_rad, arm_idx, arm_net, arm_abs, arm_arc = _extract_roundabout_arrays(
            graph, edge_tiles
        )
        hp_tile_raw, hp_deg_raw = _extract_hairpins_nb(
            graph.node_out_offsets,
            graph.node_out_edges,
            graph.edge_v,
            graph.edge_rev,
            graph.edge_start_heading,
            graph.edge_end_heading,
            graph.edge_is_roundabout,
            edge_tiles,
            forbidden_packed,
            HAIRPIN_MIN_DEG,
            HAIRPIN_MAX_DEG,
        )
        if len(hp_tile_raw) > 0:
            # Deduplicate hairpins per (tile_id, 10-deg angle bin) to keep memory minimal
            hp_bin = np.round(hp_deg_raw / 10.0).astype(np.int32) + 32
            hp_pack = (hp_tile_raw.astype(np.int64) << 16) | (hp_bin.astype(np.int64) & 0xFFFF)
            _, uniq_idx = np.unique(hp_pack, return_index=True)
            hp_tile = hp_tile_raw[uniq_idx].astype(np.uint32)
            hp_deg = hp_deg_raw[uniq_idx].astype(np.float32)
        else:
            hp_tile = np.empty(0, dtype=np.uint32)
            hp_deg = np.empty(0, dtype=np.float32)

        tun_tile, tun_len = _extract_tunnel_clusters(graph, edge_tiles)

        # Reuse the same bounded legal walks for pairs and connected triples.
        successors = _turn_successors_nb(
            graph.node_out_offsets, graph.node_out_edges, graph.edge_v, graph.edge_rev,
            graph.edge_length, graph.edge_start_heading, graph.edge_end_heading, forbidden_packed,
        )
        pairs, triples, turn_count, turn_masks = _turn_postings_nb(
            tile_edge_offsets, tile_edges, unique_tiles, graph.node_out_offsets, graph.node_out_edges,
            graph.edge_v, graph.edge_rev, graph.edge_start_heading, graph.edge_end_heading,
            forbidden_packed, successors,
        )
        del successors
        tp_keys, tp_offsets, tp_postings, tp_idf = _posting_csr(pairs, n_tiles)
        tt_keys, tt_offsets, tt_postings, tt_idf = _posting_csr(triples, n_tiles)
        del pairs, triples

        # ----- Channel C: Corridor Geometric Signature FAISS Index -----
        if graph.num_edges > 0 and n_tiles > 0:
            tiers = np.array(
                [
                    _highway_priority_tier(
                        graph.edge_highways[e],
                        int(graph.edge_is_roundabout[e]),
                        int(graph.edge_is_tunnel[e]),
                    )
                    for e in range(graph.num_edges)
                ],
                dtype=np.int8,
            )
            # Stable priority order: major/roundabout/tunnel roads first, then secondary/residential, then service
            seed_order = np.argsort(tiers, kind="mergesort").astype(np.int32)
            raw_vecs, raw_tiles = _sample_corridors_nb(
                seed_order,
                graph.node_out_offsets,
                graph.node_out_edges,
                graph.edge_v,
                graph.edge_rev,
                graph.edge_length,
                graph.edge_start_heading,
                graph.edge_end_heading,
                graph.edge_is_roundabout,
                graph.edge_is_tunnel,
                edge_tiles,
                graph.edge_pt_offsets,
                graph.pts_s,
                graph.pts_heading,
                forbidden_packed,
                MAX_RAW_CORRIDORS,
            )
            if len(raw_vecs) > MAX_CORRIDORS:
                keep_idx = np.linspace(0, len(raw_vecs) - 1, MAX_CORRIDORS, dtype=np.int64)
                corridor_vecs = np.ascontiguousarray(raw_vecs[keep_idx], dtype=np.float32)
                corridor_tiles = np.ascontiguousarray(raw_tiles[keep_idx], dtype=np.uint32)
            else:
                corridor_vecs = np.ascontiguousarray(raw_vecs, dtype=np.float32)
                corridor_tiles = np.ascontiguousarray(raw_tiles, dtype=np.uint32)
        else:
            corridor_vecs = np.empty((0, CORRIDOR_DESC_DIM), dtype=np.float32)
            corridor_tiles = np.empty(0, dtype=np.uint32)

        faiss_index = cls._build_faiss_index(corridor_vecs)
        index = cls(
            cache_key=graph.cache_key,
            num_edges=graph.num_edges,
            origin_lat=float(graph.origin_lat),
            origin_lon=float(graph.origin_lon),
            tile_deg=float(graph.tile_deg),
            unique_tiles=unique_tiles,
            tile_edge_offsets=tile_edge_offsets,
            tile_edges=tile_edges,
            rb_tile_id=rb_tile,
            rb_spin_ccw=rb_spin,
            rb_radius_m=rb_rad,
            rb_arm_rb_idx=arm_idx,
            rb_arm_net_turn_deg=arm_net,
            rb_arm_abs_turn_deg=arm_abs,
            rb_arm_arc_len_m=arm_arc,
            hp_tile_id=hp_tile,
            hp_angle_deg=hp_deg,
            tun_tile_id=tun_tile,
            tun_len_m=tun_len,
            tp_keys=tp_keys,
            tp_offsets=tp_offsets,
            tp_postings=tp_postings,
            tp_idf=tp_idf,
            tile_turn_count=turn_count,
            turn_masks=turn_masks,
            tt_keys=tt_keys,
            tt_offsets=tt_offsets,
            tt_postings=tt_postings,
            tt_idf=tt_idf,
            corridor_vecs=corridor_vecs,
            corridor_tiles=corridor_tiles,
            faiss_index=faiss_index,
            loaded_from_cache=False,
        )
        index.build_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return index

    def save(self, index_cache_dir: Path) -> Path:
        """Persist compact ``.dgidx.npz`` index without pickle."""
        index_cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = index_cache_dir / f"{self.cache_key}.dgidx.npz"
        tmp_path = index_cache_dir / f"{self.cache_key}.dgidx.tmp.npz"

        payload: dict[str, np.ndarray] = {
            "schema_version": np.array([SCHEMA_VERSION], dtype=np.int32),
            "num_edges": np.array([self.num_edges], dtype=np.int32),
            "origin_lat": np.array([self.origin_lat], dtype=np.float64),
            "origin_lon": np.array([self.origin_lon], dtype=np.float64),
            "tile_deg": np.array([self.tile_deg], dtype=np.float64),
            "unique_tiles": self.unique_tiles,
            "rb_tile_id": self.rb_tile_id,
            "rb_spin_ccw": self.rb_spin_ccw,
            "rb_radius_m": self.rb_radius_m,
            "rb_arm_rb_idx": self.rb_arm_rb_idx,
            "rb_arm_net_turn_deg": self.rb_arm_net_turn_deg,
            "rb_arm_abs_turn_deg": self.rb_arm_abs_turn_deg,
            "rb_arm_arc_len_m": self.rb_arm_arc_len_m,
            "hp_tile_id": self.hp_tile_id,
            "hp_angle_deg": self.hp_angle_deg,
            "tun_tile_id": self.tun_tile_id,
            "tun_len_m": self.tun_len_m,
            "tp_keys": self.tp_keys,
            "tp_offsets": self.tp_offsets,
            "tp_postings": self.tp_postings,
            "tp_idf": self.tp_idf,
            "tile_turn_count": self.tile_turn_count,
            "turn_masks": self.turn_masks,
            "tt_keys": self.tt_keys,
            "tt_offsets": self.tt_offsets,
            "tt_postings": self.tt_postings,
            "tt_idf": self.tt_idf,
            "corridor_vecs": self.corridor_vecs,
            "corridor_tiles": self.corridor_tiles,
        }
        if faiss is not None and self.faiss_index is not None and not isinstance(self.faiss_index, _NumpyFlatIPIndex) and len(self.corridor_vecs) > IVF_THRESHOLD:
            payload["faiss_bytes"] = faiss.serialize_index(self.faiss_index)

        np.savez_compressed(tmp_path, **payload)
        os.replace(tmp_path, out_path)
        return out_path

    @classmethod
    def load(cls, graph: RoadGraph, index_cache_dir: Path) -> "HybridRegionIndex | None":
        """Load a validated ``.dgidx.npz`` cache matching ``graph``, or return ``None``."""
        path = index_cache_dir / f"{graph.cache_key}.dgidx.npz"
        if not path.exists():
            return None
        t0 = time.perf_counter()
        try:
            with np.load(path, allow_pickle=False) as d:
                if int(d["schema_version"][0]) != SCHEMA_VERSION:
                    return None
                if int(d["num_edges"][0]) != graph.num_edges:
                    return None
                if abs(float(d["tile_deg"][0]) - float(graph.tile_deg)) > 1e-9:
                    return None
                if (
                    abs(float(d["origin_lat"][0]) - float(graph.origin_lat)) > 1e-5
                    or abs(float(d["origin_lon"][0]) - float(graph.origin_lon)) > 1e-5
                ):
                    return None

                corridor_vecs = np.ascontiguousarray(d["corridor_vecs"], dtype=np.float32)
                corridor_tiles = np.ascontiguousarray(d["corridor_tiles"], dtype=np.uint32)
                if faiss is not None and "faiss_bytes" in d.files:
                    faiss_index = faiss.deserialize_index(d["faiss_bytes"])
                else:
                    faiss_index = cls._build_faiss_index(corridor_vecs)

                index = cls(
                    cache_key=graph.cache_key,
                    num_edges=graph.num_edges,
                    origin_lat=float(d["origin_lat"][0]),
                    origin_lon=float(d["origin_lon"][0]),
                    tile_deg=float(d["tile_deg"][0]),
                    unique_tiles=np.ascontiguousarray(d["unique_tiles"], dtype=np.uint32),
                    tile_edge_offsets=None,
                    tile_edges=None,
                    rb_tile_id=np.ascontiguousarray(d["rb_tile_id"], dtype=np.uint32),
                    rb_spin_ccw=np.ascontiguousarray(d["rb_spin_ccw"], dtype=np.int8),
                    rb_radius_m=np.ascontiguousarray(d["rb_radius_m"], dtype=np.float32),
                    rb_arm_rb_idx=np.ascontiguousarray(d["rb_arm_rb_idx"], dtype=np.int32),
                    rb_arm_net_turn_deg=np.ascontiguousarray(d["rb_arm_net_turn_deg"], dtype=np.float32),
                    rb_arm_abs_turn_deg=np.ascontiguousarray(d["rb_arm_abs_turn_deg"], dtype=np.float32),
                    rb_arm_arc_len_m=np.ascontiguousarray(d["rb_arm_arc_len_m"], dtype=np.float32),
                    hp_tile_id=np.ascontiguousarray(d["hp_tile_id"], dtype=np.uint32),
                    hp_angle_deg=np.ascontiguousarray(d["hp_angle_deg"], dtype=np.float32),
                    tun_tile_id=np.ascontiguousarray(d["tun_tile_id"], dtype=np.uint32),
                    tun_len_m=np.ascontiguousarray(d["tun_len_m"], dtype=np.float32),
                    tp_keys=np.ascontiguousarray(d["tp_keys"], dtype=np.int32),
                    tp_offsets=np.ascontiguousarray(d["tp_offsets"], dtype=np.int32),
                    tp_postings=np.ascontiguousarray(d["tp_postings"], dtype=np.uint32),
                    tp_idf=np.ascontiguousarray(d["tp_idf"], dtype=np.float32),
                    tile_turn_count=d["tile_turn_count"],
                    turn_masks=d["turn_masks"],
                    tt_keys=d["tt_keys"],
                    tt_offsets=d["tt_offsets"],
                    tt_postings=d["tt_postings"],
                    tt_idf=d["tt_idf"],
                    corridor_vecs=corridor_vecs,
                    corridor_tiles=corridor_tiles,
                    faiss_index=faiss_index,
                    loaded_from_cache=True,
                )
                index.build_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return index
        except Exception:
            return None

    @classmethod
    def build_or_load(
        cls,
        graph: RoadGraph,
        index_cache_dir: Path | None = None,
    ) -> "HybridRegionIndex":
        """Load cached ``.dgidx.npz`` if valid, otherwise build and optionally persist it."""
        if index_cache_dir is not None:
            loaded = cls.load(graph, Path(index_cache_dir))
            if loaded is not None:
                return loaded
        idx = cls.build(graph)
        if index_cache_dir is not None:
            idx.save(Path(index_cache_dir))
        return idx

    # ------------------------------------------------------------------
    # Query channels
    # ------------------------------------------------------------------

    def _score_channel_a(
        self,
        motion: dict[str, Any],
        driving_side_hint: str | None = None,
    ) -> tuple[np.ndarray, dict[str, int]]:
        scores = np.zeros(self.n_tiles, dtype=np.float64)
        step_ds = np.asarray(motion.get("step_ds", ()), dtype=np.float32)
        step_dh = np.asarray(motion.get("step_dtheta", ()), dtype=np.float32)
        n = min(len(step_ds), len(step_dh))
        if n == 0 or self.n_tiles == 0:
            return scores, {"roundabouts": 0, "hairpins": 0, "tunnels": 0, "max_anchor_idf": 0.0}
        step_ds = step_ds[:n]
        step_dh = step_dh[:n]
        step_rb = (
            np.asarray(motion["step_rb"], dtype=np.float32)[:n]
            if "step_rb" in motion and len(motion["step_rb"]) >= n
            else np.zeros(n, dtype=np.float32)
        )
        step_tun = (
            np.asarray(motion["step_tun"], dtype=np.float32)[:n]
            if "step_tun" in motion and len(motion["step_tun"]) >= n
            else np.zeros(n, dtype=np.float32)
        )

        target_spin = 0
        if driving_side_hint:
            hint_u = driving_side_hint.strip().upper()
            if hint_u == "RHT":
                target_spin = 1
            elif hint_u == "LHT":
                target_spin = -1

        # 1) Roundabouts & chicanes
        rb_events, rb_intervals = _extract_query_roundabouts(step_ds, step_dh, step_rb)
        if rb_events and len(self._rb_tile_idx) > 0:
            rb_weight_base = max(0.35, self._rb_idf)
            for net_deg, abs_deg, arc_m, obs_spin in rb_events:
                per_tile_best = np.zeros(self.n_tiles, dtype=np.float64)
                for r_i in range(len(self._rb_tile_idx)):
                    ti = int(self._rb_tile_idx[r_i])
                    spin_r = int(self.rb_spin_ccw[r_i])
                    a0 = int(self._rb_arm_offsets[r_i])
                    a1 = int(self._rb_arm_offsets[r_i + 1])

                    sim = 0.45  # base roundabout presence score
                    if a1 > a0:
                        d_abs = np.abs(self._rb_arm_abs_s[a0:a1] - abs_deg)
                        d_net = np.abs(self._rb_arm_net_s[a0:a1] - net_deg)
                        # Allow speed bias 0.65x..1.55x on arc length via log ratio
                        arc_ref = np.maximum(self._rb_arm_arc_s[a0:a1], 5.0)
                        d_arc = np.abs(np.log(max(arc_m, 5.0) / arc_ref))
                        arm_sim = (
                            0.45 * np.exp(-0.5 * (d_abs / 42.0) ** 2)
                            + 0.30 * np.exp(-0.5 * (d_net / 45.0) ** 2)
                            + 0.25 * np.exp(-0.5 * (d_arc / 0.55) ** 2)
                        )
                        best_arm = float(np.max(arm_sim))
                        sim = max(sim, 0.35 + 1.15 * best_arm)

                    # Soft driving-side compatibility bonus (never hard-filter)
                    if target_spin != 0 and spin_r != 0:
                        if spin_r == target_spin:
                            sim *= 1.35
                        else:
                            sim *= 0.72
                    elif obs_spin != 0 and spin_r != 0:
                        sim *= 1.15 if spin_r == obs_spin else 0.88

                    if sim > per_tile_best[ti]:
                        per_tile_best[ti] = sim
                scores += per_tile_best * rb_weight_base

        # 2) Sharp hairpins (|angle| >= 115 deg), excluding turns inside roundabout intervals
        detected_turns = motion.get("detected_turns") or []
        hp_events: list[float] = []
        for t in detected_turns:
            ang = float(t.get("angle_deg", 0.0))
            if abs(ang) < HAIRPIN_MIN_DEG:
                continue
            step_k = int(t.get("step", -1))
            if any(a <= step_k < b for a, b in rb_intervals):
                continue
            hp_events.append(ang)

        max_anchor_idf = 0.0
        if rb_events and len(self._rb_tile_idx) > 0:
            max_anchor_idf = max(max_anchor_idf, self._rb_idf)
        if hp_events and len(self._hp_tile_idx) > 0:
            max_anchor_idf = max(max_anchor_idf, self._hp_idf)
            # Only give hairpins meaningful weight when they are actually rare across tiles
            hp_weight_base = max(0.15, self._hp_idf)
            for obs_ang in hp_events:
                per_tile_best = np.zeros(self.n_tiles, dtype=np.float64)
                same_sign = (self.hp_angle_deg * obs_ang) > 0.0
                d_ang = np.abs(self.hp_angle_deg - obs_ang)
                sims = np.where(
                    same_sign,
                    np.exp(-0.5 * (d_ang / 28.0) ** 2),
                    0.12 * np.exp(-0.5 * (np.abs(np.abs(self.hp_angle_deg) - abs(obs_ang)) / 30.0) ** 2),
                )
                np.maximum.at(per_tile_best, self._hp_tile_idx, sims)
                scores += per_tile_best * hp_weight_base

        # 3) Tunnels
        tun_events = _extract_query_tunnels(step_ds, step_tun)
        if tun_events and len(self._tun_tile_idx) > 0:
            max_anchor_idf = max(max_anchor_idf, self._tun_idf)
            tun_weight_base = max(0.35, self._tun_idf)
            log_tun_ref = np.log(np.maximum(self.tun_len_m.astype(np.float64), 10.0))
            for obs_len in tun_events:
                per_tile_best = np.zeros(self.n_tiles, dtype=np.float64)
                d_log = np.abs(log_tun_ref - math.log(max(obs_len, 10.0)))
                sims = 0.45 + 0.85 * np.exp(-0.5 * (d_log / 0.50) ** 2)
                np.maximum.at(per_tile_best, self._tun_tile_idx, sims)
                scores += per_tile_best * tun_weight_base

        return scores, {
            "roundabouts": len(rb_events),
            "hairpins": len(hp_events),
            "tunnels": len(tun_events),
            "max_anchor_idf": max_anchor_idf,
        }

    def _score_channel_b(self, motion: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
        scores = np.zeros(self.n_tiles, dtype=np.float32)
        best_scale_idx = np.full(self.n_tiles, -1, dtype=np.int8)
        detected_turns = motion.get("detected_turns") or []
        step_ds = np.asarray(motion.get("step_ds", ()), dtype=np.float64)
        if len(detected_turns) < 2 or len(step_ds) == 0 or len(self.tp_keys) == 0 or self.n_tiles == 0:
            return scores.astype(np.float64), best_scale_idx, 0

        cum_s = np.concatenate(([0.0], np.cumsum(step_ds)))
        n_steps = len(step_ds)

        valid_turns: list[tuple[int, float]] = []
        for t in detected_turns:
            ang = float(t.get("angle_deg", 0.0))
            if abs(ang) < 20.0:
                continue
            sk = max(0, min(n_steps - 1, int(t.get("step", 0))))
            valid_turns.append((sk, ang))

        if len(valid_turns) < 2:
            return scores.astype(np.float64), best_scale_idx, 0

        q_t1: list[float] = []
        q_t2: list[float] = []
        q_d: list[float] = []
        q_w: list[float] = []
        seen_raw_key: dict[int, int] = {}

        def _add_pair(i: int, j: int, base_w: float) -> None:
            s_i, a1 = valid_turns[i]
            s_j, a2 = valid_turns[j]
            if s_j <= s_i:
                return
            dist = float(cum_s[s_j] - cum_s[s_i])
            if dist < 10.0 or dist > 1800.0:
                return
            raw_k = _pack_turn_pair_key(
                _quantize_angle_bin(a1),
                _quantize_angle_bin(a2),
                _quantize_dist_bin(dist),
            )
            rep = seen_raw_key.get(raw_k, 0)
            seen_raw_key[raw_k] = rep + 1
            w = base_w * (0.5 ** min(rep, 3))
            q_t1.append(a1)
            q_t2.append(a2)
            q_d.append(dist)
            q_w.append(w)

        # Consecutive pairs (up to 40)
        n_t = len(valid_turns)
        consec_indices = range(n_t - 1)
        if n_t - 1 > 40:
            consec_indices = np.linspace(0, n_t - 2, 40, dtype=np.int32).tolist()
        for i in consec_indices:
            _add_pair(i, i + 1, 1.0)

        # Skip-1 pairs (up to 30) — downweighted when intervening turn is sharp (>= 45 deg),
        # stronger when intervening turn is gentle (< 45 deg, likely false-positive VO glitch).
        skip_indices = range(n_t - 2)
        if n_t - 2 > 30:
            skip_indices = np.linspace(0, n_t - 3, 30, dtype=np.int32).tolist()
        for i in skip_indices:
            mid_abs = abs(valid_turns[i + 1][1])
            _add_pair(i, i + 2, 0.50 if mid_abs < 45.0 else 0.10)

        if not q_t1:
            return scores.astype(np.float64), best_scale_idx, 0

        scores_f32, best_scale_idx = _query_channel_b_nb(
            np.array(q_t1, dtype=np.float32),
            np.array(q_t2, dtype=np.float32),
            np.array(q_d, dtype=np.float32),
            np.array(q_w, dtype=np.float32),
            SPEED_SCALES_B,
            SPEED_SCALE_PRIOR_B,
            _NB_DB1,
            _NB_DB2,
            _NB_DBD,
            _NB_W,
            self._tp_key_to_slot,
            self.tp_offsets,
            self._tp_postings_idx,
            self.tp_idf,
            self.n_tiles,
        )
        return scores_f32 * self._density_norm, best_scale_idx, len(q_t1)

    def _score_channel_b2(self, motion: dict[str, Any]) -> tuple[np.ndarray, int]:
        s = np.cumsum(motion.get("step_ds", ()), dtype=np.float64)
        turns = [(int(t["step"]), float(t["angle_deg"])) for t in motion.get("detected_turns", ())
                 if 0 <= t["step"] < len(s) and TP_MIN_TURN_DEG <= abs(t["angle_deg"]) <= 180.0]
        triples = []
        for (i, a), (j, b), (k, c) in zip(turns, turns[1:], turns[2:]):
            if i < j < k and s[i] < s[j] < s[k]:
                ratio = math.log((s[k] - s[j]) / (s[j] - s[i]))
                triples.append((a / TP_ANGLE_STEP_DEG, b / TP_ANGLE_STEP_DEG,
                                c / TP_ANGLE_STEP_DEG, ratio / TT_LOG_STEP))
        if not triples or not len(self.tt_keys):
            return np.zeros(self.n_tiles), 0
        if len(triples) > 40:
            triples = [triples[i] for i in np.linspace(0, len(triples) - 1, 40, dtype=int)]
        scores = _query_channel_b2_nb(np.asarray(triples), self._tt_key_to_slot, self.tt_offsets,
                                      self._tt_postings_idx, self.tt_idf, self.n_tiles)
        return scores, len(triples)

    def _score_channel_c(self, motion: dict[str, Any]) -> tuple[np.ndarray, int]:
        scores = np.zeros(self.n_tiles, dtype=np.float64)
        if self.faiss_index is None or len(self._corridor_tile_idx) == 0 or self.n_tiles == 0:
            return scores, 0

        step_ds = np.asarray(motion.get("step_ds", ()), dtype=np.float32)
        step_dh = np.asarray(motion.get("step_dtheta", ()), dtype=np.float32)
        n = min(len(step_ds), len(step_dh))
        if n < 4:
            return scores, 0
        step_ds = step_ds[:n]
        step_dh = step_dh[:n]
        step_rb = (
            np.asarray(motion["step_rb"], dtype=np.float32)[:n]
            if "step_rb" in motion and len(motion["step_rb"]) >= n
            else np.zeros(n, dtype=np.float32)
        )
        step_tun = (
            np.asarray(motion["step_tun"], dtype=np.float32)[:n]
            if "step_tun" in motion and len(motion["step_tun"]) >= n
            else np.zeros(n, dtype=np.float32)
        )

        total_ds = float(np.sum(step_ds))
        if total_ds < 60.0:
            return scores, 0

        q_vecs: list[np.ndarray] = []
        desc_buf = np.empty(CORRIDOR_DESC_DIM, dtype=np.float32)

        for sc in SPEED_SCALES_C:
            scaled_total = total_ds * sc
            if scaled_total < 80.0:
                continue
            if scaled_total <= CORRIDOR_LEN_M * 1.15:
                starts = [0.0]
            else:
                # Cap windows per scale so long clips stay well under 30 ms
                n_win = min(14, max(2, int(math.ceil((scaled_total - CORRIDOR_LEN_M) / 140.0)) + 1))
                starts = np.linspace(0.0, scaled_total - CORRIDOR_LEN_M, n_win).tolist()
            for s0 in starts:
                cov = _build_query_window_desc_nb(
                    step_ds, step_dh, step_rb, step_tun, float(sc), float(s0), CORRIDOR_LEN_M, desc_buf
                )
                if cov >= 80.0:
                    q_vecs.append(desc_buf.copy())

        if not q_vecs:
            return scores, 0

        q_mat = np.ascontiguousarray(np.vstack(q_vecs), dtype=np.float32)
        k = min(FAISS_TOPK, int(len(self._corridor_tile_idx)))
        # Avoid 12-thread OpenMP spin-up overhead on small/medium 12-D FAISS indexes.
        if faiss is not None and not isinstance(self.faiss_index, _NumpyFlatIPIndex) and self.faiss_index.ntotal <= IVF_THRESHOLD:
            prev_threads = faiss.omp_get_max_threads()
            faiss.omp_set_num_threads(1)
            try:
                dists, idxs = self.faiss_index.search(q_mat, k)
            finally:
                faiss.omp_set_num_threads(prev_threads)
        else:
            dists, idxs = self.faiss_index.search(q_mat, k)

        # Aggregate MAX inner-product score per tile_id
        flat_idxs = idxs.reshape(-1)
        flat_dists = dists.reshape(-1)
        valid = (flat_idxs >= 0) & (flat_dists > 0.0)
        if np.any(valid):
            t_idxs = self._corridor_tile_idx[flat_idxs[valid]]
            np.maximum.at(scores, t_idxs, flat_dists[valid].astype(np.float64))

        return scores, len(q_vecs)

    # ------------------------------------------------------------------
    # Public retrieval API
    # ------------------------------------------------------------------

    def query_tiles(
        self,
        motion: dict[str, Any],
        top_tiles: int = 80,
        driving_side_hint: str | None = None,
    ) -> dict[str, Any]:
        """Rank tiles across Channels A, B, C and fuse via Reciprocal Rank Fusion (RRF)."""
        t0 = time.perf_counter()
        if self.n_tiles == 0:
            return {
                "tiles": [],
                "scores": [],
                "ranked_tiles": [],
                "channel_scores": {},
                "query_stats": {"roundabouts": 0, "hairpins": 0, "tunnels": 0, "turn_pairs": 0, "turn_triples": 0, "windows": 0},
                "timing_ms": 0.0,
            }

        score_a, stats_a = self._score_channel_a(motion, driving_side_hint=driving_side_hint)
        score_b, best_scale_idx, n_pairs = self._score_channel_b(motion)
        score_b2, n_triples = self._score_channel_b2(motion)
        score_c, n_windows = self._score_channel_c(motion)

        rrf = np.zeros(self.n_tiles, dtype=np.float64)
        rank_a = np.zeros(self.n_tiles, dtype=np.int32)
        rank_b = np.zeros(self.n_tiles, dtype=np.int32)
        rank_b2 = np.zeros(self.n_tiles, dtype=np.int32)
        rank_c = np.zeros(self.n_tiles, dtype=np.int32)

        def _accumulate_channel(ch_scores: np.ndarray, weight: float, out_rank: np.ndarray) -> None:
            pos_idx = np.where(ch_scores > 1e-9)[0]
            if len(pos_idx) == 0:
                return
            order = pos_idx[np.argsort(-ch_scores[pos_idx], kind="mergesort")]
            ranks = np.arange(1, len(order) + 1, dtype=np.float64)
            out_rank[order] = ranks.astype(np.int32)
            rrf[order] += weight / (RRF_K + ranks)

        # Gate Channel A's RRF weight by anchor rarity so ubiquitous features (df ~ N_tiles)
        # never drown out precise Channel B turn-pair matches; boost Channel C when few turns exist.
        eff_w_a = CHANNEL_A_WEIGHT * min(1.0, float(stats_a.get("max_anchor_idf", 0.0)) / 0.8)
        eff_w_c = CHANNEL_C_WEIGHT if n_pairs >= 3 else CHANNEL_C_FALLBACK_WEIGHT
        _accumulate_channel(score_a, eff_w_a, rank_a)
        _accumulate_channel(score_b, CHANNEL_B_WEIGHT, rank_b)
        _accumulate_channel(score_b2, CHANNEL_B2_WEIGHT, rank_b2)
        _accumulate_channel(score_c, eff_w_c, rank_c)

        active = np.where(rrf > 0.0)[0]
        if len(active) == 0:
            # Deterministic fallback: return first up to top_tiles tiles with 0 score
            order = np.arange(min(self.n_tiles, top_tiles), dtype=np.int32)
        else:
            order = active[np.argsort(-rrf[active], kind="mergesort")][: max(1, int(top_tiles))]

        tiles_out: list[int] = []
        scores_out: list[float] = []
        ranked_tiles: list[dict[str, Any]] = []
        channel_scores: dict[int, dict[str, Any]] = {}

        for r_pos, ti_np in enumerate(order, start=1):
            ti = int(ti_np)
            tid = int(self.unique_tiles[ti])
            rrf_val = float(rrf[ti])
            sc_idx = int(best_scale_idx[ti])
            best_sc = float(SPEED_SCALES_B[sc_idx]) if sc_idx >= 0 else None
            diag = {
                "A": round(float(score_a[ti]), 5),
                "B": round(float(score_b[ti]), 5),
                "B2": round(float(score_b2[ti]), 5),
                "C": round(float(score_c[ti]), 5),
                "rank_A": int(rank_a[ti]) if rank_a[ti] > 0 else None,
                "rank_B": int(rank_b[ti]) if rank_b[ti] > 0 else None,
                "rank_B2": int(rank_b2[ti]) if rank_b2[ti] > 0 else None,
                "rank_C": int(rank_c[ti]) if rank_c[ti] > 0 else None,
                "rrf": round(rrf_val, 6),
                "best_speed_scale": best_sc,
            }
            tiles_out.append(tid)
            scores_out.append(rrf_val)
            channel_scores[tid] = diag
            ranked_tiles.append({"rank": r_pos, "tile_id": tid, "rrf_score": round(rrf_val, 6), "channels": diag})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tiles": tiles_out,
            "scores": scores_out,
            "ranked_tiles": ranked_tiles,
            "channel_scores": channel_scores,
            "query_stats": {
                "roundabouts": stats_a["roundabouts"],
                "hairpins": stats_a["hairpins"],
                "tunnels": stats_a["tunnels"],
                "turn_pairs": n_pairs,
                "turn_triples": n_triples,
                "windows": n_windows,
            },
            "timing_ms": round(elapsed_ms, 3),
        }

    def retrieve_corridors(
        self,
        graph: RoadGraph,
        motion: dict[str, Any],
        max_corridors: int = 10,
        max_edges_per_corridor: int = 18000,
        driving_side_hint: str | None = None,
        *,
        screen: bool = True,
        materialize: bool = True,
    ) -> list[dict[str, Any]]:
        """Grow local corridors around high-ranked seeds without transitive merging.

        For a joint beam, materialize=False returns original edge IDs instead
        of copying subgraphs. The leading result carries the shared anchor set.
        """
        if self.n_tiles == 0 or graph.num_edges == 0 or max_corridors <= 0:
            return []
        tile_edge_offsets, tile_edges = self._ensure_tile_edge_csr(graph)
        qres = self.query_tiles(motion, top_tiles=self.n_tiles, driving_side_hint=driving_side_hint)
        top_tiles = qres["tiles"]
        if not top_tiles:
            return []
        ch_scores = qres["channel_scores"]
        tile_rrf = dict(zip(top_tiles, qres["scores"]))
        proposals = None
        if screen and self.num_edges > 28_000:
            proposals = _screen_junctions(graph, motion, self.turn_masks)
            if proposals:
                # The ordered walk is stronger evidence than independent, local hits.
                groups = [proposals, *proposals.get("alternatives", [])]
                pivot_tiles = graph.get_edge_tiles()[np.concatenate([p["in"] for p in groups])]
                top_tiles = list(dict.fromkeys([*map(int, pivot_tiles), *top_tiles]))
                for tid in top_tiles:
                    if tid not in ch_scores:
                        tile_rrf[tid] = 0.0
                        ch_scores[tid] = dict(A=0.0, B=0.0, B2=0.0, C=0.0, best_speed_scale=None)

        # Dynamic multi-ring halo sized from estimated trajectory distance
        est_dist_m = float(motion.get("total_dist_m") or 0.0)
        if est_dist_m <= 0.0 and "step_ds" in motion:
            est_dist_m = float(np.sum(np.asarray(motion["step_ds"], dtype=np.float64)))
        halo_rings = compute_dynamic_halo_rings(est_dist_m, self.tile_deg, self.origin_lat)
        tile_m = _tile_size_m(self.tile_deg, self.origin_lat)

        results: list[dict[str, Any]] = []
        covered: set[int] = set()
        for best_tid in top_tiles:
            if best_tid in covered:
                continue
            rank = len(results) + 1
            center_lat, center_lon = _tile_center_latlon(best_tid, self.tile_deg)
            sy, sx = _tile_iy(best_tid), _tile_ix(best_tid)
            # Do not let a chain of adjacent top tiles pull the centroid away
            # from the seed. Rank within a ring, and suppress only tiles kept.
            nearby = []
            for dy in range(-halo_rings, halo_rings + 1):
                for dx in range(-halo_rings, halo_rings + 1):
                    tid = _pack_tile(sy + dy, sx + dx)
                    if tid in self._tile_id_to_idx:
                        nearby.append((max(abs(dy), abs(dx)), -tile_rrf.get(tid, 0.0), tid))
            ordered_tiles = [tid for _, _, tid in sorted(nearby)]
            edge_chunks: list[np.ndarray] = []
            kept_tiles: list[int] = []
            edge_total = 0
            cap = max(1, int(max_edges_per_corridor))

            for tid in ordered_tiles:
                ti = self._tile_id_to_idx[tid]
                e0 = int(tile_edge_offsets[ti])
                e1 = int(tile_edge_offsets[ti + 1])
                cnt = e1 - e0
                if cnt == 0:
                    continue
                if edge_total > 0 and edge_total + cnt > cap:
                    continue
                edge_chunks.append(tile_edges[e0:e1])
                kept_tiles.append(tid)
                edge_total += cnt
                if edge_total >= cap:
                    break

            if not edge_chunks:
                continue
            corridor_edges = np.concatenate(edge_chunks) if len(edge_chunks) > 1 else edge_chunks[0]

            # If even a single seed tile exceeds max_edges_per_corridor, keep closest edges to center
            if len(corridor_edges) > cap:
                cx_m, cy_m = latlon_to_enu(center_lat, center_lon, graph.origin_lat, graph.origin_lon)
                mid_x = 0.5 * (graph.node_x[graph.edge_u[corridor_edges]] + graph.node_x[graph.edge_v[corridor_edges]])
                mid_y = 0.5 * (graph.node_y[graph.edge_u[corridor_edges]] + graph.node_y[graph.edge_v[corridor_edges]])
                d2 = (mid_x - float(cx_m)) ** 2 + (mid_y - float(cy_m)) ** 2
                keep = np.argpartition(d2, cap - 1)[:cap]
                corridor_edges = corridor_edges[keep]

            covered.update(kept_tiles)
            seed_tiles = [tid for tid in kept_tiles if tid in ch_scores
                          and max(abs(_tile_iy(tid) - sy), abs(_tile_ix(tid) - sx)) <= 1]
            best_rrf = tile_rrf[best_tid]
            subgraph = (graph.extract_subgraph_by_edges(corridor_edges, sub_name=f"{graph.name} (Corridor #{rank})")
                        if materialize else None)
            best_diag = ch_scores[best_tid]
            results.append(
                {
                    "corridor_rank": rank,
                    "rrf_score": round(float(best_rrf), 6),
                    "seed_tiles": [int(t) for t in seed_tiles],
                    "halo_rings": int(halo_rings),
                    "num_edges": len(corridor_edges),
                    "edge_ids": corridor_edges,
                    "tiles": kept_tiles,
                    "center_lat": round(center_lat, 6),
                    "center_lon": round(center_lon, 6),
                    "subgraph": subgraph,
                    "channel_breakdown": {
                        "A": max(float(ch_scores[t]["A"]) for t in seed_tiles),
                        "B": max(float(ch_scores[t]["B"]) for t in seed_tiles),
                        "B2": max(float(ch_scores[t]["B2"]) for t in seed_tiles),
                        "C": max(float(ch_scores[t]["C"]) for t in seed_tiles),
                        "best_tile_id": int(best_tid),
                        "best_tile_rrf": round(float(best_rrf), 6),
                        "best_tile_channels": best_diag,
                        "expanded_tile_count": int(len(kept_tiles)),
                        "est_dist_m": round(est_dist_m, 1),
                        "tile_size_m": round(tile_m, 1),
                        "best_speed_scale": best_diag["best_speed_scale"],
                    },
                }
            )
            if len(results) >= max_corridors:
                break

        if results and proposals and not materialize:
            # The joint screen walks the original graph. Do not lose strong
            # pivots from a second anchor to the display corridor tile cap.
            results[0]["proposals"] = proposals
        return results
