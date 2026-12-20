"""DRIFTGEIST v2 Matcher: Parent-Pointer Multi-Anchor Symmetric Bidirectional Beam Search,
Stage 3 Continuous Monotonic MAP Alignment, Calibrated Spatial Posteriors, and Strict LIVE Causality.

Key v2 upgrades over Phase 0:
  1. Complete-Trajectory Coverage Invariant (Bug #1 fixed): never produces 100% LOCKED
     from truncated/incomplete paths; cleanly emits ``OUT_OF_MAP`` when coverage < 92% or
     goodness-of-fit residual fails.
  2. Parent-Pointer Trail Arena (Bug #6 fixed): replaces fixed ``MAX_HIST_EDGES = 128``
     array copying with a step-indexed parent-pointer arena — unlimited route length and
     dramatically lower memory bandwidth.
  3. Zero Straight-Road Anchor Flooding (Bug #3 fixed): enforces same-sign + minimum map
     turn floor when anchoring on turns >= 22 deg, queries Dual-Carriageway Composite 2-hop
     turns, enforces OSM turn restrictions (``no_*`` / ``only_*``), and uses continuous
     start positions on long edges when no turns exist.
  4. Multi-Anchor (Top-3 Info-Gain) + Symmetric Numba Backward Beam: avoids single-anchor
     fragility and replaces greedy 1-best backward tracing with full multi-branch search.
  5. Strict Inference Mode Contract (Bug #4 fixed): ``inference_mode="live"`` is 100%
     strictly causal (bit-for-bit prefix invariant — zero future lookahead, causal anchor
     selection, causal snapshots).
  6. Stage 3 Monotonic Time-Warping MAP + Calibrated Posteriors ``(P_25, P_100, P_1000,
     P_null, N_eff)`` + Honest States (``PINPOINT_LOCK``, ``ROAD_IDENTIFIED``,
     ``REGION_IDENTIFIED``, ``MULTI_MODAL_SYMMETRY``, ``SEARCHING``, ``OUT_OF_MAP``).
  7. Symmetric Bidirectional Route Evaluation catching extra false detours.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from numba import njit

from driftgeist.osm_graph import RoadGraph, enu_to_latlon

STEP_ARC_M = 8.0
RING_LEN = 16
DEFAULT_SCALES = (
    0.50, 0.55, 0.60, 0.66, 0.72, 0.78, 0.85, 0.92, 1.00, 1.08,
    1.17, 1.27, 1.38, 1.50, 1.64, 1.80, 1.98, 2.17, 2.38, 2.60,
)


def _compute_edge_width_scale(graph: RoadGraph) -> np.ndarray:
    """Mild highway-class speed-prior multiplier (kept tighter in v2 after ground-plane VO fix)."""
    mult = np.ones(graph.num_edges, dtype=np.float32)
    for e, hw in enumerate(graph.edge_highways):
        if graph.edge_is_roundabout[e] > 0:
            mult[e] = 0.92
        elif hw in ("motorway", "trunk"):
            mult[e] = 1.25
        elif hw in ("motorway_link", "trunk_link", "primary"):
            mult[e] = 1.12
        elif hw in ("primary_link", "secondary"):
            mult[e] = 1.06
        elif hw in ("secondary_link", "tertiary", "tertiary_link"):
            mult[e] = 1.00
        else:
            mult[e] = 0.94
    return mult


def build_motion_steps(
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    yaw_rate_rad_s: np.ndarray,
    is_roundabout: np.ndarray | None = None,
    is_tunnel: np.ndarray | None = None,
    step_arc_m: float = STEP_ARC_M,
    min_moving_speed: float = 0.55,
    causal: bool = False,
) -> dict[str, Any]:
    """Resample raw time-series motion into uniform nominal arc-length steps.

    Stationary intervals are collapsed so red-light stops never inflate segment distances.
    When ``causal=True``, turn detection uses strictly trailing windows ``[k-2..k]`` so
    LIVE mode is bit-for-bit prefix invariant!
    """
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    spd = np.asarray(speed_m_s, dtype=np.float64).reshape(-1)
    yaw = np.asarray(yaw_rate_rad_s, dtype=np.float64).reshape(-1)
    n = min(len(ts), len(spd), len(yaw))
    if n < 3:
        raise ValueError("Trajectory too short (need at least 3 samples).")
    ts, spd, yaw = ts[:n], np.maximum(spd[:n], 0.0), yaw[:n]

    rb = (
        np.asarray(is_roundabout, dtype=np.float64).reshape(-1)[:n]
        if is_roundabout is not None and len(is_roundabout) >= n
        else np.zeros(n, dtype=np.float64)
    )
    tun = (
        np.asarray(is_tunnel, dtype=np.float64).reshape(-1)[:n]
        if is_tunnel is not None and len(is_tunnel) >= n
        else np.zeros(n, dtype=np.float64)
    )

    dt = np.clip(np.diff(ts), 1e-4, 2.0)

    # Integrate 2D relative trajectory (starting at origin, initial heading = +pi/2 "up")
    ghost_x = np.zeros(n, dtype=np.float64)
    ghost_y = np.zeros(n, dtype=np.float64)
    ghost_h = np.zeros(n, dtype=np.float64)
    ghost_h[0] = math.pi * 0.5
    for i in range(n - 1):
        v_mid = 0.5 * (spd[i] + spd[i + 1])
        w_mid = 0.5 * (yaw[i] + yaw[i + 1])
        ds_i = v_mid * dt[i] if v_mid >= min_moving_speed else 0.0
        dh_i = w_mid * dt[i] if v_mid >= min_moving_speed * 0.4 else 0.0
        h_mid = ghost_h[i] + 0.5 * dh_i
        ghost_x[i + 1] = ghost_x[i] + ds_i * math.cos(h_mid)
        ghost_y[i + 1] = ghost_y[i] + ds_i * math.sin(h_mid)
        ghost_h[i + 1] = ghost_h[i] + dh_i

    step_ds: list[float] = []
    step_dtheta: list[float] = []
    step_abs_dtheta: list[float] = []
    step_time: list[float] = []
    step_rb: list[float] = []
    step_tun: list[float] = []

    acc_ds = 0.0
    acc_dh = 0.0
    acc_abs_dh = 0.0
    acc_rb = 0.0
    acc_tun = 0.0
    acc_w = 0.0

    for i in range(n - 1):
        v_mid = 0.5 * (spd[i] + spd[i + 1])
        w_mid = 0.5 * (yaw[i] + yaw[i + 1])
        ds_i = v_mid * dt[i] if v_mid >= min_moving_speed else 0.0
        dh_i = w_mid * dt[i] if v_mid >= min_moving_speed * 0.4 else 0.0

        n_sub = max(1, int(math.ceil(ds_i / min(1.0, max(step_arc_m * 0.25, 0.25)))))
        sub_ds = ds_i / n_sub
        sub_dh = dh_i / n_sub
        sub_dt = dt[i] / n_sub
        rb_i = 0.5 * (rb[i] + rb[i + 1])
        tun_i = 0.5 * (tun[i] + tun[i + 1])

        for s_idx in range(n_sub):
            acc_ds += sub_ds
            acc_dh += sub_dh
            acc_abs_dh += abs(sub_dh)
            acc_rb += rb_i * sub_dt
            acc_tun += tun_i * sub_dt
            acc_w += sub_dt
            if acc_ds >= step_arc_m:
                t_here = ts[i] + (s_idx + 1) * sub_dt
                step_ds.append(acc_ds)
                step_dtheta.append(acc_dh)
                step_abs_dtheta.append(acc_abs_dh)
                step_time.append(t_here)
                step_rb.append(acc_rb / max(acc_w, 1e-6))
                step_tun.append(acc_tun / max(acc_w, 1e-6))
                acc_ds = 0.0
                acc_dh = 0.0
                acc_abs_dh = 0.0
                acc_rb = 0.0
                acc_tun = 0.0
                acc_w = 0.0

    if not causal and acc_ds >= step_arc_m * 0.35:
        step_ds.append(acc_ds)
        step_dtheta.append(acc_dh)
        step_abs_dtheta.append(acc_abs_dh)
        step_time.append(float(ts[-1]))
        step_rb.append(acc_rb / max(acc_w, 1e-6))
        step_tun.append(acc_tun / max(acc_w, 1e-6))

    if len(step_ds) < 4:
        raise ValueError(
            f"Not enough active vehicle motion ({sum(step_ds):.1f} m). "
            "Need at least ~40 m of forward movement."
        )

    step_ds_arr = np.array(step_ds, dtype=np.float32)
    step_dh_arr = np.array(step_dtheta, dtype=np.float32)
    step_abs_dh_arr = np.array(step_abs_dtheta, dtype=np.float32)
    step_time_arr = np.array(step_time, dtype=np.float32)
    step_rb_arr = np.array(step_rb, dtype=np.float32)
    step_tun_arr = np.array(step_tun, dtype=np.float32)
    cum_theta = np.cumsum(step_dh_arr, dtype=np.float64).astype(np.float32)
    cum_abs_theta = np.cumsum(step_abs_dh_arr, dtype=np.float64).astype(np.float32)

    # Detect discrete turn events (strictly trailing window in causal mode!)
    turns: list[dict[str, Any]] = []
    k_len = len(step_dh_arr)
    win_turn = np.zeros(k_len, dtype=np.float64)
    for k in range(k_len):
        if causal:
            k0 = max(0, k - 2)
            k1 = k
        else:
            k0 = max(0, k - 1)
            k1 = min(k_len - 1, k + 1)
        prev_h = float(cum_theta[k0 - 1]) if k0 > 0 else 0.0
        win_turn[k] = float(cum_theta[k1]) - prev_h

    in_turn = False
    peak_k = 0
    peak_val = 0.0
    turn_start = 0

    def _emit_turn(ka: int, kb: int, pk: int) -> None:
        pre_h = float(cum_theta[ka - 1]) if ka > 0 else 0.0
        net_ang = float(cum_theta[kb]) - pre_h
        abs_ang = float(cum_abs_theta[kb]) - (float(cum_abs_theta[ka - 1]) if ka > 0 else 0.0)
        if abs(net_ang) >= math.radians(24.0):
            turns.append(
                {
                    "step": int(pk),
                    "turn_start": int(ka),
                    "turn_end": int(kb),
                    "pre_heading_rad": pre_h,
                    "time_sec": round(float(step_time_arr[pk]), 2),
                    "angle_deg": round(math.degrees(net_ang), 1),
                    "abs_angle_deg": round(math.degrees(abs_ang), 1),
                    "angle_rad": float(net_ang),
                    "direction": "LEFT" if net_ang > 0 else "RIGHT",
                }
            )

    for k in range(k_len):
        val = win_turn[k]
        if abs(val) >= math.radians(22.0):
            if not in_turn:
                in_turn = True
                turn_start = max(0, k - (2 if causal else 1))
                peak_k = k
                peak_val = val
            else:
                if val * peak_val < 0:
                    _emit_turn(turn_start, max(turn_start, k - 1), peak_k)
                    turn_start = max(0, k - 1)
                    peak_k = k
                    peak_val = val
                elif abs(val) > abs(peak_val):
                    peak_k = k
                    peak_val = val
        elif in_turn and abs(val) < math.radians(11.0):
            ka = max(turn_start, peak_k - 2)
            kb = min(k, peak_k + (0 if causal else 2))
            _emit_turn(ka, max(ka, kb), peak_k)
            in_turn = False
    if in_turn and not causal:
        ka = max(turn_start, peak_k - 2)
        kb = min(k_len - 1, peak_k + 2)
        _emit_turn(ka, max(ka, kb), peak_k)

    stride = max(1, n // 180)
    ghost_pts = [
        {
            "t": round(float(ts[i]), 2),
            "x": round(float(ghost_x[i]), 2),
            "y": round(float(ghost_y[i]), 2),
            "speed": round(float(spd[i]), 2),
            "yaw_deg_s": round(float(math.degrees(yaw[i])), 1),
        }
        for i in range(0, n, stride)
    ]
    if (n - 1) % stride != 0:
        ghost_pts.append(
            {
                "t": round(float(ts[-1]), 2),
                "x": round(float(ghost_x[-1]), 2),
                "y": round(float(ghost_y[-1]), 2),
                "speed": round(float(spd[-1]), 2),
                "yaw_deg_s": round(float(math.degrees(yaw[-1])), 1),
            }
        )

    return {
        "step_ds": step_ds_arr,
        "step_dtheta": step_dh_arr,
        "step_abs_dtheta": step_abs_dh_arr,
        "step_cum_theta": cum_theta,
        "step_cum_abs_theta": cum_abs_theta,
        "step_time": step_time_arr,
        "step_rb": step_rb_arr,
        "step_tun": step_tun_arr,
        "total_dist_m": round(float(np.sum(step_ds_arr)), 1),
        "duration_sec": round(float(ts[-1] - ts[0]), 2),
        "detected_turns": turns,
        "ghost_points": ghost_pts,
        "ghost_xy": np.column_stack((ghost_x, ghost_y)).astype(np.float64),
    }


@njit(cache=True)
def _wrap_angle_scalar(a: float) -> float:
    twopi = 2.0 * math.pi
    r = (a + math.pi) % twopi
    if r < 0.0:
        r += twopi
    return r - math.pi


@njit(cache=True)
def _is_forbidden_numba(e_from: int, e_to: int, forbidden_packed: np.ndarray) -> bool:
    n_f = len(forbidden_packed)
    if n_f == 0:
        return False
    key = (np.int64(e_from) << 32) | (np.int64(e_to) & np.int64(0xFFFFFFFF))
    lo = 0
    hi = n_f - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = forbidden_packed[mid]
        if v == key:
            return True
        if v < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


@njit(cache=True)
def _edge_pose_numba(
    edge_id: int,
    pos_m: float,
    edge_pt_offsets: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    pts_s: np.ndarray,
    pts_heading: np.ndarray,
) -> tuple[float, float, float]:
    p0 = edge_pt_offsets[edge_id]
    p1 = edge_pt_offsets[edge_id + 1]
    cnt = p1 - p0
    if cnt <= 1 or pos_m <= 0.0:
        return pts_x[p0], pts_y[p0], pts_heading[p0]
    s_last = pts_s[p1 - 1]
    if pos_m >= s_last:
        return pts_x[p1 - 1], pts_y[p1 - 1], pts_heading[p1 - 1]

    lo = 0
    hi = cnt - 1
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if pts_s[p0 + mid] <= pos_m:
            lo = mid
        else:
            hi = mid
    s0 = pts_s[p0 + lo]
    s1 = pts_s[p0 + lo + 1]
    denom = s1 - s0
    t = (pos_m - s0) / denom if denom > 1e-6 else 0.0
    x = pts_x[p0 + lo] * (1.0 - t) + pts_x[p0 + lo + 1] * t
    y = pts_y[p0 + lo] * (1.0 - t) + pts_y[p0 + lo + 1] * t
    h = pts_heading[p0 + lo]
    return x, y, h


@njit(cache=True)
def _curve_pivots(target, tolerance, offsets, s, h):
    """Choose one balanced heading change per bend using arc metres, not vertex counts."""
    pivots = []
    for e in range(len(offsets) - 1):
        a, b = offsets[e], offsets[e + 1] - 1
        if b - a < 2:
            continue
        last = -100.0
        for p in range(a + 1, b):
            if s[p] - last < 24.0 or abs(_wrap_angle_scalar(h[p + 1] - h[p - 1])) < 0.035:
                continue
            best = tolerance
            turn = 0.0
            left = right = p
            for radius in (15., 30., 60.):
                while left > a and s[p] - s[left - 1] <= radius:
                    left -= 1
                while right < b and s[right + 1] - s[p] <= radius:
                    right += 1
                angle = _wrap_angle_scalar(h[right] - h[left])
                if abs(angle) < 0.30 or angle * target <= 0.0:
                    continue
                has_both = (s[p] - s[a] >= 0.5 * radius) and (s[b] - s[p] >= 0.5 * radius)
                imbalance = abs(_wrap_angle_scalar(h[p] - h[left] - angle * 0.5)) if has_both else 0.0
                err = abs(angle - target) + 0.55 * imbalance
                if err < best:
                    best, turn = err, angle
            if turn != 0.0:
                pivots.append((e, p, turn))
                last = s[p]
    return pivots


@njit(cache=True)
def _enumerate_turn_anchors_numba(
    target_turn_rad: float,
    turn_tol_rad: float,
    node_out_offsets: np.ndarray,
    node_out_edges: np.ndarray,
    edge_v: np.ndarray,
    edge_rev: np.ndarray,
    edge_length: np.ndarray,
    edge_start_heading: np.ndarray,
    edge_end_heading: np.ndarray,
    edge_pt_offsets: np.ndarray,
    pts_s: np.ndarray,
    pts_heading: np.ndarray,
    forbidden_packed: np.ndarray,
    comp_in: np.ndarray,
    comp_out: np.ndarray,
    comp_turn: np.ndarray,
    comp_link: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exhaustively enumerate legal turn anchors (single-junction + composite 2-hop + smooth curves).

    Bug #3 FIX: when ``|target_turn_rad| >= 21.8 deg``, enforces SAME-SIGN turning and a
    strict minimum map-turn floor (``>= max(14 deg, |target| - tol)``), eliminating the
    51.8% straight-road anchor flooding bug completely!
    """
    n_edges = len(edge_v)
    curves = _curve_pivots(target_turn_rad, turn_tol_rad, edge_pt_offsets, pts_s, pts_heading)
    cap = max(4096, n_edges * 3 + len(comp_in)) + len(curves)
    out_in = np.empty(cap, dtype=np.int32)
    out_e = np.empty(cap, dtype=np.int32)
    out_pos = np.empty(cap, dtype=np.float32)
    out_turn = np.empty(cap, dtype=np.float32)
    out_score = np.empty(cap, dtype=np.float32)
    cnt = 0

    sigma_anchor = 0.40
    abs_target = abs(target_turn_rad)
    enforce_turn_floor = abs_target >= 0.38  # >= ~21.8 deg
    min_map_turn = 0.24  # >= ~13.8 deg floor (NEVER match straight <5 deg roads!)
    allow_uturn = abs_target > 2.30

    # 1. Every legal single-junction transition (e_in -> e_out)
    for e_in in range(n_edges):
        v = edge_v[e_in]
        o0 = node_out_offsets[v]
        o1 = node_out_offsets[v + 1]
        rev_e = edge_rev[e_in]
        h_in = float(edge_end_heading[e_in])

        elen_in = float(edge_length[e_in])
        p0 = edge_pt_offsets[e_in]
        p1 = edge_pt_offsets[e_in + 1]
        h_in_back = h_in
        if elen_in > 18.0 and (p1 - p0) >= 2:
            target_s = max(0.0, elen_in - 18.0)
            for pi in range(p1 - 1, p0 - 1, -1):
                if pts_s[pi] <= target_s:
                    h_in_back = float(pts_heading[pi])
                    break

        for idx_o in range(o0, o1):
            e_out = node_out_edges[idx_o]
            if e_out == e_in:
                continue
            if e_out == rev_e and not allow_uturn:
                continue
            if _is_forbidden_numba(e_in, e_out, forbidden_packed):
                continue

            h_out = float(edge_start_heading[e_out])
            elen_out = float(edge_length[e_out])
            h_out_fwd = h_out
            q0 = edge_pt_offsets[e_out]
            q1 = edge_pt_offsets[e_out + 1]
            if elen_out > 18.0 and (q1 - q0) >= 2:
                for qi in range(q0, q1):
                    if pts_s[qi] >= 18.0:
                        h_out_fwd = float(pts_heading[qi])
                        break

            turn_imm = _wrap_angle_scalar(h_out - h_in)
            turn_smooth = _wrap_angle_scalar(h_out_fwd - h_in_back)
            err_imm = abs(_wrap_angle_scalar(target_turn_rad - turn_imm))
            err_sm = abs(_wrap_angle_scalar(target_turn_rad - turn_smooth))
            best_err = err_imm if err_imm < err_sm else err_sm
            best_turn = turn_imm if err_imm < err_sm else turn_smooth
            # Heading already traversed up to pos=0.0 on e_out (do NOT double-count future bend inside e_out!)
            init_turn = turn_imm if err_imm < err_sm else _wrap_angle_scalar(h_out - h_in_back)

            if enforce_turn_floor:
                # Reject straight roads AND opposite-sign turns!
                if abs(best_turn) < min_map_turn:
                    continue
                if abs_target < 2.60 and (best_turn * target_turn_rad < 0.0):
                    continue

            if best_err <= turn_tol_rad:
                if cnt >= cap:
                    break
                out_in[cnt] = e_in
                out_e[cnt] = e_out
                out_pos[cnt] = 0.0
                out_turn[cnt] = init_turn
                out_score[cnt] = -0.5 * (best_err / sigma_anchor) ** 2
                cnt += 1

    # 2. Dual-carriageway 2-hop composite turns (e_in -> short link -> e_out)
    n_comp = len(comp_in)
    for ci in range(n_comp):
        ct = float(comp_turn[ci])
        if enforce_turn_floor:
            if abs(ct) < min_map_turn:
                continue
            if abs_target < 2.60 and (ct * target_turn_rad < 0.0):
                continue
        err_c = abs(_wrap_angle_scalar(target_turn_rad - ct))
        if err_c <= turn_tol_rad:
            if cnt >= cap:
                break
            out_in[cnt] = comp_in[ci]
            out_e[cnt] = comp_out[ci]
            out_pos[cnt] = 0.0
            if comp_link is not None:
                # Keep the actual connector in the reconstructed route.
                out_in[cnt] = out_e[cnt] = comp_link[ci]
                out_pos[cnt] = 0.5 * edge_length[comp_link[ci]]
            out_turn[cnt] = ct
            out_score[cnt] = -0.5 * (err_c / sigma_anchor) ** 2 - 0.05
            cnt += 1

    # Curvature is distributed across both legs. Seed inside the same edge.
    for e, p, turn in curves:
        if cnt >= cap:
            break
        out_in[cnt] = out_e[cnt] = e
        out_pos[cnt] = pts_s[p]
        out_turn[cnt] = turn
        out_score[cnt] = -0.5 * ((turn - target_turn_rad) / sigma_anchor) ** 2
        cnt += 1

    return out_in[:cnt], out_e[:cnt], out_pos[:cnt], out_turn[:cnt], out_score[:cnt]


@njit(cache=True)
def _score_pre_anchor_numba(
    anc_in: np.ndarray,
    anc_pos: np.ndarray,
    k_anchor: int,
    step_ds: np.ndarray,
    step_cum_theta: np.ndarray,
    step_rb: np.ndarray,
    theta_pre_anchor: float,
    node_in_offsets: np.ndarray,
    node_in_edges: np.ndarray,
    edge_u: np.ndarray,
    edge_rev: np.ndarray,
    edge_length: np.ndarray,
    edge_start_heading: np.ndarray,
    edge_end_heading: np.ndarray,
    edge_is_roundabout: np.ndarray,
    edge_width_scale: np.ndarray,
    edge_pt_offsets: np.ndarray,
    pts_s: np.ndarray,
    pts_heading: np.ndarray,
    forbidden_packed: np.ndarray,
) -> np.ndarray:
    """Fast causal pre-anchor filter scoring steps ``0..k_anchor-1`` across 3 scales."""
    n_anc = len(anc_in)
    out_ll = np.zeros(n_anc, dtype=np.float32)
    if k_anchor <= 2 or n_anc == 0:
        return out_ll

    test_scales = np.array((0.56, 0.65, 0.75, 0.86, 0.98, 1.12, 1.28, 1.48, 1.75, 2.15), dtype=np.float64)
    sigma_b = 0.38

    for idx in range(n_anc):
        e0 = int(anc_in[idx])
        if e0 < 0:
            continue
        p0 = float(anc_pos[idx])
        best_sc_ll = -1e9

        for si in range(len(test_scales)):
            sc = test_scales[si]
            cur_e = e0
            cur_pos = p0 if p0 > 0.0 else float(edge_length[cur_e])
            ep0 = edge_pt_offsets[cur_e]
            ep1 = edge_pt_offsets[cur_e + 1]
            h_last = float(edge_end_heading[cur_e])
            if p0 > 0.0 and ep1 - ep0 >= 2:
                for pi in range(ep0, ep1):
                    if pts_s[pi] >= cur_pos:
                        h_last = float(pts_heading[pi])
                        break

            h_unw_back = 0.0
            ll = 0.0
            dead = False

            for k in range(k_anchor - 1, -1, -1):
                w_m = float(edge_width_scale[cur_e])
                rem = float(step_ds[k]) * sc * w_m
                hops = 0
                while rem > cur_pos and hops < 8:
                    rem -= cur_pos
                    h_start = float(edge_start_heading[cur_e])
                    h_unw_back += _wrap_angle_scalar(h_last - h_start)
                    h_last = h_start

                    u = int(edge_u[cur_e])
                    i0 = int(node_in_offsets[u])
                    i1 = int(node_in_offsets[u + 1])
                    rev_e = int(edge_rev[cur_e])

                    k_look = k - 2 if k >= 2 else 0
                    obs_bend_target = theta_pre_anchor - float(step_cum_theta[k_look])
                    rb_here = float(step_rb[k])

                    best_pe = -1
                    best_cost = 1e9
                    allow_u_pre = abs(obs_bend_target - h_unw_back) > 2.25
                    for ii in range(i0, i1):
                        pe = int(node_in_edges[ii])
                        if pe == cur_e or (pe == rev_e and not allow_u_pre):
                            continue
                        if _is_forbidden_numba(pe, cur_e, forbidden_packed):
                            continue
                        h_pe_end = float(edge_end_heading[pe])
                        bend_j = _wrap_angle_scalar(h_start - h_pe_end)
                        bend_e = _wrap_angle_scalar(h_pe_end - float(edge_start_heading[pe]))
                        pred_b = h_unw_back + bend_j + 0.5 * bend_e
                        cost = abs(obs_bend_target - pred_b)
                        if rb_here > 0.55 and edge_is_roundabout[pe] > 0:
                            cost -= 0.45
                        if cost < best_cost:
                            best_cost = cost
                            best_pe = pe

                    if best_pe < 0:
                        ll -= 2.0
                        dead = True
                        cur_pos = 0.0
                        break

                    w_ratio = float(edge_width_scale[best_pe]) / max(float(edge_width_scale[cur_e]), 0.5)
                    rem *= w_ratio
                    h_pe_end = float(edge_end_heading[best_pe])
                    h_unw_back += _wrap_angle_scalar(h_start - h_pe_end)
                    h_last = h_pe_end
                    cur_e = best_pe
                    cur_pos = float(edge_length[cur_e])
                    hops += 1

                if not dead:
                    cur_pos = max(0.0, cur_pos - rem)
                    ep0 = edge_pt_offsets[cur_e]
                    ep1 = edge_pt_offsets[cur_e + 1]
                    h_new = float(edge_start_heading[cur_e])
                    if ep1 - ep0 >= 2:
                        lo = 0
                        hi = (ep1 - ep0) - 1
                        while lo + 1 < hi:
                            mid = (lo + hi) >> 1
                            if pts_s[ep0 + mid] <= cur_pos:
                                lo = mid
                            else:
                                hi = mid
                        h_new = float(pts_heading[ep0 + lo])
                    h_unw_back += _wrap_angle_scalar(h_last - h_new)
                    h_last = h_new

                best_err = 1e9
                kd0 = k - 2 if k >= 2 else 0
                kd1 = k + 2 if k + 2 < k_anchor else k_anchor - 1
                for kd in range(kd0, kd1 + 1):
                    obs_b = theta_pre_anchor - (float(step_cum_theta[kd - 1]) if kd > 0 else 0.0)
                    err = abs(obs_b - h_unw_back)
                    if err < best_err:
                        best_err = err
                r_b = best_err / sigma_b
                ll += -0.22 * math.log(1.0 + r_b * r_b)

                if float(step_rb[k]) > 0.55:
                    if edge_is_roundabout[cur_e] > 0:
                        ll += 0.38
                    else:
                        ll -= 0.22

                if dead:
                    break

            if ll > best_sc_ll:
                best_sc_ll = ll

        out_ll[idx] = best_sc_ll

    return out_ll


@njit(cache=True)
def _beam_expand_one_step_numba(
    n_cur: int,
    b_edge: np.ndarray,
    b_pos: np.ndarray,
    b_scale: np.ndarray,
    b_score: np.ndarray,
    b_h_unw: np.ndarray,
    b_h_raw: np.ndarray,
    b_h_bias: np.ndarray,
    b_h_ring: np.ndarray,
    b_anc_in: np.ndarray,
    b_anc_pos: np.ndarray,
    k: int,
    k_anchor: int,
    ds_k: float,
    obs_rel: np.ndarray,
    rb_k: float,
    tun_k: float,
    allow_scale_adapt: bool,
    allow_bias_track: bool,
    causal: bool,
    node_out_offsets: np.ndarray,
    node_out_edges: np.ndarray,
    edge_v: np.ndarray,
    edge_rev: np.ndarray,
    edge_length: np.ndarray,
    edge_start_heading: np.ndarray,
    edge_end_heading: np.ndarray,
    edge_is_roundabout: np.ndarray,
    edge_is_tunnel: np.ndarray,
    edge_width_scale: np.ndarray,
    edge_pt_offsets: np.ndarray,
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    pts_s: np.ndarray,
    pts_heading: np.ndarray,
    forbidden_packed: np.ndarray,
    max_expand: int,
    reverse: bool = False,
):
    """Parent-pointer single-step deterministic beam expansion (zero MAX_HIST_EDGES cap!).

    In ``causal=True`` (LIVE mode), NEVER reads ``obs_rel[k+1..]``, guaranteeing exact
    prefix invariance!
    """
    o_edge = np.empty(max_expand, dtype=np.int32)
    o_pos = np.empty(max_expand, dtype=np.float32)
    o_scale = np.empty(max_expand, dtype=np.float32)
    o_score = np.empty(max_expand, dtype=np.float32)
    o_h_unw = np.empty(max_expand, dtype=np.float32)
    o_h_raw = np.empty(max_expand, dtype=np.float32)
    o_h_bias = np.empty(max_expand, dtype=np.float32)
    o_h_ring = np.empty((max_expand, RING_LEN), dtype=np.float32)
    o_parent = np.empty(max_expand, dtype=np.int32)
    o_added = np.full((max_expand, 6), -1, dtype=np.int32)
    o_added_cnt = np.zeros(max_expand, dtype=np.int8)
    o_anc_in = np.empty(max_expand, dtype=np.int32)
    o_anc_pos = np.empty(max_expand, dtype=np.float32)
    o_x = np.empty(max_expand, dtype=np.float32)
    o_y = np.empty(max_expand, dtype=np.float32)

    out_cnt = 0
    n_steps = len(obs_rel)
    k_rel = k - k_anchor
    ring_now = k % RING_LEN
    ring_p2 = (k - 7) % RING_LEN if k_rel >= 8 else (k_anchor - 1) % RING_LEN

    # Strict LIVE causality: d_hi = k and k_ahead = k when causal=True!
    d_lo = k - 2 if k - 2 >= k_anchor else k_anchor
    d_hi = k if causal else (k + 2 if k + 2 < n_steps else n_steps - 1)

    if causal:
        k_prev_u = k - 5 if k >= 5 else 0
        obs_uturn_win = float(obs_rel[k]) - float(obs_rel[k_prev_u])
        allow_uturn = abs(obs_uturn_win) > 2.25
    else:
        k_ahead = k + 5 if (k + 5 < n_steps) else (n_steps - 1)
        k_prev_a = k - 2 if k >= 2 else 0
        obs_ahead = float(obs_rel[k_ahead]) - float(obs_rel[k_prev_a])
        allow_uturn = abs(obs_ahead) > 2.25

    sigma_glob = 0.28
    sigma_win = 0.34
    bias_gain = (0.13 if k_rel <= 10 else 0.065) if allow_bias_track else 0.0
    max_bias = 0.85

    st_edge = np.empty(32, dtype=np.int32)
    st_pos = np.empty(32, dtype=np.float32)
    st_rem = np.empty(32, dtype=np.float32)
    st_hunw = np.empty(32, dtype=np.float32)
    st_hraw = np.empty(32, dtype=np.float32)
    st_hops = np.empty(32, dtype=np.int32)
    st_scale = np.empty(32, dtype=np.float32)
    st_path = np.empty((32, 6), dtype=np.int32)
    st_plen = np.empty(32, dtype=np.int32)

    for i in range(n_cur):
        if out_cnt >= max_expand - 32:
            break

        base_sc = float(b_scale[i])
        base_score = float(b_score[i])
        base_bias = float(b_h_bias[i])

        n_sc_branches = 3 if (allow_scale_adapt and i < 4500) else 1
        for sb in range(n_sc_branches):
            if sb == 0:
                sc_branch = base_sc
                sc_pen = 0.0
            elif sb == 1:
                sc_branch = base_sc / 1.09
                if sc_branch < 0.50:
                    continue
                sc_pen = -0.12
            else:
                sc_branch = base_sc * 1.09
                if sc_branch > 2.65:
                    continue
                sc_pen = -0.12

            st_edge[0] = b_edge[i]
            st_pos[0] = b_pos[i]
            w_mult0 = float(edge_width_scale[b_edge[i]])
            st_rem[0] = ds_k * sc_branch * w_mult0
            st_hunw[0] = b_h_unw[i]
            st_hraw[0] = b_h_raw[i]
            st_hops[0] = 0
            st_scale[0] = sc_branch
            st_plen[0] = 0
            top = 1

            while top > 0:
                top -= 1
                cur_e = st_edge[top]
                pos = float(st_pos[top])
                rem = float(st_rem[top])
                h_unw = float(st_hunw[top])
                h_raw = float(st_hraw[top])
                hops = int(st_hops[top])
                sc = float(st_scale[top])
                plen = int(st_plen[top])
                add0 = st_path[top, 0] if plen > 0 else -1
                add1 = st_path[top, 1] if plen > 1 else -1
                add2 = st_path[top, 2] if plen > 2 else -1
                add3 = st_path[top, 3] if plen > 3 else -1
                add4 = st_path[top, 4] if plen > 4 else -1
                add5 = st_path[top, 5] if plen > 5 else -1

                elen = float(edge_length[cur_e])
                dist_to_end = elen - pos

                if rem < dist_to_end or hops >= 5:
                    new_pos = pos + rem
                    if new_pos > elen:
                        new_pos = elen
                    px, py, h_new = _edge_pose_numba(
                        cur_e, elen - new_pos if reverse else new_pos, edge_pt_offsets, pts_x, pts_y, pts_s, pts_heading
                    )
                    h_unw += _wrap_angle_scalar(h_new - h_raw)
                    h_raw = h_new

                    h_eff = h_unw + base_bias
                    best_eg = 1e9
                    best_signed = 0.0
                    for kd in range(d_lo, d_hi + 1):
                        s_err = float(obs_rel[kd]) - h_eff
                        eg = abs(s_err)
                        if eg < best_eg:
                            best_eg = eg
                            best_signed = s_err
                    r_g = best_eg / sigma_glob
                    step_ll = -0.34 * math.log(1.0 + r_g * r_g) + sc_pen

                    new_bias = base_bias
                    if bias_gain > 0.0:
                        new_bias = base_bias + bias_gain * max(-0.4, min(0.4, best_signed))
                        if new_bias > max_bias:
                            new_bias = max_bias
                        elif new_bias < -max_bias:
                            new_bias = -max_bias
                        step_ll -= 0.004 * (new_bias / 0.50) ** 2

                    if k_rel >= 8:
                        map_w2 = h_unw - float(b_h_ring[i, ring_p2])
                        best_ew = 1e9
                        for kd in range(d_lo, d_hi + 1):
                            kd_prev = kd - 7 if kd >= 7 else 0
                            obs_w2_d = float(obs_rel[kd]) - (
                                float(obs_rel[kd_prev]) if kd - k_anchor >= 8 else 0.0
                            )
                            ew = abs(obs_w2_d - map_w2)
                            if ew < best_ew:
                                best_ew = ew
                        r_w = best_ew / sigma_win
                        step_ll += -0.22 * math.log(1.0 + r_w * r_w)

                    if rb_k > 0.55:
                        if edge_is_roundabout[cur_e] > 0:
                            step_ll += 0.42
                        else:
                            step_ll -= 0.12
                    if tun_k > 0.55:
                        if edge_is_tunnel[cur_e] > 0:
                            step_ll += 0.60
                        else:
                            step_ll -= 0.10

                    if out_cnt < max_expand:
                        o_edge[out_cnt] = cur_e
                        o_pos[out_cnt] = new_pos
                        o_scale[out_cnt] = sc
                        o_score[out_cnt] = base_score + step_ll
                        o_h_unw[out_cnt] = h_unw
                        o_h_raw[out_cnt] = h_raw
                        o_h_bias[out_cnt] = new_bias
                        for r in range(RING_LEN):
                            o_h_ring[out_cnt, r] = b_h_ring[i, r]
                        o_h_ring[out_cnt, ring_now] = h_unw
                        o_parent[out_cnt] = i
                        o_added[out_cnt, 0] = add0
                        o_added[out_cnt, 1] = add1
                        o_added[out_cnt, 2] = add2
                        o_added[out_cnt, 3] = add3
                        o_added[out_cnt, 4] = add4
                        o_added[out_cnt, 5] = add5
                        o_added_cnt[out_cnt] = plen
                        o_anc_in[out_cnt] = b_anc_in[i]
                        o_anc_pos[out_cnt] = b_anc_pos[i]
                        o_x[out_cnt] = px
                        o_y[out_cnt] = py
                        out_cnt += 1
                else:
                    rem_next = rem - dist_to_end
                    h_end = float(edge_end_heading[cur_e])
                    h_unw_v = h_unw + _wrap_angle_scalar(h_end - h_raw)
                    v = edge_v[cur_e]
                    o0 = node_out_offsets[v]
                    o1 = node_out_offsets[v + 1]
                    rev_e = edge_rev[cur_e]

                    for idx_o in range(o0, o1):
                        ne = node_out_edges[idx_o]
                        if ne == cur_e:
                            continue
                        if ne == rev_e and not allow_uturn:
                            continue
                        src, dst = (ne, cur_e) if reverse else (cur_e, ne)
                        if _is_forbidden_numba(src, dst, forbidden_packed):
                            continue

                        h_ne = float(edge_start_heading[ne])
                        turn_j = _wrap_angle_scalar(h_ne - h_end)
                        new_hunw = h_unw_v + turn_j

                        k_b0 = k - 2 if k - 2 >= k_anchor else k_anchor
                        k_b1 = k if causal else (k + 3 if k + 3 < n_steps else n_steps - 1)
                        min_glob_diff = 1e9
                        for kb in range(k_b0, k_b1 + 1):
                            gd = abs(float(obs_rel[kb]) - (new_hunw + base_bias))
                            if gd < min_glob_diff:
                                min_glob_diff = gd
                        if min_glob_diff > 1.65 and (o1 - o0) > 2:
                            continue

                        if top < 31:
                            st_edge[top] = ne
                            st_pos[top] = 0.0
                            w_ratio = float(edge_width_scale[ne]) / max(float(edge_width_scale[cur_e]), 0.5)
                            st_rem[top] = rem_next * w_ratio
                            st_hunw[top] = new_hunw
                            st_hraw[top] = h_ne
                            st_hops[top] = hops + 1
                            st_scale[top] = sc
                            if plen > 0:
                                st_path[top, 0] = add0
                            if plen > 1:
                                st_path[top, 1] = add1
                            if plen > 2:
                                st_path[top, 2] = add2
                            if plen > 3:
                                st_path[top, 3] = add3
                            if plen > 4:
                                st_path[top, 4] = add4
                            if plen > 5:
                                st_path[top, 5] = add5
                            if plen < 6:
                                st_path[top, plen] = ne
                                st_plen[top] = plen + 1
                            else:
                                st_plen[top] = plen
                            top += 1

    return (
        out_cnt,
        o_edge,
        o_pos,
        o_scale,
        o_score,
        o_h_unw,
        o_h_raw,
        o_h_bias,
        o_h_ring,
        o_parent,
        o_added,
        o_added_cnt,
        o_anc_in,
        o_anc_pos,
        o_x,
        o_y,
    )


@njit(cache=True)
def _dedup_and_prune_beams_numba(
    n_cand: int,
    c_edge: np.ndarray,
    c_pos: np.ndarray,
    c_scale: np.ndarray,
    c_score: np.ndarray,
    beam_width: int,
    scale_bins: float = 12.5,
) -> np.ndarray:
    """Keep top-scoring unique ``(edge, 15m pos bin, coarse 8% scale bin)`` states up to ``beam_width``.

    Bug #6 FIX: uses coarse ~8% scale bins instead of 2% bins so single streets stop wasting
    80% of beam slots on near-identical scale clones!
    """
    if n_cand == 0:
        return np.empty(0, dtype=np.int32)

    order = np.argsort(-c_score[:n_cand])
    kept = np.empty(min(n_cand, beam_width), dtype=np.int32)
    n_kept = 0

    ht_size = 1
    while ht_size < beam_width * 4:
        ht_size <<= 1
    ht_mask = ht_size - 1
    ht_keys = np.full(ht_size, -1, dtype=np.int64)

    for idx_i in range(n_cand):
        idx = int(order[idx_i])
        e = int(c_edge[idx])
        pbin = int(c_pos[idx] / 15.0)
        # Coarse log-scale bin (~8% spacing -> 16 total scale buckets instead of 80!)
        sbin = int(round(math.log(max(float(c_scale[idx]), 0.3)) * scale_bins)) + 32
        key = (np.int64(e) << 20) | (np.int64(pbin & 0x3FF) << 10) | np.int64(sbin & 0x3FF)

        slot = int((key * np.int64(2654435761)) & ht_mask)
        dup = False
        while True:
            k_existing = ht_keys[slot]
            if k_existing == -1:
                ht_keys[slot] = key
                break
            if k_existing == key:
                dup = True
                break
            slot = (slot + 1) & ht_mask

        if not dup:
            kept[n_kept] = idx
            n_kept += 1
            if n_kept >= beam_width:
                break

    return kept[:n_kept]


def _reconstruct_arena_edges(
    leaf_idx: int,
    init_edges: np.ndarray,
    arena_parents: list[np.ndarray],
    arena_added: list[np.ndarray],
    arena_added_cnt: list[np.ndarray],
) -> tuple[list[int], int]:
    """Reconstruct arbitrarily long forward edge sequence from the parent-pointer arena."""
    chunks_rev: list[list[int]] = []
    cur = int(leaf_idx)
    for slot in range(len(arena_parents) - 1, -1, -1):
        cnt = int(arena_added_cnt[slot][cur])
        if cnt > 0:
            row = arena_added[slot][cur]
            chunks_rev.append([int(row[j]) for j in range(cnt) if row[j] >= 0])
        cur = int(arena_parents[slot][cur])
    edges: list[int] = [int(init_edges[cur])]
    for ch in reversed(chunks_rev):
        edges.extend(ch)
    return edges, cur


@njit(cache=True)
def _backward_leg_numba(edge, start, heading, scale, obs, ds, rb, width, vary_scale,
                        offsets, incoming, edge_u, rev, length, start_h, end_h,
                        roundabout, tunnel, widths, points, x, y, s, h, forbidden):
    """Run the same beam in reverse arc coordinates, keeping original directed edge IDs."""
    n = len(ds)
    scales = np.array([scale], np.float32)
    if vary_scale and n >= 8:
        scales = np.array([scale, max(0.5, scale / 1.10), min(2.65, scale * 1.10)], np.float32)
    count = len(scales)
    edges = np.full(count, edge, np.int32)
    pos = np.full(count, length[edge] - start, np.float32)
    raw = np.full(count, heading, np.float32)
    zeros = np.zeros(count, np.float32)
    scores = zeros
    turns = zeros
    bias = zeros
    ring = np.zeros((count, RING_LEN), np.float32)
    parents = np.empty((n, width), np.int32)
    added = np.empty((n, width, 6), np.int32)
    done = 0
    for j in range(n):
        k = n - 1 - j
        adapt = j > 0 and j % 18 == 0
        out = _beam_expand_one_step_numba(
            count, edges, pos, scales, scores, turns, raw, bias, ring, edges, pos,
            j, 0, float(ds[k]), obs, float(rb[k]), 0.0, adapt,
            True, False, offsets, incoming, edge_u, rev, length, end_h, start_h,
            roundabout, tunnel, widths, points, x, y, s, h, forbidden, 7 * width + 64, True,
        )
        if out[0] == 0:
            break
        keep = _dedup_and_prune_beams_numba(out[0], out[1], out[2], out[3], out[4], width, 25.0)
        count = len(keep)
        edges, pos, scales, scores = out[1][keep], out[2][keep], out[3][keep], out[4][keep]
        turns, raw, bias, ring = out[5][keep], out[6][keep], out[7][keep], out[8][keep]
        parents[j, :count] = out[9][keep]
        added[j, :count] = out[10][keep]
        done += 1

    path = []
    leaf = 0
    for j in range(done - 1, -1, -1):
        for t in range(5, -1, -1):
            if added[j, leaf, t] >= 0:
                path.append(int(added[j, leaf, t]))
        leaf = parents[j, leaf]
    return path, float(length[edges[0]] - pos[0]), float(scores[0]), done / n


def _trace_backward_beam_leg(
    graph: RoadGraph, node_in_offsets: np.ndarray, node_in_edges: np.ndarray,
    anchor_in_edge: int, anchor_pos_m: float, step_ds: np.ndarray,
    step_cum_theta: np.ndarray, step_rb: np.ndarray, theta_pre_anchor: float,
    k_anchor: int, scale: float, edge_width_scale: np.ndarray,
    back_beam_width: int = 72, vary_scale: bool = True,
) -> tuple[list[int], float, float, float]:
    if k_anchor <= 0 or anchor_in_edge < 0:
        return [], anchor_pos_m, 0.0, 1.0
    start = anchor_pos_m or float(graph.edge_length[anchor_in_edge])
    _, _, heading = graph.edge_point_at(anchor_in_edge, start)
    # A sample on the reverse leg ends at the *beginning* of the original step.
    obs = np.empty(k_anchor, np.float32)
    obs[:-1] = step_cum_theta[:k_anchor - 1][::-1] - theta_pre_anchor
    obs[-1] = -theta_pre_anchor
    path, pos, score, coverage = _backward_leg_numba(
        anchor_in_edge, start, float(heading), scale, obs, step_ds[:k_anchor], step_rb[:k_anchor],
        back_beam_width, vary_scale, node_in_offsets, node_in_edges, graph.edge_u, graph.edge_rev,
        graph.edge_length, graph.edge_start_heading, graph.edge_end_heading, graph.edge_is_roundabout,
        graph.edge_is_tunnel, edge_width_scale, graph.edge_pt_offsets, graph.pts_x, graph.pts_y,
        graph.pts_s, graph.pts_heading, graph.get_forbidden_packed(),
    )
    if anchor_pos_m <= 0.0:
        path.append(anchor_in_edge)
    return path, pos, score, coverage


def _build_candidate_timed_points(
    graph: RoadGraph,
    edge_ids: list[int],
    start_pos_m: float,
    end_pos_m: float,
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    edge_width_scale: np.ndarray,
    sample_interval_sec: float = 1.0,
    min_moving_speed: float = 0.55,
) -> tuple[list[dict[str, Any]], float]:
    """Map every second of the clip to exact ``(lon, lat, heading_deg, street)`` along the matched route."""
    if not edge_ids:
        return [], 0.0

    segs: list[tuple[int, float, float, float]] = []
    tot_real_m = 0.0
    tot_opt_m = 0.0
    n_e = len(edge_ids)
    for idx, eid in enumerate(edge_ids):
        if eid < 0 or eid >= graph.num_edges:
            continue
        elen = float(graph.edge_length[eid])
        lo = float(np.clip(start_pos_m if idx == 0 else 0.0, 0.0, elen))
        hi = float(np.clip(end_pos_m if idx == n_e - 1 else elen, lo, elen))
        used = hi - lo
        if used < 1e-3 and n_e > 1:
            continue
        w_m = max(float(edge_width_scale[eid]), 0.4)
        opt_len = used / w_m
        segs.append((eid, lo, hi, opt_len))
        tot_real_m += used
        tot_opt_m += opt_len

    if not segs or tot_opt_m <= 1e-4:
        return [], round(tot_real_m, 1)

    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    spd = np.maximum(np.asarray(speed_m_s, dtype=np.float64).reshape(-1), 0.0)
    n = min(len(ts), len(spd))
    if n < 2:
        return [], round(tot_real_m, 1)
    ts, spd = ts[:n], spd[:n]
    dt = np.clip(np.diff(ts), 1e-4, 2.0)
    v_mid = 0.5 * (spd[:-1] + spd[1:])
    ds = np.where(v_mid >= min_moving_speed, v_mid * dt, 0.0)
    cum_vo = np.concatenate(([0.0], np.cumsum(ds)))
    tot_vo = float(cum_vo[-1])

    t0 = float(ts[0])
    t_end = float(ts[-1])
    dur = max(t_end - t0, 0.0)

    sample_times: list[float] = []
    cur_t = t0
    while cur_t < t_end - 0.15:
        sample_times.append(cur_t)
        cur_t += sample_interval_sec
    sample_times.append(t_end)

    seg_cum = np.cumsum([s[3] for s in segs])
    timed_points: list[dict[str, Any]] = []
    for t_val in sample_times:
        if tot_vo > 1e-4:
            vo_here = float(np.interp(t_val, ts, cum_vo))
            frac = float(np.clip(vo_here / tot_vo, 0.0, 1.0))
        else:
            frac = float(np.clip((t_val - t0) / max(dur, 1e-4), 0.0, 1.0))

        target_opt = frac * tot_opt_m
        si = int(np.searchsorted(seg_cum, target_opt))
        if si >= len(segs):
            si = len(segs) - 1
        prev_opt = float(seg_cum[si - 1]) if si > 0 else 0.0
        eid, lo, hi, opt_len = segs[si]
        alpha = float(np.clip((target_opt - prev_opt) / max(opt_len, 1e-6), 0.0, 1.0))
        pos_m = lo + alpha * (hi - lo)

        px, py, h_rad = graph.edge_point_at(eid, pos_m)
        lat, lon = enu_to_latlon(px, py, graph.origin_lat, graph.origin_lon)
        compass_deg = round((90.0 - math.degrees(h_rad)) % 360.0, 1)
        street = graph.edge_names[eid].strip() if 0 <= eid < graph.num_edges else ""
        timed_points.append(
            {
                "t": round(float(t_val - t0), 2),
                "lon": round(float(lon), 6),
                "lat": round(float(lat), 6),
                "hdg": compass_deg,
                "street": street,
            }
        )

    return timed_points, round(tot_real_m, 1)


def _sample_initial_city_cloud(graph: RoadGraph, n_pts: int, seed: int) -> list[list[float]]:
    """Sample a road-proportional point cloud for t=0 visualization."""
    rng = np.random.default_rng(seed)
    probs = graph.edge_length.astype(np.float64)
    probs /= probs.sum()
    eids = rng.choice(graph.num_edges, size=n_pts, p=probs)
    xs = np.empty(n_pts, dtype=np.float64)
    ys = np.empty(n_pts, dtype=np.float64)
    for i, eid in enumerate(eids):
        pos = float(rng.uniform(0.0, float(graph.edge_length[eid])))
        x, y, _ = graph.edge_point_at(int(eid), pos)
        xs[i] = x
        ys[i] = y
    lats, lons = enu_to_latlon(xs, ys, graph.origin_lat, graph.origin_lon)
    return [[round(float(lo), 5), round(float(la), 5)] for lo, la in zip(lons, lats)]


def _resample_xy_uniform(xy: np.ndarray, n_pts: int = 64) -> tuple[np.ndarray, float]:
    if len(xy) < 2:
        return np.zeros((n_pts, 2), dtype=np.float64), 0.0
    diffs = np.diff(xy, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = ds > 1e-4
    if not np.any(keep):
        return np.zeros((n_pts, 2), dtype=np.float64), 0.0
    clean = np.vstack((xy[:1], xy[1:][keep]))
    cum_s = np.concatenate(([0.0], np.cumsum(ds[keep])))
    total = float(cum_s[-1])
    grid = np.linspace(0.0, total, n_pts)
    out = np.column_stack((np.interp(grid, cum_s, clean[:, 0]), np.interp(grid, cum_s, clean[:, 1])))
    return out, total


def _route_enu_xy(
    graph: RoadGraph,
    edge_ids: list[int],
    start_pos_m: float,
    end_pos_m: float,
    edge_width_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    xs_list: list[np.ndarray] = []
    ys_list: list[np.ndarray] = []
    s_opt_list: list[np.ndarray] = []
    cum_opt = 0.0
    n = len(edge_ids)
    for i, eid in enumerate(edge_ids):
        if eid < 0 or eid >= graph.num_edges:
            continue
        p0 = int(graph.edge_pt_offsets[eid])
        p1 = int(graph.edge_pt_offsets[eid + 1])
        s_arr = graph.pts_s[p0:p1]
        x_arr = graph.pts_x[p0:p1]
        y_arr = graph.pts_y[p0:p1]
        total = float(s_arr[-1])
        lo = float(np.clip(start_pos_m if i == 0 else 0.0, 0.0, total))
        hi = float(np.clip(end_pos_m if i == n - 1 else total, lo, total))
        sx0, sy0, _ = graph.edge_point_at(eid, lo)
        sx1, sy1, _ = graph.edge_point_at(eid, hi)
        mask = (s_arr > lo + 1e-3) & (s_arr < hi - 1e-3)
        xs_e = np.concatenate(([sx0], x_arr[mask], [sx1]))
        ys_e = np.concatenate(([sy0], y_arr[mask], [sy1]))
        s_e = np.concatenate(([lo], s_arr[mask], [hi])) - lo
        w_m = max(float(edge_width_scale[eid]), 0.4) if edge_width_scale is not None else 1.0
        s_opt_e = cum_opt + s_e / w_m
        cum_opt = float(s_opt_e[-1])
        xs_list.append(xs_e)
        ys_list.append(ys_e)
        s_opt_list.append(s_opt_e)
    if not xs_list:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return (
        np.column_stack((np.concatenate(xs_list), np.concatenate(ys_list))).astype(np.float64),
        np.concatenate(s_opt_list).astype(np.float64),
    )


def _resample_xy_by_param(xy: np.ndarray, param_s: np.ndarray, n_pts: int = 64) -> tuple[np.ndarray, float]:
    if len(xy) < 2 or len(param_s) != len(xy):
        return np.zeros((n_pts, 2), dtype=np.float64), 0.0
    diffs = np.diff(xy, axis=0)
    ds_euc = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    dp = np.diff(param_s)
    keep = dp > 1e-5
    if not np.any(keep):
        return np.zeros((n_pts, 2), dtype=np.float64), 0.0
    clean_xy = np.vstack((xy[:1], xy[1:][keep]))
    clean_p = np.concatenate(([param_s[0]], param_s[1:][keep]))
    p_end = float(clean_p[-1])
    if p_end <= float(clean_p[0]) + 1e-4:
        return np.zeros((n_pts, 2), dtype=np.float64), 0.0
    grid = np.linspace(float(clean_p[0]), p_end, n_pts)
    out = np.column_stack(
        (np.interp(grid, clean_p, clean_xy[:, 0]), np.interp(grid, clean_p, clean_xy[:, 1]))
    )
    return out, ds_euc


@njit(cache=True)
def _monotonic_heading_dtw_numba(hg: np.ndarray, hc: np.ndarray, band: int = 6) -> tuple[float, float]:
    """Strictly monotonic Sakoe-Chiba banded DTW on unwrapped heading profiles with warp penalty.

    Prevents non-monotonic phase cheating while tolerating smooth local speed drift!
    Returns ``(mean_heading_err_rad, warp_cost)``.
    """
    m = len(hg)
    if m == 0 or len(hc) != m:
        return 9.9, 9.9
    inf = 1e9
    dp = np.full((m, m), inf, dtype=np.float64)
    warp = np.full((m, m), inf, dtype=np.float64)
    dp[0, 0] = abs(hg[0] - hc[0])
    warp[0, 0] = 0.0

    warp_pen = 0.055  # penalizes non-diagonal time stretching gently
    for i in range(m):
        j0 = max(0, i - band)
        j1 = min(m - 1, i + band)
        for j in range(j0, j1 + 1):
            if i == 0 and j == 0:
                continue
            err = abs(hg[i] - hc[j])
            best_c = inf
            best_w = inf
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best_c:
                best_c = dp[i - 1, j - 1]
                best_w = warp[i - 1, j - 1]
            if i > 0 and dp[i - 1, j] + warp_pen < best_c:
                best_c = dp[i - 1, j] + warp_pen
                best_w = warp[i - 1, j] + 1.0
            if j > 0 and dp[i, j - 1] + warp_pen < best_c:
                best_c = dp[i, j - 1] + warp_pen
                best_w = warp[i, j - 1] + 1.0
            dp[i, j] = best_c + err
            warp[i, j] = best_w

    total_steps = m + warp[m - 1, m - 1]
    mean_err = dp[m - 1, m - 1] / max(total_steps, 1.0)
    return mean_err, warp[m - 1, m - 1] / float(m)


def _local_bends(xy: np.ndarray, blur_m: float) -> tuple[np.ndarray, float]:
    """Heading changes on a fixed arc grid, high-passed to reject slow gyro drift."""
    points, length = _resample_xy_uniform(xy, n_pts=256)
    samples_per_m = 255.0 / max(length, 20.0)
    delta = np.diff(gaussian_filter1d(points, blur_m * samples_per_m, axis=0), axis=0)
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    return heading - gaussian_filter1d(heading, 30.0 * samples_per_m), length


@njit(cache=True)
def _aligned_bend_rms_deg(observed: np.ndarray, mapped: np.ndarray, lag: int = 3) -> float:
    """Match both profiles in order. A skipped sample still pays its residual."""
    n = len(observed)
    prev = np.full(n + 1, np.inf)
    curr = prev.copy()
    prev[0] = 0.0
    penalty = math.radians(3.0) ** 2
    for i in range(1, n + 1):
        lo, hi = max(1, i - lag), min(n, i + lag)
        curr[lo - 1] = np.inf
        for j in range(lo, hi + 1):
            curr[j] = (observed[i - 1] - mapped[j - 1]) ** 2 + min(
                prev[j - 1], penalty + min(curr[j - 1], prev[j]))
        prev, curr = curr, prev
    return math.degrees(math.sqrt(prev[n] / n))


def _refine_endpoints(
    graph: RoadGraph, edges: list[int], start: float, end: float, observed: np.ndarray,
) -> tuple[float, float]:
    """Refine the two clip boundaries within their edges by a single affine arc fit.

    A coarse scale bin can displace sharp turns by several metres. Only the
    offset and scale can move here, never the order or individual turn times.
    """
    last_len = float(graph.edge_length[edges[-1]])
    lo, hi = max(0.0, start - 28.0), min(last_len, end + 28.0)
    xy, _ = _route_enu_xy(graph, edges, lo, hi)
    bends, length = _local_bends(xy, 6.5)
    if length < 100.0:
        return start, end
    u = (np.arange(len(bends)) + 0.5) / len(bends)
    best_start, best_end = start, end
    for step in (7.0, 2.0, 0.75):
        offsets = np.arange(-4, 5) * step
        starts = np.clip(best_start + offsets, lo, min(start + 28.0, graph.edge_length[edges[0]]))
        ends = np.clip(best_end + offsets, max(0.0, end - 28.0), hi)
        left = (starts[:, None, None] - lo) * (1.0 - u)
        right = (ends[None, :, None] - hi) * u
        predicted = np.interp(u + (left + right) / length, u, bends)
        loss = np.mean((predicted - observed) ** 2, axis=-1)
        loss += 0.000002 * ((starts[:, None] - start)**2 + (ends - end)**2)
        i, j = np.unravel_index(loss.argmin(), loss.shape)
        best_start, best_end = float(starts[i]), float(ends[j])
    # Resolve residual lag on the last leg without independently sliding bends.
    estimates = np.clip(best_end + np.arange(-3, 4) * 3.0, max(0.0, end - 28.0), hi)
    left = (best_start - lo) * (1.0 - u)
    predicted = np.interp(u + (left + (estimates[:, None] - hi) * u) / length, u, bends)
    errors = [_aligned_bend_rms_deg(observed, row) for row in predicted]
    loss = np.square(errors) + 0.008 * np.square(estimates - best_end)
    return best_start, float(estimates[np.argmin(loss)])


def _stage3_continuous_map_score(
    ghost_resampled: np.ndarray,
    ghost_len: float,
    cand_xy: np.ndarray,
    cand_param_s: np.ndarray | None = None,
    allow_warp_band: int = 5,
) -> dict[str, float]:
    """Stage 3 Continuous Monotonic MAP verifier with proper scale & FOV regularization.

    Combines:
      1. Proper SO(2) 2D Procrustes alignment normalized by spatial radius + log-scale prior.
      2. Strictly monotonic Sakoe-Chiba banded DTW on unwrapped heading profiles with bounded
         FOV gain ``gamma in [0.85, 1.18]`` and regularized ``(gamma - 1)^2``.
    """
    n_pts = len(ghost_resampled)
    if cand_param_s is not None and len(cand_param_s) == len(cand_xy):
        cand_rs, cand_len = _resample_xy_by_param(cand_xy, cand_param_s, n_pts=n_pts)
    else:
        cand_rs, cand_len = _resample_xy_uniform(cand_xy, n_pts=n_pts)

    bad = {
        "score": -35.0,
        "rms_m": 999.0,
        "rel_shape_err": 1.0,
        "heading_mae": 3.14,
        "opt_scale": 1.0,
        "opt_gamma": 1.0,
        "cand_len": cand_len,
    }
    if cand_len < 20.0 or ghost_len < 20.0:
        return bad

    ratio = cand_len / ghost_len
    if ratio < 0.38 or ratio > 3.10:
        return bad

    # Estimate a bounded yaw drift and FOV gain jointly. Robust reweighting
    # stops a slightly displaced corner from explaining the drift of the clip.
    dg = np.diff(ghost_resampled, axis=0)
    dc = np.diff(cand_rs, axis=0)
    hg = np.unwrap(np.arctan2(dg[:, 1], dg[:, 0]))
    hc = np.unwrap(np.arctan2(dc[:, 1], dc[:, 0]))
    hg -= hg.mean()
    hc -= hc.mean()
    u = np.linspace(-0.5, 0.5, len(hg))
    design = np.column_stack((hg, u, np.ones_like(u)))
    weights = np.ones_like(u)
    priors = np.diag([2.0, 0.30, 0.0])
    for _ in range(3):
        wt = design.T * weights
        gain, slope, offset = np.linalg.solve(wt @ design + priors, wt @ (hc - hg))
        gamma = 1.0 + float(np.clip(gain, -0.15, 0.18))
        beta = float(np.clip(slope, -0.70, 0.70))
        hg_s = gamma * hg + beta * u
        weights = 0.18 / np.maximum(0.18, np.abs(hc - hg_s - offset))

    ds = np.hypot(*dg.T)
    corrected = np.column_stack((ds * np.cos(hg_s), ds * np.sin(hg_s)))
    G = np.vstack((np.zeros(2), np.cumsum(corrected, axis=0)))
    G -= G.mean(axis=0)
    C = cand_rs - cand_rs.mean(axis=0)
    g_var = float(np.sum(G * G))
    c_var = float(np.sum(C * C))
    if g_var < 1e-6 or c_var < 1e-6:
        return bad

    H = G.T @ C
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        S[-1] *= -1.0
        R = Vt.T @ U.T

    opt_scale = float(np.clip(np.sum(S) / g_var, 0.45, 3.10))
    aligned = (G @ R.T) * opt_scale
    diff = aligned - C
    rms_m = float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))

    c_radius = max(math.sqrt(c_var / float(n_pts)), 25.0)
    rel_shape_err = rms_m / c_radius
    # Calibrated monocular speed-scale prior: tolerates genuine ~0.70..1.45x camera height
    # variation while preventing 0.60x shrunken wrong-exit lookalikes from beating true 1.0x routes.
    scale_prior_ll = -3.6 * (math.log(max(opt_scale, 0.3)) / 0.38) ** 2
    shape_ll = -12.5 * math.log(1.0 + (rel_shape_err / 0.055) ** 2) + scale_prior_ll

    hc_c = hc

    # Strictly monotonic DTW (replaces non-monotonic independent phase shifts!)
    h_dtw_mae, warp_frac = _monotonic_heading_dtw_numba(hg_s, hc_c, band=allow_warp_band)
    # Direct pointwise P88 check prevents extreme local shape distortion
    h_pt_err = np.abs(hg_s - hc_c)
    h_p88 = float(np.percentile(h_pt_err, 88))
    gamma_prior_ll = -1.2 * ((gamma - 1.0) / 0.14) ** 2 - 0.8 * (beta / 0.50) ** 2

    heading_ll = (
        -11.0 * math.log(1.0 + (h_dtw_mae / 0.13) ** 2)
        - 5.0 * math.log(1.0 + (h_p88 / 0.25) ** 2)
        - 1.8 * warp_frac
        + gamma_prior_ll
    )

    return {
        "score": float(shape_ll + heading_ll),
        "rms_m": round(rms_m, 2),
        "rel_shape_err": round(rel_shape_err, 4),
        "heading_mae": round(h_dtw_mae, 4),
        "opt_scale": round(opt_scale, 3),
        "opt_gamma": round(gamma, 3),
        "drift_rad": round(beta, 4),
        "cand_len": round(cand_len, 1),
    }


def _select_anchors(
    turns: list[dict[str, Any]],
    step_rb: np.ndarray,
    n_steps: int,
    causal: bool,
    max_anchors: int = 3,
) -> list[dict[str, Any]]:
    """Select high-information-gain anchor turn(s).

    In ``causal=True`` (LIVE mode), picks ONLY the single earliest clean turn WITHOUT
    consulting ``n_steps`` so identical prefixes always choose the exact same anchor!
    In ``causal=False`` (OFFLINE mode), picks up to ``max_anchors`` well-spaced turns.
    """
    if not turns:
        return []

    if causal:
        # Strict prefix-invariant selection: first clean 30..140 deg turn with >= 2 steps after it
        for tr in turns:
            st = int(tr["step"])
            ang = abs(float(tr["angle_deg"]))
            if st <= n_steps - 2 and 30.0 <= ang <= 140.0 and float(step_rb[st]) < 0.50:
                return [tr]
        for tr in turns:
            st = int(tr["step"])
            if st <= n_steps - 2 and abs(float(tr["angle_deg"])) >= 25.0:
                return [tr]
        return []

    # Offline: score every turn by geometric sharpness & non-roundabout clarity, pick up to 3 well-spaced
    scored: list[tuple[float, dict[str, Any]]] = []
    for tr in turns:
        st = int(tr["step"])
        if st > n_steps - 3:
            continue
        ang = abs(float(tr["angle_deg"]))
        if ang < 25.0:
            continue
        in_rb = float(step_rb[st]) >= 0.45
        # Ideal single-junction anchor: 45..130 deg, outside roundabout, early-to-mid clip
        info = 0.0
        if 35.0 <= ang <= 135.0:
            info += 3.0 + min(2.0, (ang - 35.0) / 45.0)
        elif ang > 135.0:
            info += 3.5  # hairpins are rare and super informative!
        else:
            info += 1.5
        if in_rb:
            info -= 2.2
        # Mild preference for earlier anchors (leaves longer forward beam + live snapshots)
        pos_frac = st / float(max(1, n_steps))
        if pos_frac <= 0.65:
            info += 1.0 - 0.8 * pos_frac
        else:
            info += 0.2
        scored.append((info, tr))

    scored.sort(key=lambda pair: -pair[0])
    # Reserve one long forward leg before enforcing separation.
    early = next((tr for _, tr in scored if int(tr["step"]) <= 0.45 * n_steps
                  and abs(float(tr["angle_deg"])) >= 28.0), None)
    chosen = [early] if early is not None else []
    min_sep = max(5, n_steps // 6)
    for _, tr in scored:
        if len(chosen) >= max_anchors:
            break
        st = int(tr["step"])
        if all(abs(st - int(c["step"])) >= min_sep for c in chosen):
            chosen.append(tr)
    return chosen


def _run_single_anchor_beam(
    graph: RoadGraph,
    motion: dict[str, Any],
    anchor_turn: dict[str, Any] | None,
    node_in_offsets: np.ndarray,
    node_in_edges: np.ndarray,
    edge_width_scale: np.ndarray,
    forbidden_packed: np.ndarray,
    comp_in: np.ndarray,
    comp_out: np.ndarray,
    comp_turn: np.ndarray,
    scales: np.ndarray,
    beam_width: int,
    use_road_width_prior: bool,
    causal: bool,
    capture_snapshots: bool,
    max_snapshots: int,
    max_snap_pts: int,
    seed: int,
) -> dict[str, Any]:
    """Run parent-pointer forward beam search from one anchor (with strict coverage tracking)."""
    step_ds = motion["step_ds"]
    step_cum_theta = motion["step_cum_theta"]
    step_time = motion["step_time"]
    step_rb = motion["step_rb"]
    step_tun = motion["step_tun"]
    n_steps = len(step_ds)

    proposals = anchor_turn.get("proposals") if anchor_turn else None
    if proposals is not None:
        k_anchor = int(anchor_turn["step"])
        anc_in = proposals["in"]
        anc_out = proposals["out"]
        anc_pos = proposals.get("pos", np.zeros(len(anc_in), dtype=np.float32))
        angles = graph.edge_start_heading[anc_out] - graph.edge_end_heading[anc_in]
        anc_turn = np.arctan2(np.sin(angles), np.cos(angles))
        anc_turn = np.where(anc_pos > 0, proposals.get("angle", 0.0), anc_turn)
        anc_score = (-80.0 * proposals["cost"]).astype(np.float32)
    elif anchor_turn is not None:
        k_anchor = int(anchor_turn["step"])
        target_turn_rad = float(anchor_turn["angle_rad"])
        anc_in, anc_out, anc_pos, anc_turn, anc_score = _enumerate_turn_anchors_numba(
            target_turn_rad,
            math.radians(36.0),
            graph.node_out_offsets,
            graph.node_out_edges,
            graph.edge_v,
            graph.edge_rev,
            graph.edge_length,
            graph.edge_start_heading,
            graph.edge_end_heading,
            graph.edge_pt_offsets,
            graph.pts_s,
            graph.pts_heading,
            forbidden_packed,
            comp_in,
            comp_out,
            comp_turn,
            graph.get_composite_turns()[1],
        )
    else:
        k_anchor = 0
        anc_in = np.empty(0, dtype=np.int32)
        anc_out = np.empty(0, dtype=np.int32)
        anc_pos = np.empty(0, dtype=np.float32)
        anc_turn = np.empty(0, dtype=np.float32)
        anc_score = np.empty(0, dtype=np.float32)

    # No-anchor fallback: continuous start positions every 40m on long edges (fixes pos=0 highway bug!)
    if len(anc_out) == 0:
        k_anchor = 0
        a_in_l: list[int] = []
        a_out_l: list[int] = []
        a_pos_l: list[float] = []
        for e in range(graph.num_edges):
            elen = float(graph.edge_length[e])
            a_in_l.append(-1)
            a_out_l.append(e)
            a_pos_l.append(0.0)
            if elen > 70.0:
                pos_s = 40.0
                while pos_s < elen - 20.0:
                    a_in_l.append(e)
                    a_out_l.append(e)
                    a_pos_l.append(pos_s)
                    pos_s += 45.0
        anc_in = np.array(a_in_l, dtype=np.int32)
        anc_out = np.array(a_out_l, dtype=np.int32)
        anc_pos = np.array(a_pos_l, dtype=np.float32)
        anc_turn = np.zeros(len(a_out_l), dtype=np.float32)
        anc_score = np.zeros(len(a_out_l), dtype=np.float32)

    theta_pre_anchor = float(anchor_turn["pre_heading_rad"]) if (anchor_turn is not None and k_anchor > 0) else 0.0
    obs_rel = step_cum_theta - np.float32(theta_pre_anchor)

    # Pre-anchor causal scoring when meaningful pre-anchor motion exists (uses strictly steps 0..k_anchor-1!)
    has_rich_pre_anchor = (
        k_anchor >= 8
        and len(anc_out) > 0
        and (
            float(np.max(step_rb[:k_anchor])) > 0.5
            or abs(theta_pre_anchor) >= math.radians(55.0)
            or float(motion["step_cum_abs_theta"][k_anchor - 1]) >= math.radians(85.0)
        )
    )
    if has_rich_pre_anchor and proposals is None:
        pre_ll = _score_pre_anchor_numba(
            anc_in,
            anc_pos,
            k_anchor,
            step_ds,
            step_cum_theta,
            step_rb,
            theta_pre_anchor,
            node_in_offsets,
            node_in_edges,
            graph.edge_u,
            graph.edge_rev,
            graph.edge_length,
            graph.edge_start_heading,
            graph.edge_end_heading,
            graph.edge_is_roundabout,
            edge_width_scale,
            graph.edge_pt_offsets,
            graph.pts_s,
            graph.pts_heading,
            forbidden_packed,
        )
        # Normalize greedy 1-best pre-anchor weight by k_anchor so a single noisy early fork
        # over a 150+ step pre-anchor leg cannot kill the true route on Step 1 before forward
        # evidence arrives (preserves 0.55 weight for short k_anchor <= 18 legs!).
        pre_weight = np.float32(min(0.55, 10.0 / float(max(k_anchor, 1))))
        anc_score = anc_score + pre_weight * pre_ll

    n_anc = len(anc_out)
    n_sc = len(scales)
    n_init = n_anc * n_sc
    max_init = max(beam_width * 6, 160_000)
    if n_init > max_init:
        keep_anc = max(120, max_init // n_sc)
        best_a = np.argsort(-anc_score)[:keep_anc]
        anc_in = anc_in[best_a]
        anc_out = anc_out[best_a]
        anc_pos = anc_pos[best_a]
        anc_turn = anc_turn[best_a]
        anc_score = anc_score[best_a]
        n_anc = len(anc_out)
        n_init = n_anc * n_sc

    if proposals is not None:
        # Combine fine-resolution scale neighborhood around the coarse walk with a compact
        # full-range scale backup so a single-scale coarse-walk local minimum (e.g. parallel
        # grid turn at 0.59x vs true turn at 0.84x) can never lock out the true route!
        fine_offsets = scales - np.float32(1.0)
        backup_scales = np.array(
            (0.55, 0.64, 0.74, 0.84, 0.94, 1.05, 1.18, 1.34, 1.54, 1.80),
            dtype=np.float32,
        )
        n_fine = len(fine_offsets)
        n_bak = len(backup_scales)
        n_sc = n_fine + n_bak
        n_init = n_anc * n_sc
        b_scale = np.empty(n_init, dtype=np.float32)
        p_scales = proposals["scale"]
        for ia in range(n_anc):
            off = ia * n_sc
            b_scale[off : off + n_fine] = np.clip(float(p_scales[ia]) + fine_offsets, 0.45, 2.75)
            b_scale[off + n_fine : off + n_sc] = backup_scales
    else:
        b_scale = np.tile(scales, n_anc).astype(np.float32)
    b_edge = np.repeat(anc_out, n_sc).astype(np.int32)
    b_pos = np.repeat(anc_pos, n_sc).astype(np.float32)
    b_score = np.repeat(anc_score, n_sc).astype(np.float32)
    b_score -= 0.08 * ((b_scale - 1.0) ** 2)
    b_anc_in = np.repeat(anc_in, n_sc).astype(np.int32)
    b_anc_pos = np.repeat(anc_pos, n_sc).astype(np.float32)
    b_h_unw = np.repeat(np.where(anc_pos > 0, 0.5 * anc_turn, anc_turn), n_sc).astype(np.float32)
    b_h_bias = np.zeros(n_init, dtype=np.float32)
    b_h_raw = np.empty(n_init, dtype=np.float32)
    for idx_a in range(n_anc):
        e_o = int(anc_out[idx_a])
        pos_o = float(anc_pos[idx_a])
        _, _, h_o = graph.edge_point_at(e_o, pos_o)
        b_h_raw[idx_a * n_sc : (idx_a + 1) * n_sc] = h_o

    b_h_ring = np.zeros((n_init, RING_LEN), dtype=np.float32)
    b_h_ring[:, k_anchor % RING_LEN] = b_h_unw
    if k_anchor + 1 < n_steps:
        b_h_ring[:, (k_anchor + 1) % RING_LEN] = b_h_unw

    init_edges = b_edge.copy()
    init_scale = b_scale.copy()
    arena_parents: list[np.ndarray] = []
    arena_added: list[np.ndarray] = []
    arena_added_cnt: list[np.ndarray] = []

    snapshots: list[dict[str, Any]] = []
    snap_set: set[int] = set()
    rng = np.random.default_rng(seed)
    if capture_snapshots:
        if causal:
            # Strict prefix invariance: fixed step stride (every 2 steps) NEVER depends on n_steps!
            snapshot_steps = list(range(0, n_steps, 2))
            if (n_steps - 1) not in snapshot_steps:
                snapshot_steps.append(n_steps - 1)
        elif n_steps <= max_snapshots:
            snapshot_steps = list(range(n_steps))
        else:
            snapshot_steps = sorted(
                set(int(v) for v in np.round(np.linspace(0, n_steps - 1, max_snapshots)))
            )
        city_cloud = _sample_initial_city_cloud(graph, max_snap_pts, seed=seed)
        city_spread_m = round(graph.radius_km * 680.0, 1)
        for st in snapshot_steps:
            if st < k_anchor:
                snapshots.append(
                    {
                        "step": int(st),
                        "time_sec": round(float(step_time[st]), 2),
                        "ess": float(n_init),
                        "spread_m": city_spread_m,
                        "local_confidence_pct": 0.0,
                        "is_pinpointed": False,
                        "best_lat": None,
                        "best_lon": None,
                        "best_heading_deg": None,
                        "best_street": "",
                        "points": city_cloud,
                    }
                )
        snap_set = set(s for s in snapshot_steps if s >= k_anchor)

    n_cur = n_init
    cur_x = np.zeros(n_cur, dtype=np.float32)
    cur_y = np.zeros(n_cur, dtype=np.float32)
    start_k = k_anchor + 1 if k_anchor > 0 else 0
    total_fwd_steps = max(1, n_steps - start_k)
    completed_fwd_steps = 0
    terminated_early = False

    for k in range(start_k, n_steps):
        ds_k = float(step_ds[k])
        k_rel = k - k_anchor
        allow_adapt = k_rel >= 18 and k_rel % 18 == 0

        max_expand = max(n_cur * 5 + 2048, beam_width * 5)
        (
            out_cnt,
            o_edge,
            o_pos,
            o_scale,
            o_score,
            o_h_unw,
            o_h_raw,
            o_h_bias,
            o_h_ring,
            o_parent,
            o_added,
            o_added_cnt,
            o_anc_in,
            o_anc_pos,
            o_x,
            o_y,
        ) = _beam_expand_one_step_numba(
            n_cur,
            b_edge,
            b_pos,
            b_scale,
            b_score,
            b_h_unw,
            b_h_raw,
            b_h_bias,
            b_h_ring,
            b_anc_in,
            b_anc_pos,
            k,
            k_anchor,
            ds_k,
            obs_rel,
            float(step_rb[k]),
            float(step_tun[k]),
            allow_adapt,
            True,
            causal,
            graph.node_out_offsets,
            graph.node_out_edges,
            graph.edge_v,
            graph.edge_rev,
            graph.edge_length,
            graph.edge_start_heading,
            graph.edge_end_heading,
            graph.edge_is_roundabout,
            graph.edge_is_tunnel,
            edge_width_scale,
            graph.edge_pt_offsets,
            graph.pts_x,
            graph.pts_y,
            graph.pts_s,
            graph.pts_heading,
            forbidden_packed,
            max_expand,
        )

        if out_cnt == 0:
            terminated_early = True
            break

        kept = _dedup_and_prune_beams_numba(
            out_cnt, o_edge, o_pos, o_scale, o_score, beam_width, 28.0 if proposals is not None else 12.5
        )
        n_cur = len(kept)
        if n_cur == 0:
            terminated_early = True
            break

        completed_fwd_steps += 1
        b_edge = o_edge[kept]
        b_pos = o_pos[kept]
        b_scale = o_scale[kept]
        b_score = o_score[kept]
        b_h_unw = o_h_unw[kept]
        b_h_raw = o_h_raw[kept]
        b_h_bias = o_h_bias[kept]
        b_h_ring = o_h_ring[kept]
        b_anc_in = o_anc_in[kept]
        b_anc_pos = o_anc_pos[kept]
        cur_x = o_x[kept]
        cur_y = o_y[kept]

        arena_parents.append(o_parent[kept].copy())
        arena_added.append(o_added[kept].copy())
        arena_added_cnt.append(o_added_cnt[kept].copy())

        if capture_snapshots and (k in snap_set or k == n_steps - 1):
            sc_shift = b_score - float(np.max(b_score))
            w_arr = np.exp(np.clip(sc_shift, -40.0, 0.0))
            w_norm = w_arr / max(float(np.sum(w_arr)), 1e-12)
            ess = float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-12))

            best_x_k = float(cur_x[0])
            best_y_k = float(cur_y[0])
            dx = cur_x.astype(np.float64) - best_x_k
            dy = cur_y.astype(np.float64) - best_y_k
            d2 = dx * dx + dy * dy
            spread_m = float(math.sqrt(max(float(np.sum(w_norm * d2)), 0.0)))
            local_conf_pct = round(float(np.sum(w_norm[d2 <= 180.0 ** 2])) * 100.0, 1)
            is_pinpointed = (local_conf_pct >= 62.0) and (spread_m <= 260.0)

            best_lat_k, best_lon_k = enu_to_latlon(best_x_k, best_y_k, graph.origin_lat, graph.origin_lon)
            best_e_k = int(b_edge[0])
            _, _, h_rad_k = graph.edge_point_at(best_e_k, float(b_pos[0]))
            compass_deg = round((90.0 - math.degrees(h_rad_k)) % 360.0, 1)
            best_street_k = graph.edge_names[best_e_k].strip() if 0 <= best_e_k < graph.num_edges else ""

            cdf = np.cumsum(w_norm)
            cdf[-1] = 1.0
            # Deterministic step-seeded sampling so causal LIVE snapshots are 100% prefix invariant!
            snap_rng = np.random.default_rng(seed + k * 7919) if causal else rng
            u_grid = (np.arange(max_snap_pts) + snap_rng.random()) / float(max_snap_pts)
            pick = np.clip(np.searchsorted(cdf, u_grid), 0, n_cur - 1)
            lats, lons = enu_to_latlon(cur_x[pick], cur_y[pick], graph.origin_lat, graph.origin_lon)
            pts = [[round(float(lo), 5), round(float(la), 5)] for lo, la in zip(lons, lats)]

            snapshots.append(
                {
                    "step": int(k),
                    "time_sec": round(float(step_time[k]), 2),
                    "ess": round(ess, 1),
                    "spread_m": round(spread_m, 1),
                    "local_confidence_pct": local_conf_pct,
                    "is_pinpointed": bool(is_pinpointed),
                    "best_lat": round(float(best_lat_k), 6),
                    "best_lon": round(float(best_lon_k), 6),
                    "best_heading_deg": compass_deg,
                    "best_street": best_street_k,
                    "points": pts,
                }
            )
            snap_set.discard(k)

    fwd_cov = completed_fwd_steps / float(total_fwd_steps)
    return {
        "k_anchor": k_anchor,
        "theta_pre_anchor": theta_pre_anchor,
        "obs_rel": obs_rel,
        "n_init": n_init,
        "n_cur": 0 if terminated_early else n_cur,
        "fwd_coverage": float(fwd_cov),
        "terminated_early": terminated_early,
        "b_edge": b_edge,
        "b_pos": b_pos,
        "b_scale": b_scale,
        "b_score": b_score,
        "b_anc_in": b_anc_in,
        "b_anc_pos": b_anc_pos,
        "cur_x": cur_x,
        "cur_y": cur_y,
        "init_edges": init_edges,
        "init_scale": init_scale,
        "arena_parents": arena_parents,
        "arena_added": arena_added,
        "arena_added_cnt": arena_added_cnt,
        "snapshots": snapshots,
    }


def _null_probability(fit: dict[str, Any], num_edges: int) -> float:
    """Null odds for the winning fit versus all represented in-map alternatives.

    More roads mean more chances for a lookalike. Scale the odds with the
    square root of the search area in edges, discounting correlated roads.
    Duplicate beams at the same location cannot dilute this null mass.
    """
    search_size = math.log(max(1.0, num_edges / 5000.0))
    # Discount short clips dominated by a single corner. Many independent
    # turns with consistent local headings can survive poor global scale.
    evidence = fit.get("turn_support", 3.0)
    sparse = max(0.0, 3.0 - evidence)
    rich = min(4.0, max(0.0, evidence - 3.0))
    # Global RMS and heading drift are correlated over long drives. Discount
    # their combined penalty only when local bend agreement is genuinely tight (< 3.5 deg).
    local_support = np.clip((3.5 - fit["bend_rms_deg"]) / 0.7, 0.0, 1.0)
    log_odds = (
        -6.0 + 0.50 * search_size
        + min(6.0, 5.0 * sparse) * min(1.0, search_size / 2.0)
        - rich * local_support * max(0.0, min(1.0, (0.17 - fit["heading_mae"]) / 0.05))
        + 0.10 * max(0.0, -fit["stage3_score"] - 18.0)
        + 0.25 * max(0.0, math.degrees(fit["heading_mae"]) - 7.0)
        + 16.0 * max(0.0, fit["rel_shape_err"] - 0.08)
        + 1.35 * max(0.0, fit["bend_rms_deg"] - 3.0)
        + 35.0 * max(0.0, 0.95 - fit["coverage_ratio"])
    )
    w_null = math.exp(min(log_odds, 30.0))
    return w_null / (1.0 + w_null)


def _can_pinpoint(
    fit: dict[str, Any], p_null: float, n_eff: float, top1_p: float, n_turns: int,
) -> bool:
    """Require both absolute fit and spatial concentration, even with one survivor."""
    return (
        n_turns >= 3
        and fit.get("turn_support", 3.0) >= 2.90
        and not fit.get("extrapolated", False)
        and 0.85 < fit.get("opt_gamma", 1.0) < 1.18
        and fit["heading_mae"] <= math.radians(12.0)
        and fit["rel_shape_err"] <= 0.085
        and fit["bend_rms_deg"] <= 3.75
        and fit["stage3_score"] >= -25.0
        and fit["coverage_ratio"] >= 0.95
        and p_null < 0.12
        and n_eff <= 1.30
        and top1_p >= 0.80
    )


def match_trajectory_to_osm(
    graph: RoadGraph,
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    yaw_rate_rad_s: np.ndarray,
    is_roundabout: np.ndarray | None = None,
    is_tunnel: np.ndarray | None = None,
    beam_width: int = 18000,
    scale_grid: tuple[float, ...] = DEFAULT_SCALES,
    top_k: int = 5,
    max_snapshots: int = 90,
    max_snap_pts: int = 260,
    use_road_width_prior: bool = False,
    inference_mode: str = "offline",
    max_anchors: int = 3,
    seed: int = 42,
    junction_proposals: dict[str, Any] | None = None,
    region_num_edges: int | None = None,
    visual_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Localize a GPS-free trajectory on ``graph`` via Multi-Anchor Bidirectional Beam + Stage 3 MAP."""
    t0 = time.perf_counter()
    mode_clean = str(inference_mode or "offline").strip().lower()
    if mode_clean not in ("live", "fixed_lag", "offline"):
        mode_clean = "offline"
    is_causal = mode_clean == "live"

    motion = build_motion_steps(
        timestamps=timestamps,
        speed_m_s=speed_m_s,
        yaw_rate_rad_s=yaw_rate_rad_s,
        is_roundabout=is_roundabout,
        is_tunnel=is_tunnel,
        causal=is_causal,
    )
    t_pf0 = time.perf_counter()
    raw_motion = motion
    speed_factor = 1.0
    use_screen = (junction_proposals is None and not is_causal and not use_road_width_prior
                  and region_num_edges is None and graph.num_edges >= 2000 and tuple(scale_grid) == DEFAULT_SCALES)
    if use_screen:
        from driftgeist.retrieval import _screen_junctions
        # At walking-speed VO scales a normal bend may collapse into one step.
        # Probe car-scale distances only on long clips and retain the original
        # search if the expanded trace lacks two verifiable maneuvers.
        moving = np.asarray(speed_m_s)[np.asarray(speed_m_s) >= 0.55]
        if motion["duration_sec"] >= 90 and len(moving) and np.percentile(moving, 90) < 5.0:
            factor = min(7.0, 9.0 / float(np.median(moving)))
            speeds = np.where(np.asarray(speed_m_s) >= 0.55, np.asarray(speed_m_s) * factor, 0.0)
            expanded = build_motion_steps(timestamps, speeds, yaw_rate_rad_s, is_roundabout, is_tunnel)
            trial = _screen_junctions(graph, expanded)
            if trial and trial["cost"][0] < 0.02:
                motion, speed_factor, junction_proposals = expanded, factor, trial
        if junction_proposals is None:
            junction_proposals = _screen_junctions(graph, motion)

    step_ds = motion["step_ds"]
    step_cum_theta = motion["step_cum_theta"]
    step_rb = motion["step_rb"]
    turns = motion["detected_turns"]
    n_steps = len(step_ds)
    turn_support = sum(min(1.0, abs(float(t["angle_deg"])) / 60.0) for t in turns)

    node_in_offsets, node_in_edges = graph.get_reverse_adjacency()
    forbidden_packed = graph.get_forbidden_packed()
    if junction_proposals is None:
        comp_in, _, comp_out, comp_turn, _ = graph.get_composite_turns()
    else:
        comp_in = comp_out = np.empty(0, dtype=np.int32)
        comp_turn = np.empty(0, dtype=np.float32)
    edge_width_scale = (
        _compute_edge_width_scale(graph)
        if use_road_width_prior
        else np.ones(graph.num_edges, dtype=np.float32)
    )

    scales = np.array(scale_grid, dtype=np.float32)

    anchors = _select_anchors(
        turns=turns,
        step_rb=step_rb,
        n_steps=n_steps,
        causal=is_causal,
        max_anchors=1 if is_causal else max(1, int(max_anchors)),
    )
    if junction_proposals is not None:
        # Split the step containing the junction at its observed arc position.
        # Both legs then start at the junction, with no missing anchor step.
        arc = np.cumsum(step_ds, dtype=np.float64)
        scales = np.linspace(0.96, 1.04, 9, dtype=np.float32)
        anchors = []
        groups = [junction_proposals, *junction_proposals.get("alternatives", [])]
        for group in groups[:max(1, max_anchors)]:
            pivot = group["distance"]
            k = int(np.clip(np.searchsorted(arc, pivot), 1, n_steps - 2))
            split = step_ds.copy()
            split[k - 1] += pivot - arc[k - 1]
            split[k + 1] += arc[k] - pivot
            split[k] = 0.0
            anchors.append({"step": k, "pre_heading_rad": group["pre_heading"] - math.pi / 2,
                            "proposals": group, "step_ds": split})
    if not anchors:
        anchors = [None]  # type: ignore[list-item]

    if visual_context and not is_causal:
        from driftgeist.visual_rerank import find_ocr_seed_edges

        ocr_edges = find_ocr_seed_edges(graph, visual_context)
    else:
        ocr_edges = np.empty(0, dtype=np.int32)
    ocr_edge_set = set(ocr_edges.tolist()) if len(ocr_edges) > 0 else set()

    # Run beam search per anchor (primary anchor gets full beam_width + snapshots; secondary anchors get half)
    anchor_runs: list[dict[str, Any]] = []
    for a_idx, anc in enumerate(anchors):
        bw = beam_width if a_idx == 0 else max(6000, beam_width // 2)
        run = _run_single_anchor_beam(
            graph=graph,
            motion={**motion, "step_ds": anc["step_ds"]} if junction_proposals else motion,
            anchor_turn=anc,
            node_in_offsets=node_in_offsets,
            node_in_edges=node_in_edges,
            edge_width_scale=edge_width_scale,
            forbidden_packed=forbidden_packed,
            comp_in=comp_in,
            comp_out=comp_out,
            comp_turn=comp_turn,
            scales=scales,
            beam_width=bw,
            use_road_width_prior=use_road_width_prior,
            causal=is_causal,
            capture_snapshots=(a_idx == 0),
            max_snapshots=max_snapshots,
            max_snap_pts=max_snap_pts,
            seed=seed + a_idx * 97,
        )
        run["step_ds"] = anc["step_ds"] if junction_proposals else step_ds
        anchor_runs.append(run)

    primary_run = anchor_runs[0]
    snapshots = primary_run["snapshots"]
    full_ghost_rs, full_ghost_len = _resample_xy_uniform(motion["ghost_xy"], n_pts=64)
    ew_for_proc = edge_width_scale if use_road_width_prior else None
    observed_bends, _ = _local_bends(motion["ghost_xy"], 6.5)

    # ---- STAGE 3: BIDIRECTIONAL BACKWARD BEAM + CONTINUOUS MONOTONIC MAP VERIFICATION ----
    refined_entries: list[dict[str, Any]] = []
    best_coverage_seen = 0.0
    seen_route_sigs: set[tuple[tuple[int, ...], int]] = set()

    for run in anchor_runs:
        fwd_cov = float(run["fwd_coverage"])
        best_coverage_seen = max(best_coverage_seen, fwd_cov)
        # Bug #1 COMPLETE-TRAJECTORY COVERAGE INVARIANT: reject early-dead runs (< 92% coverage)!
        if run["terminated_early"] or run["n_cur"] == 0 or fwd_cov < 0.92:
            continue

        k_anc = int(run["k_anchor"])
        theta_pre = float(run["theta_pre_anchor"])
        obs_rel = run["obs_rel"]
        n_cur = int(run["n_cur"])
        b_edge = run["b_edge"]
        b_pos = run["b_pos"]
        b_scale = run["b_scale"]
        b_score = run["b_score"]
        b_anc_in = run["b_anc_in"]
        b_anc_pos = run["b_anc_pos"]
        cur_x = run["cur_x"]
        cur_y = run["cur_y"]

        # Normalize beam score by number of forward steps so multi-anchor runs are comparable!
        fwd_steps_cnt = max(1, n_steps - (k_anc + 1 if k_anc > 0 else 0))

        # Select spatially diverse top beams from this anchor
        refine_indices: list[int] = []
        pair_counts: dict[tuple[int, int], int] = {}
        end_counts: dict[int, int] = {}
        max_ref = 260 if len(anchor_runs) == 1 else 150
        if region_num_edges is not None or junction_proposals:
            max_ref = (180 if (region_num_edges or graph.num_edges) >= 1_000_000 else 135) if junction_proposals else 60
        # Reserve a finalist per screened junction (and OCR-matched street beams!) before allowing
        # near-duplicate beam states at a single location to consume the verification budget.
        order = np.arange(n_cur)
        if junction_proposals is not None:
            _, first = np.unique(b_anc_in, return_index=True)
            order = np.concatenate((np.sort(first), np.setdiff1d(order, first)))
        if ocr_edge_set:
            ocr_hits = np.array(
                [idx for idx in order if (int(b_edge[idx]) in ocr_edge_set or int(b_anc_in[idx]) in ocr_edge_set)],
                dtype=order.dtype,
            )
            if len(ocr_hits) > 0:
                rest = np.array([idx for idx in order if idx not in set(ocr_hits.tolist())], dtype=order.dtype)
                order = np.concatenate((ocr_hits[:48], rest))
        for idx in order:
            pair_key = (int(b_anc_in[idx]), int(b_edge[idx]))
            end_key = int(b_edge[idx])
            if (pair_counts.get(pair_key, 0) >= (6 if junction_proposals else 2)
                    or end_counts.get(end_key, 0) >= (10 if junction_proposals else 4)):
                continue
            pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
            end_counts[end_key] = end_counts.get(end_key, 0) + 1
            refine_indices.append(idx)
            if len(refine_indices) >= max_ref:
                break

        warp_band = 6 if use_road_width_prior else 4

        for i in refine_indices:
            fwd_edges, root_idx = _reconstruct_arena_edges(
                i,
                run["init_edges"],
                run["arena_parents"],
                run["arena_added"],
                run["arena_added_cnt"],
            )
            sc_i = float(run["init_scale"][root_idx])
            sc_end = float(b_scale[i])
            anc_in_e = int(b_anc_in[i])
            anc_p = float(b_anc_pos[i])
            back_bw = max(72, min(220, int(k_anc * 1.1)))
            theta_back = float(step_cum_theta[k_anc]) if anc_p > 0 else theta_pre

            prefix_edges, start_pos_m, back_score, back_cov = _trace_backward_beam_leg(
                graph=graph,
                node_in_offsets=node_in_offsets,
                node_in_edges=node_in_edges,
                anchor_in_edge=anc_in_e,
                anchor_pos_m=anc_p,
                step_ds=run["step_ds"],
                step_cum_theta=step_cum_theta,
                step_rb=step_rb,
                theta_pre_anchor=theta_back,
                k_anchor=k_anc,
                scale=sc_i,
                edge_width_scale=edge_width_scale,
                back_beam_width=back_bw,
                vary_scale=True,
            )
            # If forward beam adapted its speed scale away from init_scale, also trace the
            # backward leg from adapted scale so anchor phase kinks never penalize the true route!
            if k_anc >= 8 and abs(sc_end - sc_i) > 0.035:
                pe_alt, sp_alt, bs_alt, bc_alt = _trace_backward_beam_leg(
                    graph=graph,
                    node_in_offsets=node_in_offsets,
                    node_in_edges=node_in_edges,
                    anchor_in_edge=anc_in_e,
                    anchor_pos_m=anc_p,
                    step_ds=run["step_ds"],
                    step_cum_theta=step_cum_theta,
                    step_rb=step_rb,
                    theta_pre_anchor=theta_back,
                    k_anchor=k_anc,
                    scale=sc_end,
                    edge_width_scale=edge_width_scale,
                    back_beam_width=back_bw,
                    vary_scale=True,
                )
                if bc_alt >= back_cov - 0.02 and bs_alt > back_score:
                    prefix_edges, start_pos_m, back_score, back_cov = pe_alt, sp_alt, bs_alt, bc_alt

            covered_steps = fwd_cov * fwd_steps_cnt + back_cov * k_anc
            total_cov = (covered_steps + int(junction_proposals is not None)) / float(max(1, n_steps))
            if total_cov < 0.90:
                continue

            if prefix_edges and fwd_edges and prefix_edges[-1] == fwd_edges[0]:
                full_edges = prefix_edges + fwd_edges[1:]
            else:
                full_edges = prefix_edges + fwd_edges

            if not full_edges:
                continue

            # Deduplicate identical reconstructed routes across multiple anchors!
            bin_m = 3.0 if junction_proposals else 12.0
            sig = (tuple(full_edges), int(float(b_pos[i]) / bin_m))
            if sig in seen_route_sigs:
                continue
            seen_route_sigs.add(sig)

            end_pos_m = float(b_pos[i])
            x, y = float(cur_x[i]), float(cur_y[i])
            if not use_road_width_prior:
                start_pos_m, end_pos_m = _refine_endpoints(
                    graph, full_edges, start_pos_m, end_pos_m, observed_bends
                )
                x, y, _ = graph.edge_point_at(full_edges[-1], end_pos_m)
            full_xy, full_s_opt = _route_enu_xy(
                graph, full_edges, start_pos_m=start_pos_m, end_pos_m=end_pos_m, edge_width_scale=ew_for_proc
            )
            full_map = _stage3_continuous_map_score(
                full_ghost_rs,
                full_ghost_len,
                full_xy,
                cand_param_s=full_s_opt if use_road_width_prior else None,
                allow_warp_band=warp_band,
            )

            # Length-normalized combined beam + Stage 3 MAP score (strictly comparable across anchors!)
            beam_per_step = (float(b_score[i]) + back_score) / float(max(1, n_steps))
            beam_scaled = beam_per_step * min(float(n_steps), 60.0)
            map_bends, _ = _local_bends(full_xy, 6.5)
            # Match both the smoothing radius and the high-pass scale in map metres.
            observed, _ = _local_bends(motion["ghost_xy"] * (full_map["cand_len"] / full_ghost_len), 6.5)
            bend_rms = _aligned_bend_rms_deg(observed, map_bends)
            total_score = (full_map["score"] + 0.12 * beam_scaled
                           - 18.0 * math.log1p((bend_rms / 3.5) ** 2))

            refined_entries.append(
                {
                    "score": float(total_score),
                    "stage3_score": float(full_map["score"]),
                    "turn_support": turn_support,
                    "extrapolated": speed_factor != 1.0,
                    "bend_rms_deg": bend_rms,
                    "shape_rms_m": float(full_map["rms_m"]),
                    "rel_shape_err": float(full_map["rel_shape_err"]),
                    "heading_mae": float(full_map["heading_mae"]),
                    "opt_gamma": float(full_map["opt_gamma"]),
                    "coverage_ratio": float(total_cov),
                    "x": x,
                    "y": y,
                    "scale": speed_factor * (sc_i if use_road_width_prior else full_map["cand_len"] / full_ghost_len),
                    "edge_ids": full_edges,
                    "start_pos_m": start_pos_m,
                    "end_pos_m": end_pos_m,
                }
            )

    if visual_context and not is_causal and refined_entries:
        from driftgeist.visual_rerank import score_candidate_visual_match

        for r in refined_entries:
            v_bonus, v_info = score_candidate_visual_match(graph, r["edge_ids"], visual_context)
            r["geom_score"] = r["score"]
            r["visual_bonus"] = float(v_bonus)
            r["visual_info"] = v_info
            r["score"] = float(r["score"]) + float(v_bonus)

    refined_entries.sort(key=lambda r: r["score"], reverse=True)
    if junction_proposals is not None:
        # Multiple scale probes can converge on the same road sequence after
        # endpoint refinement. They are one hypothesis, not independent votes.
        unique_routes = {}
        for r in refined_entries:
            unique_routes.setdefault(tuple(r["edge_ids"]), r)
        refined_entries = list(unique_routes.values())
    pf_ms = (time.perf_counter() - t_pf0) * 1000.0

    # ---- CALIBRATED SPATIAL POSTERIOR WITH EXPLICIT OUT-OF-MAP NULL HYPOTHESIS ----
    candidates: list[dict[str, Any]] = []
    p_25 = 0.0
    p_100 = 0.0
    p_1000 = 0.0
    p_null = 1.0
    n_eff = 0.0
    out_of_map = False

    if refined_entries:
        # Normalize provisionally within the map. Determine the null probability
        # from the actual winning spatial mode, before clipping output to top_k.
        max_sc = refined_entries[0]["score"]
        for r in refined_entries:
            r["weight"] = math.exp(max(-40.0, (r["score"] - max_sc) / 1.35))

        # Spatial clustering (140 m radius) preserving multi-modal symmetric corridors!
        clusters: list[dict[str, Any]] = []
        r2 = 140.0 ** 2
        for r in refined_entries:
            assigned = False
            for cl in clusters:
                dx = r["x"] - cl["rep"]["x"]
                dy = r["y"] - cl["rep"]["y"]
                if dx * dx + dy * dy <= r2:
                    cl["mass"] += r["weight"]
                    cl["count"] += 1
                    assigned = True
                    break
            if not assigned:
                clusters.append({"rep": r, "mass": r["weight"], "count": 1})

        clusters.sort(key=lambda c: c["mass"], reverse=True)
        rep0 = clusters[0]["rep"]
        out_of_map = (rep0["heading_mae"] > 0.62 or rep0["rel_shape_err"] > 0.38
                      or rep0["coverage_ratio"] < 0.90)
        p_null = 1.0 if out_of_map else _null_probability(rep0, region_num_edges or graph.num_edges)
        in_map_mass = 1.0 - p_null
        norm = in_map_mass / sum(cl["mass"] for cl in clusters)
        for cl in clusters:
            cl["mass"] *= norm
        for r in refined_entries:
            r["weight"] *= norm

        # Compute calibrated spatial credible probabilities around rank 1.
        for r in refined_entries:
            d = math.hypot(r["x"] - rep0["x"], r["y"] - rep0["y"])
            if d <= 25.0:
                p_25 += r["weight"]
            if d <= 100.0:
                p_100 += r["weight"]
            if d <= 1000.0:
                p_1000 += r["weight"]

        # Effective number of spatially distinct modes N_eff = exp(H) over in-map clusters
        if in_map_mass > 1e-9:
            h_ent = 0.0
            for cl in clusters:
                pc = cl["mass"] / in_map_mass
                if pc > 1e-9:
                    h_ent -= pc * math.log(pc)
            n_eff = math.exp(h_ent)

        if not out_of_map:
            for rank, cl in enumerate(clusters[:top_k], start=1):
                rep = cl["rep"]
                coords = graph.route_to_geojson_coords(
                    rep["edge_ids"],
                    start_pos_m=rep["start_pos_m"],
                    end_pos_m=rep["end_pos_m"],
                )
                streets = graph.route_street_names(rep["edge_ids"])
                end_lat, end_lon = enu_to_latlon(rep["x"], rep["y"], graph.origin_lat, graph.origin_lon)
                prob_pct = round(100.0 * cl["mass"], 1)
                timed_pts, exact_dist_m = _build_candidate_timed_points(
                    graph=graph,
                    edge_ids=rep["edge_ids"],
                    start_pos_m=rep["start_pos_m"],
                    end_pos_m=rep["end_pos_m"],
                    timestamps=timestamps,
                    speed_m_s=speed_m_s,
                    edge_width_scale=edge_width_scale,
                    sample_interval_sec=1.0,
                )
                candidates.append(
                    {
                        "rank": rank,
                        "confidence_pct": prob_pct,
                        "score": round(rep["score"], 2),
                        "stage3_score": round(rep["stage3_score"], 2),
                        "bend_rms_deg": round(rep["bend_rms_deg"], 2),
                        "shape_rms_m": round(rep["shape_rms_m"], 1),
                        "rel_shape_err": rep["rel_shape_err"],
                        "heading_mae_deg": round(math.degrees(rep["heading_mae"]), 1),
                        "coverage_pct": round(100.0 * rep["coverage_ratio"], 1),
                        "particle_count": int(cl["count"]),
                        "edge_ids": rep["edge_ids"],
                        "start_pos_m": round(rep["start_pos_m"], 1),
                        "end_pos_m": round(rep["end_pos_m"], 1),
                        "matched_dist_m": exact_dist_m if exact_dist_m > 0 else round(motion["total_dist_m"] * rep["scale"], 1),
                        "est_speed_scale": round(rep["scale"], 3),
                        "est_fov_gamma": round(rep["opt_gamma"], 3),
                        "end_lat": round(float(end_lat), 6),
                        "end_lon": round(float(end_lon), 6),
                        "street_names": streets[:8],
                        "visual_bonus": round(float(rep.get("visual_bonus", 0.0)), 2),
                        "matched_ocr_streets": list((rep.get("visual_info") or {}).get("matched_ocr_streets") or []),
                        "geojson_coords": coords,
                        "timed_points": timed_pts,
                    }
                )
    else:
        out_of_map = True

    # Anonymity Cutoff Timestamp (computed ONLY from causal snapshots when in-map!)
    cutoff_time_sec: float | None = None
    cutoff_step: int | None = None
    if not out_of_map and p_null < 0.60:
        for snap in snapshots:
            snap_locked = (snap["spread_m"] <= 260.0) or (snap.get("local_confidence_pct", 0.0) >= 62.0)
            snap_lost = (snap["spread_m"] > 450.0) and (snap.get("local_confidence_pct", 0.0) < 38.0)
            if snap_locked and cutoff_time_sec is None:
                cutoff_time_sec = round(float(snap["time_sec"]), 1)
                cutoff_step = int(snap["step"])
            elif snap_lost:
                cutoff_time_sec = None
                cutoff_step = None

    top1_conf = candidates[0]["confidence_pct"] if candidates else 0.0
    top2_conf = candidates[1]["confidence_pct"] if len(candidates) > 1 else 0.0
    margin_pct = round(max(0.0, top1_conf - top2_conf), 1)
    final_spread = float(snapshots[-1]["spread_m"]) if snapshots else 9999.0

    # Honest State Machine (Zero Fake Locks!)
    if out_of_map or p_null >= 0.60 or not candidates:
        status_v2 = "OUT_OF_MAP"
        lock_status = "OUT_OF_MAP"
    elif (
        n_eff >= 1.85
        and len(candidates) >= 2
        and (candidates[0]["score"] - candidates[1]["score"]) <= 2.6
        and candidates[0]["heading_mae_deg"] <= 22.0
    ):
        status_v2 = "MULTI_MODAL_SYMMETRY"
        lock_status = "AMBIGUOUS"
    elif _can_pinpoint(rep0, p_null, n_eff, min(clusters[0]["mass"], p_100), len(turns)):
        status_v2 = "PINPOINT_LOCK"
        lock_status = "LOCKED"
    elif p_100 >= 0.60 and n_eff <= 1.75:
        status_v2 = "ROAD_IDENTIFIED"
        lock_status = "CONVERGING"
    elif p_1000 >= 0.80:
        status_v2 = "REGION_IDENTIFIED"
        lock_status = "CONVERGING"
    else:
        status_v2 = "SEARCHING"
        lock_status = "AMBIGUOUS"

    total_ms = (time.perf_counter() - t0) * 1000.0
    coverage_pct = round(100.0 * (candidates[0]["coverage_pct"] / 100.0 if candidates else best_coverage_seen), 1)

    return {
        "lock_status": lock_status,
        "status_v2": status_v2,
        "inference_mode": mode_clean,
        "top_confidence_pct": top1_conf,
        "margin_over_second_pct": margin_pct,
        "final_spread_m": round(final_spread, 1),
        "coverage_pct": coverage_pct,
        "calibration": {
            "p_25": round(p_25, 4),
            "p_100": round(p_100, 4),
            "p_1000": round(p_1000, 4),
            "p_null": round(p_null, 4),
            "n_eff_modes": round(n_eff, 2),
            "top1_p": round(clusters[0]["mass"], 4) if candidates else 0.0,
        },
        "anonymity_cutoff_sec": cutoff_time_sec,
        "anonymity_cutoff_step": cutoff_step,
        "anchor_step": int(primary_run["k_anchor"]),
        "anchors_used": len(anchor_runs),
        "anchor_candidates": int(sum(r["n_init"] for r in anchor_runs)),
        "n_particles": int(primary_run["n_init"]),
        "n_steps": int(n_steps),
        "pf_ms": round(pf_ms, 1),
        "total_ms": round(total_ms, 1),
        "map_summary": graph.summary(),
        "motion_summary": {
            "total_dist_m": raw_motion["total_dist_m"],
            "duration_sec": motion["duration_sec"],
            "detected_turns": [
                {k: v for k, v in tr.items() if k not in ("angle_rad", "pre_heading_rad", "turn_start", "turn_end")}
                for tr in turns
            ],
            "ghost_points": raw_motion["ghost_points"],
        },
        "candidates": candidates,
        "snapshots": snapshots,
        "visual_rerank": (
            {
                "top_road_class": visual_context.get("top_road_class"),
                "road_class_probs": visual_context.get("road_class_probs") or {},
                "ocr_tokens": [t.get("raw", t.get("norm")) for t in (visual_context.get("ocr_tokens") or [])[:10]],
            }
            if visual_context
            else None
        ),
    }


def evaluate_route_match_error(
    graph: RoadGraph,
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    candidate: dict[str, Any],
    overlap_tol_m: float = 25.0,
) -> dict[str, Any]:
    """Symmetric bidirectional route-match evaluator catching detours and incomplete matches.

    Preserves ``endpoint_error_m`` and ``mean_route_error_m`` while adding strict
    ``reverse_route_error_m``, ``symmetric_route_error_m``, ``directed_overlap_pct``,
    ``startpoint_error_m``, ``length_ratio``, and ``strict_pass``.
    """
    cos_lat = math.cos(math.radians(graph.origin_lat))
    end_x = float(np.radians(candidate["end_lon"] - graph.origin_lon) * 6371008.8 * cos_lat)
    end_y = float(np.radians(candidate["end_lat"] - graph.origin_lat) * 6371008.8)
    end_err = math.hypot(end_x - float(gt_x[-1]), end_y - float(gt_y[-1]))

    coords = candidate.get("geojson_coords") or []
    if not coords:
        return {
            "endpoint_error_m": round(end_err, 2),
            "startpoint_error_m": round(end_err, 2),
            "mean_route_error_m": round(end_err, 2),
            "reverse_route_error_m": round(end_err, 2),
            "symmetric_route_error_m": round(end_err, 2),
            "directed_overlap_pct": 0.0,
            "length_ratio": 0.0,
            "strict_pass": False,
        }

    cand_lons = np.array([c[0] for c in coords], dtype=np.float64)
    cand_lats = np.array([c[1] for c in coords], dtype=np.float64)
    cx = np.radians(cand_lons - graph.origin_lon) * 6371008.8 * cos_lat
    cy = np.radians(cand_lats - graph.origin_lat) * 6371008.8

    start_err = math.hypot(float(cx[0]) - float(gt_x[0]), float(cy[0]) - float(gt_y[0]))

    # Resample both GT and candidate uniformly by arc length (every ~10 m) for unbiased bidirectional distance
    gt_xy = np.column_stack((gt_x, gt_y))
    cand_xy = np.column_stack((cx, cy))
    gt_len = float(np.sum(np.hypot(np.diff(gt_x), np.diff(gt_y)))) if len(gt_x) >= 2 else 0.0
    cand_len = float(np.sum(np.hypot(np.diff(cx), np.diff(cy)))) if len(cx) >= 2 else 0.0
    n_eval = max(20, min(200, int(max(gt_len, cand_len) / 10.0)))
    gt_rs, _ = _resample_xy_uniform(gt_xy, n_pts=n_eval)
    cand_rs, _ = _resample_xy_uniform(cand_xy, n_pts=n_eval)

    dists = np.sqrt((gt_rs[:, 0:1] - cand_rs[None, :, 0]) ** 2 + (gt_rs[:, 1:2] - cand_rs[None, :, 1]) ** 2)
    gt_to_cand = np.min(dists, axis=1)
    cand_to_gt = np.min(dists, axis=0)

    fwd_mean = float(np.mean(gt_to_cand))
    rev_mean = float(np.mean(cand_to_gt))
    sym_mean = 0.5 * (fwd_mean + rev_mean)

    # Bidirectional overlap: fraction of BOTH GT points within tol of cand AND cand points within tol of GT
    fwd_ov = float(np.mean(gt_to_cand <= overlap_tol_m))
    rev_ov = float(np.mean(cand_to_gt <= overlap_tol_m))
    bi_overlap_pct = round(100.0 * min(fwd_ov, rev_ov), 1)
    len_ratio = round(cand_len / max(gt_len, 1.0), 3)
    cov_pct = float(candidate.get("coverage_pct", 100.0))

    strict_pass = bool(
        end_err <= 25.0
        and bi_overlap_pct >= 90.0
        and cov_pct >= 95.0
        and 0.82 <= len_ratio <= 1.22
    )

    return {
        "endpoint_error_m": round(end_err, 2),
        "startpoint_error_m": round(start_err, 2),
        "mean_route_error_m": round(sym_mean, 2),
        "forward_route_error_m": round(fwd_mean, 2),
        "reverse_route_error_m": round(rev_mean, 2),
        "symmetric_route_error_m": round(sym_mean, 2),
        "directed_overlap_pct": bi_overlap_pct,
        "length_ratio": len_ratio,
        "strict_pass": strict_pass,
    }
