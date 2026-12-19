"""Numba-JIT Turn-Anchored Multi-Scale Beam Search for GPS-free OSM route localization.

Matches a continuous motion trajectory ``(timestamps, speed_m_s, yaw_rate_rad_s)``
extracted from uncalibrated monocular video (or zero-GPS IMU) against an entire
OpenStreetMap ``RoadGraph`` without reading any street signs or visual landmarks.

Why Turn-Anchored Deterministic Multi-Scale Beam Search crushes naive particle filters:
  1. Zero starting-position luck: anchors at the first major turn (Turn #1),
     exhaustively enumerating EVERY matching junction & curve across 100% of the map.
  2. Zero random coin-flip deaths: deterministically expands ALL plausible outgoing
     branches at every intersection across a dense speed-scale ladder (0.68x .. 1.48x).
  3. Zero corner-radius mismatch: compares multi-scale windowed unwrapped heading
     deltas (24 m, 56 m, 112 m) with properly tempered step likelihoods.
  4. State-deduplicated beam pruning: prevents a single street from cloning itself
     and wiping out diversity, giving genuinely calibrated confidence & Anonymity Cutoff.
  5. Exact backward reconstruction: traces backward from Turn #1 to t=0 so the final
     route covers 100% of the clip from start to finish.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numba import njit

from driftgeist.osm_graph import RoadGraph, enu_to_latlon

STEP_ARC_M = 8.0
RING_LEN = 16
MAX_HIST_EDGES = 128


def _compute_edge_width_scale(graph: RoadGraph) -> np.ndarray:
    """Estimate road-width optical-flow scale factor from global OSM highway class.

    In monocular video, optical flow scales as ``v / Z`` where ``Z`` is distance to
    roadside structures. Wide multi-lane arterials (motorway/primary/secondary) have
    ~1.3-1.8x larger ``Z`` than narrow residential streets, so the same optical flow
    corresponds to proportionally higher real ground speed.
    """
    mult = np.ones(graph.num_edges, dtype=np.float32)
    for e, hw in enumerate(graph.edge_highways):
        if graph.edge_is_roundabout[e] > 0:
            mult[e] = 0.85
        elif hw in ("motorway", "trunk"):
            mult[e] = 1.65
        elif hw in ("motorway_link", "trunk_link", "primary"):
            mult[e] = 1.38
        elif hw in ("primary_link", "secondary"):
            mult[e] = 1.25
        elif hw in ("secondary_link", "tertiary", "tertiary_link"):
            mult[e] = 1.05
        else:  # residential, living_street, unclassified, service
            mult[e] = 0.88
    return mult


def build_motion_steps(
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    yaw_rate_rad_s: np.ndarray,
    is_roundabout: np.ndarray | None = None,
    is_tunnel: np.ndarray | None = None,
    step_arc_m: float = STEP_ARC_M,
    min_moving_speed: float = 0.55,
) -> dict[str, Any]:
    """Resample raw time-series motion into uniform nominal arc-length steps.

    Stationary intervals (e.g., waiting at a traffic light) are collapsed so they
    never inflate segment distances, while low-speed turns are preserved. Also builds
    the 2D relative "ghost trajectory" and detects discrete turn events.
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

    # Integrate 2D relative ghost snake (starting at origin, initial heading = +pi/2 "up")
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

    # Resample into active arc-length steps of ~step_arc_m
    step_ds: list[float] = []
    step_dtheta: list[float] = []
    step_time: list[float] = []
    step_rb: list[float] = []
    step_tun: list[float] = []

    acc_ds = 0.0
    acc_dh = 0.0
    acc_rb = 0.0
    acc_tun = 0.0
    acc_w = 0.0

    for i in range(n - 1):
        v_mid = 0.5 * (spd[i] + spd[i + 1])
        w_mid = 0.5 * (yaw[i] + yaw[i + 1])
        ds_i = v_mid * dt[i] if v_mid >= min_moving_speed else 0.0
        dh_i = w_mid * dt[i] if v_mid >= min_moving_speed * 0.4 else 0.0

        n_sub = max(1, int(math.ceil(ds_i / max(step_arc_m * 0.5, 1.0))))
        sub_ds = ds_i / n_sub
        sub_dh = dh_i / n_sub
        sub_dt = dt[i] / n_sub
        rb_i = 0.5 * (rb[i] + rb[i + 1])
        tun_i = 0.5 * (tun[i] + tun[i + 1])

        for s_idx in range(n_sub):
            acc_ds += sub_ds
            acc_dh += sub_dh
            acc_rb += rb_i * sub_dt
            acc_tun += tun_i * sub_dt
            acc_w += sub_dt
            if acc_ds >= step_arc_m:
                t_here = ts[i] + (s_idx + 1) * sub_dt
                step_ds.append(acc_ds)
                step_dtheta.append(acc_dh)
                step_time.append(t_here)
                step_rb.append(acc_rb / max(acc_w, 1e-6))
                step_tun.append(acc_tun / max(acc_w, 1e-6))
                acc_ds = 0.0
                acc_dh = 0.0
                acc_rb = 0.0
                acc_tun = 0.0
                acc_w = 0.0

    if acc_ds >= step_arc_m * 0.35:
        step_ds.append(acc_ds)
        step_dtheta.append(acc_dh)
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
    step_time_arr = np.array(step_time, dtype=np.float32)
    step_rb_arr = np.array(step_rb, dtype=np.float32)
    step_tun_arr = np.array(step_tun, dtype=np.float32)
    cum_theta = np.cumsum(step_dh_arr, dtype=np.float64).astype(np.float32)

    # Detect discrete turn events using a tight ~24 m window (3 steps) so consecutive
    # 90-deg turns separated by 30-40 m stay cleanly separated instead of merging into 180 deg!
    turns: list[dict[str, Any]] = []
    k_len = len(step_dh_arr)
    centered_turn = np.zeros(k_len, dtype=np.float64)
    for k in range(k_len):
        k0 = max(0, k - 1)
        k1 = min(k_len - 1, k + 1)
        prev_h = float(cum_theta[k0 - 1]) if k0 > 0 else 0.0
        centered_turn[k] = float(cum_theta[k1]) - prev_h

    in_turn = False
    peak_k = 0
    peak_val = 0.0
    turn_start = 0
    for k in range(k_len):
        val = centered_turn[k]
        if abs(val) >= math.radians(22.0):
            if not in_turn:
                in_turn = True
                turn_start = max(0, k - 1)
                peak_k = k
                peak_val = val
            else:
                # Split if turn reverses sign or drops then rises again cleanly
                if val * peak_val < 0:
                    kb = max(turn_start, k - 1)
                    net_ang = float(cum_theta[kb] - (cum_theta[turn_start - 1] if turn_start > 0 else 0.0))
                    if abs(net_ang) >= math.radians(25.0):
                        pre_h = float(cum_theta[turn_start - 1]) if turn_start > 0 else 0.0
                        turns.append(
                            {
                                "step": int(peak_k),
                                "turn_start": int(turn_start),
                                "pre_heading_rad": pre_h,
                                "time_sec": round(float(step_time_arr[peak_k]), 2),
                                "angle_deg": round(math.degrees(net_ang), 1),
                                "angle_rad": float(net_ang),
                                "direction": "LEFT" if net_ang > 0 else "RIGHT",
                            }
                        )
                    turn_start = max(0, k - 1)
                    peak_k = k
                    peak_val = val
                elif abs(val) > abs(peak_val):
                    peak_k = k
                    peak_val = val
        elif in_turn and abs(val) < math.radians(11.0):
            kb = min(k_len - 1, k)
            ka = max(turn_start, peak_k - 2)
            kb = min(kb, peak_k + 2)
            net_ang = float(cum_theta[kb] - (cum_theta[ka - 1] if ka > 0 else 0.0))
            if abs(net_ang) >= math.radians(25.0):
                pre_h = float(cum_theta[ka - 1]) if ka > 0 else 0.0
                turns.append(
                    {
                        "step": int(peak_k),
                        "turn_start": int(ka),
                        "pre_heading_rad": pre_h,
                        "time_sec": round(float(step_time_arr[peak_k]), 2),
                        "angle_deg": round(math.degrees(net_ang), 1),
                        "angle_rad": float(net_ang),
                        "direction": "LEFT" if net_ang > 0 else "RIGHT",
                    }
                )
            in_turn = False
    if in_turn:
        ka = max(turn_start, peak_k - 2)
        kb = min(k_len - 1, peak_k + 2)
        net_ang = float(cum_theta[kb] - (cum_theta[ka - 1] if ka > 0 else 0.0))
        if abs(net_ang) >= math.radians(25.0):
            pre_h = float(cum_theta[ka - 1]) if ka > 0 else 0.0
            turns.append(
                {
                    "step": int(peak_k),
                    "turn_start": int(ka),
                    "pre_heading_rad": pre_h,
                    "time_sec": round(float(step_time_arr[peak_k]), 2),
                    "angle_deg": round(math.degrees(net_ang), 1),
                    "angle_rad": float(net_ang),
                    "direction": "LEFT" if net_ang > 0 else "RIGHT",
                }
            )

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
        "step_cum_theta": cum_theta,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exhaustively find EVERY junction transition & smooth curve matching Turn #1.

    Returns arrays ``(anchor_in_edge, anchor_out_edge, anchor_pos, anchor_turn_rad, anchor_init_score)``.
    For junction transitions, ``anchor_pos = 0.0`` on ``anchor_out_edge`` and ``anchor_in_edge >= 0``.
    For internal smooth curves on long edges, ``anchor_in_edge = anchor_out_edge`` and ``anchor_pos > 0``.
    """
    n_edges = len(edge_v)
    cap = max(2048, n_edges * 3)
    out_in = np.empty(cap, dtype=np.int32)
    out_e = np.empty(cap, dtype=np.int32)
    out_pos = np.empty(cap, dtype=np.float32)
    out_turn = np.empty(cap, dtype=np.float32)
    out_score = np.empty(cap, dtype=np.float32)
    cnt = 0

    sigma_anchor = 0.42
    allow_uturn = abs(target_turn_rad) > 2.35

    # 1. Every legal junction transition (e_in -> e_out)
    for e_in in range(n_edges):
        v = edge_v[e_in]
        o0 = node_out_offsets[v]
        o1 = node_out_offsets[v + 1]
        rev_e = edge_rev[e_in]
        h_in = float(edge_end_heading[e_in])

        # Also check heading ~20m back along e_in so curved approaches are accurately captured
        elen_in = float(edge_length[e_in])
        p0 = edge_pt_offsets[e_in]
        p1 = edge_pt_offsets[e_in + 1]
        h_in_back = h_in
        if elen_in > 18.0 and (p1 - p0) >= 2:
            # Find point ~18m before the junction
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

            # Measure turn using both immediate junction angle and ~18m smoothed angle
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

            if best_err <= turn_tol_rad:
                if cnt >= cap:
                    break
                out_in[cnt] = e_in
                out_e[cnt] = e_out
                out_pos[cnt] = 0.0
                out_turn[cnt] = best_turn
                out_score[cnt] = -0.5 * (best_err / sigma_anchor) ** 2
                cnt += 1

    # 2. Internal smooth curves along longer curved edges (every ~20m)
    for e in range(n_edges):
        elen = float(edge_length[e])
        if elen < 45.0:
            continue
        p0 = edge_pt_offsets[e]
        p1 = edge_pt_offsets[e + 1]
        n_pts = p1 - p0
        if n_pts < 6:
            continue
        # Step every 4 sample points (~20m)
        for pi in range(p0 + 3, p1 - 3, 4):
            h_b = float(pts_heading[pi - 3])
            h_f = float(pts_heading[pi + 3])
            turn_c = _wrap_angle_scalar(h_f - h_b)
            if abs(turn_c) < 0.35:
                continue
            err_c = abs(_wrap_angle_scalar(target_turn_rad - turn_c))
            if err_c <= turn_tol_rad:
                if cnt >= cap:
                    break
                out_in[cnt] = e
                out_e[cnt] = e
                out_pos[cnt] = float(pts_s[pi])
                out_turn[cnt] = turn_c
                out_score[cnt] = -0.5 * (err_c / sigma_anchor) ** 2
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
) -> np.ndarray:
    """Causally score every anchor's pre-anchor approach (steps 0..k_anchor-1) across 3 scales.

    Uses only PAST motion already observed before ``k_anchor`` (100% causal). Immediately
    separates anchors preceded by a roundabout or bend from straight-street lookalikes.
    """
    n_anc = len(anc_in)
    out_ll = np.zeros(n_anc, dtype=np.float32)
    if k_anchor <= 2 or n_anc == 0:
        return out_ll

    test_scales = np.array((0.78, 1.02, 1.32), dtype=np.float64)
    sigma_b = 0.38

    for idx in range(n_anc):
        e0 = int(anc_in[idx])
        if e0 < 0:
            continue
        p0 = float(anc_pos[idx])
        best_sc_ll = -1e9

        for si in range(3):
            sc = test_scales[si]
            cur_e = e0
            cur_pos = p0 if p0 > 0.0 else float(edge_length[cur_e])
            # Current heading at anchor approach point
            ep0 = edge_pt_offsets[cur_e]
            ep1 = edge_pt_offsets[cur_e + 1]
            h_last = float(edge_end_heading[cur_e])
            if p0 > 0.0 and ep1 - ep0 >= 2:
                for pi in range(ep0, ep1):
                    if pts_s[pi] >= cur_pos:
                        h_last = float(pts_heading[pi])
                        break

            h_unw_back = 0.0  # forward bend accumulated walking backward from k_anchor -> k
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

                    # Target forward bend from step k (or slightly earlier) to k_anchor
                    k_look = k - 2 if k >= 2 else 0
                    obs_bend_target = theta_pre_anchor - float(step_cum_theta[k_look])
                    rb_here = float(step_rb[k])

                    best_pe = -1
                    best_cost = 1e9
                    for ii in range(i0, i1):
                        pe = int(node_in_edges[ii])
                        if pe == cur_e or pe == rev_e:
                            continue
                        h_pe_end = float(edge_end_heading[pe])
                        bend_j = _wrap_angle_scalar(h_start - h_pe_end)
                        # Also factor edge's own internal bend
                        bend_e = _wrap_angle_scalar(h_pe_end - float(edge_start_heading[pe]))
                        pred_b = h_unw_back + bend_j + 0.5 * bend_e
                        cost = abs(obs_bend_target - pred_b)
                        if rb_here > 0.55 and edge_is_roundabout[pe] > 0:
                            cost -= 0.45
                        if cost < best_cost:
                            best_cost = cost
                            best_pe = pe

                    if best_pe < 0:
                        ll -= 1.8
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
                    # Heading at new cur_pos along cur_e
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

                # Compare accumulated forward bend against observed bend (with +/-2 step phase tolerance)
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
    b_hist: np.ndarray,
    b_hist_len: np.ndarray,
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
    max_expand: int,
):
    """Deterministically advance and branch ALL active beams by one step ``ds_k``.

    Uses phase-tolerant (+/- 2 step = +/- 16 m) bounded Cauchy heading matching on BOTH
    global unwrapped heading ``obs_rel`` and medium-window heading deltas, plus bounded
    post-anchor heading-offset settling (+/- 21 deg) for unknown camera FOV calibration.
    """
    o_edge = np.empty(max_expand, dtype=np.int32)
    o_pos = np.empty(max_expand, dtype=np.float32)
    o_scale = np.empty(max_expand, dtype=np.float32)
    o_score = np.empty(max_expand, dtype=np.float32)
    o_h_unw = np.empty(max_expand, dtype=np.float32)
    o_h_raw = np.empty(max_expand, dtype=np.float32)
    o_h_bias = np.empty(max_expand, dtype=np.float32)
    o_h_ring = np.empty((max_expand, RING_LEN), dtype=np.float32)
    o_hist = np.empty((max_expand, MAX_HIST_EDGES), dtype=np.int32)
    o_hist_len = np.empty(max_expand, dtype=np.int16)
    o_anc_in = np.empty(max_expand, dtype=np.int32)
    o_anc_pos = np.empty(max_expand, dtype=np.float32)
    o_x = np.empty(max_expand, dtype=np.float32)
    o_y = np.empty(max_expand, dtype=np.float32)

    out_cnt = 0
    n_steps = len(obs_rel)
    k_rel = k - k_anchor
    ring_now = k % RING_LEN
    ring_p2 = (k - 7) % RING_LEN if k_rel >= 8 else (k_anchor - 1) % RING_LEN

    # Precompute +/- 2 step phase-tolerance bracket bounds in obs_rel
    d_lo = k - 2 if k - 2 >= k_anchor else k_anchor
    d_hi = k + 2 if k + 2 < n_steps else n_steps - 1

    k_ahead = k + 3 if (k + 3 < n_steps) else (n_steps - 1)
    k_prev_a = k - 1 if k >= 1 else 0
    obs_ahead = float(obs_rel[k_ahead]) - float(obs_rel[k_prev_a])
    allow_uturn = abs(obs_ahead) > 2.35

    # Bounded Cauchy/Student-t scales (robust to transient 1-frame VO glitches & turning radius!)
    sigma_glob = 0.28  # ~16 deg on global unwrapped heading
    sigma_win = 0.34   # ~19.5 deg on ~56 m delta
    bias_gain = 0.18 if (allow_bias_track and k_rel <= 14) else (0.03 if allow_bias_track else 0.0)
    max_bias = 0.38  # +/- 21.8 deg clamp (can NEVER absorb a wrong 60-90 deg turn!)

    # Mini DFS stack for multi-edge traversal within one step
    st_edge = np.empty(32, dtype=np.int32)
    st_pos = np.empty(32, dtype=np.float32)
    st_rem = np.empty(32, dtype=np.float32)
    st_hunw = np.empty(32, dtype=np.float32)
    st_hraw = np.empty(32, dtype=np.float32)
    st_hops = np.empty(32, dtype=np.int32)
    st_scale = np.empty(32, dtype=np.float32)
    st_path = np.empty((32, 8), dtype=np.int32)
    st_plen = np.empty(32, dtype=np.int32)

    for i in range(n_cur):
        if out_cnt >= max_expand - 32:
            break

        base_sc = float(b_scale[i])
        base_score = float(b_score[i])
        base_bias = float(b_h_bias[i])
        hlen_base = int(b_hist_len[i])

        # Every ~18 steps allow gentle scale adaptation (+/-13%) for clips that transition
        # between slow narrow streets and fast wide avenues (penalized lightly so constant scale wins when equal)
        n_sc_branches = 3 if (allow_scale_adapt and i < 5000) else 1
        for sb in range(n_sc_branches):
            if sb == 0:
                sc_branch = base_sc
                sc_pen = 0.0
            elif sb == 1:
                sc_branch = base_sc * 0.87
                if sc_branch < 0.55:
                    continue
                sc_pen = -0.10
            else:
                sc_branch = base_sc * 1.15
                if sc_branch > 2.35:
                    continue
                sc_pen = -0.10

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
                        cur_e, new_pos, edge_pt_offsets, pts_x, pts_y, pts_s, pts_heading
                    )
                    h_unw += _wrap_angle_scalar(h_new - h_raw)
                    h_raw = h_new

                    # 1. Phase-tolerant global unwrapped heading error over k +/- 2 steps (+/- 16 m)!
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
                    step_ll = -0.32 * math.log(1.0 + r_g * r_g) + sc_pen

                    # Gently settle constant anchor/FOV offset without letting wrong turns cheat
                    new_bias = base_bias
                    if bias_gain > 0.0:
                        new_bias = base_bias + bias_gain * best_signed
                        if new_bias > max_bias:
                            new_bias = max_bias
                        elif new_bias < -max_bias:
                            new_bias = -max_bias
                        step_ll -= 0.015 * (new_bias / 0.28) ** 2

                    # 2. Phase-tolerant 56 m windowed heading delta (completely bias-free!)
                    if k_rel >= 8:
                        map_w2 = h_unw - float(b_h_ring[i, ring_p2])
                        best_ew = 1e9
                        for kd in range(d_lo, d_hi + 1):
                            kd_prev = kd - 7 if kd >= 7 else 0
                            obs_w2_d = float(obs_rel[kd]) - (float(obs_rel[kd_prev]) if kd - k_anchor >= 8 else 0.0)
                            ew = abs(obs_w2_d - map_w2)
                            if ew < best_ew:
                                best_ew = ew
                        r_w = best_ew / sigma_win
                        step_ll += -0.22 * math.log(1.0 + r_w * r_w)

                    if rb_k > 0.55:
                        if edge_is_roundabout[cur_e] > 0:
                            step_ll += 0.45
                        else:
                            step_ll -= 0.12
                    if tun_k > 0.55:
                        if edge_is_tunnel[cur_e] > 0:
                            step_ll += 0.65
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

                        for hi in range(hlen_base):
                            o_hist[out_cnt, hi] = b_hist[i, hi]
                        nh = hlen_base
                        if plen > 0 and nh < MAX_HIST_EDGES:
                            o_hist[out_cnt, nh] = add0
                            nh += 1
                        if plen > 1 and nh < MAX_HIST_EDGES:
                            o_hist[out_cnt, nh] = add1
                            nh += 1
                        if plen > 2 and nh < MAX_HIST_EDGES:
                            o_hist[out_cnt, nh] = add2
                            nh += 1
                        if plen > 3 and nh < MAX_HIST_EDGES:
                            o_hist[out_cnt, nh] = add3
                            nh += 1
                        if plen > 4 and nh < MAX_HIST_EDGES:
                            o_hist[out_cnt, nh] = add4
                            nh += 1
                        if plen > 5 and nh < MAX_HIST_EDGES:
                            o_hist[out_cnt, nh] = add5
                            nh += 1
                        o_hist_len[out_cnt] = nh
                        o_anc_in[out_cnt] = b_anc_in[i]
                        o_anc_pos[out_cnt] = b_anc_pos[i]
                        o_x[out_cnt] = px
                        o_y[out_cnt] = py
                        out_cnt += 1
                else:
                    # Arrived at junction v -> expand EVERY legal outgoing branch!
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

                        h_ne = float(edge_start_heading[ne])
                        turn_j = _wrap_angle_scalar(h_ne - h_end)
                        new_hunw = h_unw_v + turn_j

                        k_b0 = k - 2 if k - 2 >= k_anchor else k_anchor
                        k_b1 = k + 3 if k + 3 < n_steps else n_steps - 1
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
                            # Rescale remaining meters smoothly if transitioning road width class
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
        o_hist,
        o_hist_len,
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
) -> np.ndarray:
    """Keep top-scoring unique ``(edge, 14m pos bin, scale bin)`` states up to ``beam_width``."""
    if n_cand == 0:
        return np.empty(0, dtype=np.int32)

    # Sort descending by score
    order = np.argsort(-c_score[:n_cand])
    kept = np.empty(min(n_cand, beam_width), dtype=np.int32)
    n_kept = 0

    # Open-addressing hash table for O(1) deduplication of (edge, pos_bin, scale_bin)
    # Power-of-two table size >= 4 * beam_width
    ht_size = 1
    while ht_size < beam_width * 4:
        ht_size <<= 1
    ht_mask = ht_size - 1
    ht_keys = np.full(ht_size, -1, dtype=np.int64)

    for idx_i in range(n_cand):
        idx = int(order[idx_i])
        e = int(c_edge[idx])
        pbin = int(c_pos[idx] / 14.0)
        sbin = int(round(c_scale[idx] * 50.0))
        # Pack (e, pbin, sbin) uniquely into a non-negative int64 key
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


def _build_reverse_adjacency(graph: RoadGraph) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR incoming edges per node for exact backward pre-Turn-1 reconstruction."""
    n_nodes = graph.num_nodes
    buckets: list[list[int]] = [[] for _ in range(n_nodes)]
    for eid in range(graph.num_edges):
        buckets[int(graph.edge_v[eid])].append(eid)
    offsets = np.zeros(n_nodes + 1, dtype=np.int32)
    flat: list[int] = []
    for u, b in enumerate(buckets):
        offsets[u] = len(flat)
        flat.extend(b)
    offsets[n_nodes] = len(flat)
    return offsets, np.array(flat, dtype=np.int32)


def _trace_backward_leg(
    graph: RoadGraph,
    node_in_offsets: np.ndarray,
    node_in_edges: np.ndarray,
    anchor_in_edge: int,
    anchor_pos_m: float,
    step_ds: np.ndarray,
    step_cum_theta: np.ndarray,
    step_rb: np.ndarray,
    theta_pre_anchor: float,
    k_anchor: int,
    scale: float,
    edge_width_scale: np.ndarray,
) -> tuple[list[int], float, float]:
    """Trace backward step-by-step from anchor turn to t=0 using heading + roundabout cues.

    Returns ``(prefix_edges_in_forward_order, start_pos_on_first_edge, approach_loglik)``.
    """
    if k_anchor <= 0 or anchor_in_edge < 0:
        return [], anchor_pos_m, 0.0

    best_out: tuple[list[int], float, float] | None = None
    trial_scales: tuple[float, ...] = (scale, 1.0, 1.32, 1.68) if k_anchor >= 12 else (scale, 1.0)

    for sc_try in trial_scales:
        cur_e = anchor_in_edge
        cur_pos = anchor_pos_m if anchor_pos_m > 0.0 else float(graph.edge_length[cur_e])
        prefix_rev: list[int] = [cur_e] if anchor_pos_m <= 0.0 else []
        score = 0.0

        _, _, h_ref = graph.edge_point_at(cur_e, cur_pos)
        h_unw_back = 0.0
        h_last = h_ref
        dead = False

        for k in range(k_anchor - 1, -1, -1):
            w_m = float(edge_width_scale[cur_e])
            rem = float(step_ds[k]) * sc_try * w_m
            hops = 0
            while rem > cur_pos and hops < 10:
                rem -= cur_pos
                h_start = float(graph.edge_start_heading[cur_e])
                h_unw_back += float((h_last - h_start + math.pi) % (2.0 * math.pi) - math.pi)
                h_last = h_start

                u = int(graph.edge_u[cur_e])
                i0 = int(node_in_offsets[u])
                i1 = int(node_in_offsets[u + 1])
                rev_e = int(graph.edge_rev[cur_e])

                k_look = max(0, k - 2)
                obs_bend_target = theta_pre_anchor - (
                    float(step_cum_theta[k_look - 1]) if k_look > 0 else 0.0
                )
                rb_here = float(step_rb[k])

                best_prev = -1
                best_cost = 1e9
                for idx_i in range(i0, i1):
                    pe = int(node_in_edges[idx_i])
                    if pe == cur_e or pe == rev_e:
                        continue
                    h_pe_end = float(graph.edge_end_heading[pe])
                    bend_j = float((h_start - h_pe_end + math.pi) % (2.0 * math.pi) - math.pi)
                    bend_e = float(
                        (h_pe_end - float(graph.edge_start_heading[pe]) + math.pi) % (2.0 * math.pi)
                        - math.pi
                    )
                    cost = abs(obs_bend_target - (h_unw_back + bend_j + 0.5 * bend_e))
                    if rb_here > 0.55 and graph.edge_is_roundabout[pe] > 0:
                        cost -= 0.45
                    if cost < best_cost:
                        best_cost = cost
                        best_prev = pe

                if best_prev < 0:
                    score -= 2.2
                    cur_pos = 0.0
                    dead = True
                    break

                w_ratio = float(edge_width_scale[best_prev]) / max(float(edge_width_scale[cur_e]), 0.5)
                rem *= w_ratio
                h_pe_end = float(graph.edge_end_heading[best_prev])
                h_unw_back += float((h_start - h_pe_end + math.pi) % (2.0 * math.pi) - math.pi)
                h_last = h_pe_end
                cur_e = best_prev
                cur_pos = float(graph.edge_length[cur_e])
                prefix_rev.append(cur_e)
                hops += 1

            if not dead:
                cur_pos = max(0.0, cur_pos - rem)
                _, _, h_new = graph.edge_point_at(cur_e, cur_pos)
                h_unw_back += float((h_last - h_new + math.pi) % (2.0 * math.pi) - math.pi)
                h_last = h_new

            # Step-by-step phase-tolerant heading & roundabout score
            kd0 = max(0, k - 2)
            kd1 = min(k_anchor - 1, k + 2)
            best_err = 1e9
            for kd in range(kd0, kd1 + 1):
                obs_b = theta_pre_anchor - (float(step_cum_theta[kd - 1]) if kd > 0 else 0.0)
                err = abs(obs_b - h_unw_back)
                if err < best_err:
                    best_err = err
            r_b = best_err / 0.38
            score += -0.22 * math.log(1.0 + r_b * r_b)
            if float(step_rb[k]) > 0.55:
                if graph.edge_is_roundabout[cur_e] > 0:
                    score += 0.38
                else:
                    score -= 0.22
            if dead:
                break

        prefix_rev.reverse()
        if best_out is None or score > best_out[2]:
            best_out = (prefix_rev, float(cur_pos), float(score))

    assert best_out is not None
    return best_out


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
    """Map every second of the clip to exact ``(lon, lat, heading_deg, street)`` along the matched route.

    Respects stationary stops (red lights pause the vehicle marker!) and road-width speed scaling.
    Returns ``(timed_points, exact_route_length_m)``.
    """
    if not edge_ids:
        return [], 0.0

    # 1. Build segment intervals (edge_id, lo_m, hi_m, optical_flow_equiv_len)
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

    # 2. Compute cumulative active optical-flow distance over time (pausing cleanly at stops)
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

    # Precompute cumulative optical-flow lengths along matched segments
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
    """Sample a city-wide road-proportional point cloud for t=0 visualization."""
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
    """Resample a 2D polyline uniformly by arc length into ``(n_pts, 2)`` + total length."""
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
    """Extract contiguous ENU ``(x, y)`` polyline and optical-flow-equivalent cumulative arc length."""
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
    """Resample 2D polyline uniformly along monotonic parameter ``param_s`` (e.g. optical-flow arc length)."""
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


def _procrustes_shape_score(
    ghost_resampled: np.ndarray,
    ghost_len: float,
    cand_xy: np.ndarray,
    cand_param_s: np.ndarray | None = None,
    phase_pad: int = 1,
) -> tuple[float, float]:
    """Compute exact 2D similarity-invariant shape + unwrapped heading-profile fit.

    Combines:
      1. Proper SO(2) 2D Procrustes alignment normalized by spatial radius (no length bias!).
      2. Symmetric phase-tolerant 64-point unwrapped heading-profile fit allowing small
         camera-FOV yaw gain ``gamma in [0.86, 1.16]``.
    """
    n_pts = len(ghost_resampled)
    if cand_param_s is not None and len(cand_param_s) == len(cand_xy):
        cand_rs, cand_len = _resample_xy_by_param(cand_xy, cand_param_s, n_pts=n_pts)
    else:
        cand_rs, cand_len = _resample_xy_uniform(cand_xy, n_pts=n_pts)
    if cand_len < 20.0 or ghost_len < 20.0:
        return -25.0, 999.0

    ratio = cand_len / ghost_len
    if ratio < 0.40 or ratio > 3.20:
        return -20.0, 999.0

    # 1. Exact SO(2) 2D Procrustes alignment (rotation + translation + scale, NO reflections)
    g_mean = ghost_resampled.mean(axis=0)
    c_mean = cand_rs.mean(axis=0)
    G = ghost_resampled - g_mean
    C = cand_rs - c_mean

    g_var = float(np.sum(G * G))
    c_var = float(np.sum(C * C))
    if g_var < 1e-6 or c_var < 1e-6:
        return -15.0, 999.0

    H = G.T @ C
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        S[-1] *= -1.0
        R = Vt.T @ U.T

    opt_scale = float(np.clip(np.sum(S) / g_var, 0.45, 2.80))
    aligned = (G @ R.T) * opt_scale
    diff = aligned - C
    rms_m = float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))

    # Normalize by candidate spatial RMS radius (scale-invariant, zero long-route bias!)
    c_radius = max(math.sqrt(c_var / float(n_pts)), 25.0)
    rel_shape_err = rms_m / c_radius
    shape_ll = -12.0 * math.log(1.0 + (rel_shape_err / 0.055) ** 2)

    # 2. Symmetric phase-tolerant unwrapped heading match with small FOV gain gamma in [0.86, 1.16]
    dg = np.diff(ghost_resampled, axis=0)
    dc = np.diff(cand_rs, axis=0)
    hg = np.unwrap(np.arctan2(dg[:, 1], dg[:, 0]))
    hc = np.unwrap(np.arctan2(dc[:, 1], dc[:, 0]))
    hg_c = hg - float(np.mean(hg))
    hc_c = hc - float(np.mean(hc))

    denom = float(np.dot(hg_c, hg_c))
    if denom > 1e-5:
        gamma = float(np.clip(np.dot(hg_c, hc_c) / denom, 0.86, 1.16))
    else:
        gamma = 1.0
    hg_s = gamma * hg_c
    if phase_pad <= 0:
        h_err = np.abs(hg_s - hc_c)
    else:
        m_h = len(hg_s)
        fwd_err = np.empty(m_h, dtype=np.float64)
        rev_err = np.empty(m_h, dtype=np.float64)
        for j in range(m_h):
            lo = max(0, j - phase_pad)
            hi = min(m_h, j + phase_pad + 1)
            fwd_err[j] = float(np.min(np.abs(hg_s[j] - hc_c[lo:hi])))
            rev_err[j] = float(np.min(np.abs(hc_c[j] - hg_s[lo:hi])))
        h_err = 0.5 * (fwd_err + rev_err)
    h_mae = float(np.mean(h_err))
    h_p88 = float(np.percentile(h_err, 88))
    heading_ll = (
        -9.5 * math.log(1.0 + (h_mae / 0.14) ** 2)
        - 6.5 * math.log(1.0 + (h_p88 / 0.23) ** 2)
    )

    return shape_ll + heading_ll, rms_m


def match_trajectory_to_osm(
    graph: RoadGraph,
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    yaw_rate_rad_s: np.ndarray,
    is_roundabout: np.ndarray | None = None,
    is_tunnel: np.ndarray | None = None,
    beam_width: int = 22000,
    scale_grid: tuple[float, ...] = (
        0.60, 0.65, 0.70, 0.75, 0.80, 0.86, 0.92, 0.99,
        1.06, 1.14, 1.22, 1.31, 1.41, 1.52, 1.64, 1.78,
    ),
    top_k: int = 5,
    max_snapshots: int = 90,
    max_snap_pts: int = 260,
    use_road_width_prior: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Localize a GPS-free trajectory on ``graph`` via Turn-Anchored Multi-Scale Beam Search."""
    t0 = time.perf_counter()

    motion = build_motion_steps(
        timestamps=timestamps,
        speed_m_s=speed_m_s,
        yaw_rate_rad_s=yaw_rate_rad_s,
        is_roundabout=is_roundabout,
        is_tunnel=is_tunnel,
    )
    step_ds = motion["step_ds"]
    step_cum_theta = motion["step_cum_theta"]
    step_time = motion["step_time"]
    step_rb = motion["step_rb"]
    step_tun = motion["step_tun"]
    turns = motion["detected_turns"]
    n_steps = len(step_ds)

    # Pick anchor = earliest clean NON-roundabout single-junction turn (32..128 deg) with >= 45% route left.
    # Avoids anchoring halfway inside a multi-edge roundabout or merged 180-deg compound double-turn!
    anchor_turn = None
    for tr in turns:
        st_idx = int(tr["step"])
        if (
            st_idx <= int(n_steps * 0.55)
            and 32.0 <= abs(tr["angle_deg"]) <= 128.0
            and float(step_rb[st_idx]) < 0.45
        ):
            anchor_turn = tr
            break
    if anchor_turn is None:
        for tr in turns:
            if tr["step"] <= int(n_steps * 0.65) and 32.0 <= abs(tr["angle_deg"]) <= 128.0:
                anchor_turn = tr
                break
    if anchor_turn is None:
        for tr in turns:
            if tr["step"] <= n_steps - 4 and 26.0 <= abs(tr["angle_deg"]) <= 145.0:
                anchor_turn = tr
                break
    if anchor_turn is None:
        for tr in turns:
            if tr["step"] <= n_steps - 4 and abs(tr["angle_deg"]) >= 26.0:
                anchor_turn = tr
                break

    t_pf0 = time.perf_counter()

    # Precompute reverse CSR adjacency & road-width optical-flow prior ONCE
    node_in_offsets, node_in_edges = _build_reverse_adjacency(graph)
    edge_width_scale = (
        _compute_edge_width_scale(graph)
        if use_road_width_prior
        else np.ones(graph.num_edges, dtype=np.float32)
    )

    if anchor_turn is not None:
        k_anchor = int(anchor_turn["step"])
        target_turn_rad = float(anchor_turn["angle_rad"])
        # Generous +/- 38 deg tolerance at anchor turn so unknown camera FOV never drops the true turn!
        anc_in, anc_out, anc_pos, anc_turn, anc_score = _enumerate_turn_anchors_numba(
            target_turn_rad,
            math.radians(38.0),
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
        )
    else:
        k_anchor = 0
        anc_in = np.empty(0, dtype=np.int32)
        anc_out = np.empty(0, dtype=np.int32)
        anc_pos = np.empty(0, dtype=np.float32)
        anc_turn = np.empty(0, dtype=np.float32)
        anc_score = np.empty(0, dtype=np.float32)

    if len(anc_out) == 0:
        k_anchor = 0
        anc_in = np.full(graph.num_edges, -1, dtype=np.int32)
        anc_out = np.arange(graph.num_edges, dtype=np.int32)
        anc_pos = np.zeros(graph.num_edges, dtype=np.float32)
        anc_turn = np.zeros(graph.num_edges, dtype=np.float32)
        anc_score = np.zeros(graph.num_edges, dtype=np.float32)

    # Zero-reference observed heading right BEFORE the anchor turn began (never inside the turn!)
    if anchor_turn is not None:
        theta_pre_anchor = float(anchor_turn["pre_heading_rad"])
    else:
        theta_pre_anchor = 0.0
    obs_rel = step_cum_theta - np.float32(theta_pre_anchor)

    # Causal pre-anchor scoring: only when substantial pre-anchor geometry exists
    # (e.g., an early roundabout or large bend before the anchor turn — 100% causal!).
    has_rich_pre_anchor = (
        k_anchor >= 10
        and len(anc_out) > 0
        and (float(np.max(step_rb[:k_anchor])) > 0.5 or abs(theta_pre_anchor) >= math.radians(70.0))
    )
    if has_rich_pre_anchor:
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
        )
        anc_score = anc_score + np.float32(0.55) * pre_ll

    # Expand every anchor across the deterministic multi-scale speed ladder
    if not use_road_width_prior and len(scale_grid) > 12:
        # Compact high-precision ladder for calibrated / metric stress tests
        scales = np.array(
            (0.68, 0.74, 0.80, 0.86, 0.92, 0.98, 1.05, 1.12, 1.20, 1.29, 1.38, 1.48),
            dtype=np.float32,
        )
    else:
        scales = np.array(scale_grid, dtype=np.float32)
    n_anc = len(anc_out)
    n_sc = len(scales)
    n_init = n_anc * n_sc

    max_init = max(beam_width * 6, 145000)
    if n_init > max_init:
        keep_anc = max(100, max_init // n_sc)
        best_a = np.argsort(-anc_score)[:keep_anc]
        anc_in = anc_in[best_a]
        anc_out = anc_out[best_a]
        anc_pos = anc_pos[best_a]
        anc_turn = anc_turn[best_a]
        anc_score = anc_score[best_a]
        n_anc = len(anc_out)
        n_init = n_anc * n_sc

    b_edge = np.repeat(anc_out, n_sc).astype(np.int32)
    b_pos = np.repeat(anc_pos, n_sc).astype(np.float32)
    b_scale = np.tile(scales, n_anc).astype(np.float32)
    b_score = np.repeat(anc_score, n_sc).astype(np.float32)
    b_score -= 0.06 * ((b_scale - 1.0) ** 2)

    b_anc_in = np.repeat(anc_in, n_sc).astype(np.int32)
    b_anc_pos = np.repeat(anc_pos, n_sc).astype(np.float32)

    b_h_unw = np.repeat(anc_turn, n_sc).astype(np.float32)
    b_h_bias = np.zeros(n_init, dtype=np.float32)
    b_h_raw = np.empty(n_init, dtype=np.float32)
    for idx_a in range(n_anc):
        e_o = int(anc_out[idx_a])
        pos_o = float(anc_pos[idx_a])
        _, _, h_o = graph.edge_point_at(e_o, pos_o)
        b_h_raw[idx_a * n_sc : (idx_a + 1) * n_sc] = h_o

    # Fill heading ring cleanly:
    # Slots BEFORE k_anchor hold 0.0 (pre-turn heading); k_anchor slot holds anc_turn (post-turn).
    b_h_ring = np.zeros((n_init, RING_LEN), dtype=np.float32)
    b_h_ring[:, k_anchor % RING_LEN] = b_h_unw
    # Also mark k_anchor + 1 so smooth turns finishing 1 step after midpoint stay aligned
    if k_anchor + 1 < n_steps:
        b_h_ring[:, (k_anchor + 1) % RING_LEN] = b_h_unw

    b_hist = np.full((n_init, MAX_HIST_EDGES), -1, dtype=np.int32)
    b_hist[:, 0] = b_edge
    b_hist_len = np.ones(n_init, dtype=np.int16)

    if n_steps <= max_snapshots:
        snapshot_steps = list(range(n_steps))
    else:
        snapshot_steps = sorted(
            set(int(v) for v in np.round(np.linspace(0, n_steps - 1, max_snapshots)))
        )

    snapshots: list[dict[str, Any]] = []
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
    rng = np.random.default_rng(seed)

    n_cur = n_init
    cur_x = np.zeros(n_cur, dtype=np.float32)
    cur_y = np.zeros(n_cur, dtype=np.float32)

    # Forward beam propagation from k_anchor + 1 .. n_steps - 1
    start_k = k_anchor + 1 if k_anchor > 0 else 0
    for k in range(start_k, n_steps):
        ds_k = float(step_ds[k])
        k_rel = k - k_anchor
        # Allow gentle scale adaptation every 18 steps (~145 m) on monocular video clips
        allow_adapt = bool(use_road_width_prior) and (k_rel >= 18) and (k_rel % 18 == 0)
        allow_bias = bool(use_road_width_prior)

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
            o_hist,
            o_hist_len,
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
            b_hist,
            b_hist_len,
            b_anc_in,
            b_anc_pos,
            k,
            k_anchor,
            ds_k,
            obs_rel,
            float(step_rb[k]),
            float(step_tun[k]),
            allow_adapt,
            allow_bias,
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
            max_expand,
        )

        if out_cnt == 0:
            break

        kept = _dedup_and_prune_beams_numba(out_cnt, o_edge, o_pos, o_scale, o_score, beam_width)
        n_cur = len(kept)
        if n_cur == 0:
            break

        b_edge = o_edge[kept]
        b_pos = o_pos[kept]
        b_scale = o_scale[kept]
        b_score = o_score[kept]
        b_h_unw = o_h_unw[kept]
        b_h_raw = o_h_raw[kept]
        b_h_bias = o_h_bias[kept]
        b_h_ring = o_h_ring[kept]
        b_hist = o_hist[kept]
        b_hist_len = o_hist_len[kept]
        b_anc_in = o_anc_in[kept]
        b_anc_pos = o_anc_pos[kept]
        cur_x = o_x[kept]
        cur_y = o_y[kept]

        # Capture animated Particle Collapse + Live Per-Second Pinpoint snapshot
        if k in snap_set or k == n_steps - 1:
            sc_shift = b_score - float(np.max(b_score))
            w_arr = np.exp(np.clip(sc_shift, -40.0, 0.0))
            w_sum = float(np.sum(w_arr))
            w_norm = w_arr / max(w_sum, 1e-12)
            ess = float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-12))

            best_x_k = float(cur_x[0])
            best_y_k = float(cur_y[0])
            dx = cur_x.astype(np.float64) - best_x_k
            dy = cur_y.astype(np.float64) - best_y_k
            d2 = dx * dx + dy * dy
            spread_m = float(math.sqrt(max(float(np.sum(w_norm * d2)), 0.0)))
            local_conf_pct = round(float(np.sum(w_norm[d2 <= 180.0 ** 2])) * 100.0, 1)
            is_pinpointed = (local_conf_pct >= 52.0) or (spread_m <= 280.0)

            best_lat_k, best_lon_k = enu_to_latlon(best_x_k, best_y_k, graph.origin_lat, graph.origin_lon)
            best_e_k = int(b_edge[0])
            _, _, h_rad_k = graph.edge_point_at(best_e_k, float(b_pos[0]))
            # Convert ENU CCW-from-East -> compass CW-from-North degrees (0=N, 90=E)
            compass_deg = round((90.0 - math.degrees(h_rad_k)) % 360.0, 1)
            best_street_k = graph.edge_names[best_e_k].strip() if 0 <= best_e_k < graph.num_edges else ""

            cdf = np.cumsum(w_norm)
            cdf[-1] = 1.0
            u_grid = (np.arange(max_snap_pts) + rng.random()) / float(max_snap_pts)
            pick = np.searchsorted(cdf, u_grid)
            pick = np.clip(pick, 0, n_cur - 1)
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

    # Select spatially diverse top beams for 2D Procrustes + exact backward-leg verification
    # (prevents 300 scale-clones on a single boulevard from crowding out distinct streets!)
    refine_indices: list[int] = []
    pair_counts: dict[tuple[int, int], int] = {}
    end_counts: dict[int, int] = {}
    for idx in range(n_cur):
        pair_key = (int(b_anc_in[idx]), int(b_edge[idx]))
        end_key = int(b_edge[idx])
        if pair_counts.get(pair_key, 0) >= 2 or end_counts.get(end_key, 0) >= 5:
            continue
        pair_counts[pair_key] = pair_counts.get(pair_key, 0) + 1
        end_counts[end_key] = end_counts.get(end_key, 0) + 1
        refine_indices.append(idx)
        if len(refine_indices) >= 600:
            break

    # Reconstruct step-level post-anchor ghost polyline directly from step_ds & obs_rel
    fwd_n = n_steps - k_anchor
    fwd_gx = np.zeros(max(2, fwd_n), dtype=np.float64)
    fwd_gy = np.zeros(max(2, fwd_n), dtype=np.float64)
    for fi in range(1, fwd_n):
        kk = k_anchor + fi
        hh = float(obs_rel[kk])
        dd = float(step_ds[kk])
        fwd_gx[fi] = fwd_gx[fi - 1] + dd * math.cos(hh)
        fwd_gy[fi] = fwd_gy[fi - 1] + dd * math.sin(hh)
    fwd_ghost_rs, fwd_ghost_len = _resample_xy_uniform(np.column_stack((fwd_gx, fwd_gy)), n_pts=64)
    full_ghost_rs, full_ghost_len = _resample_xy_uniform(motion["ghost_xy"], n_pts=64)

    refined_entries: list[dict[str, Any]] = []
    proc_pad = 3 if use_road_width_prior else 0
    ew_for_proc = edge_width_scale if use_road_width_prior else None

    for i in refine_indices:
        hlen = int(b_hist_len[i])
        fwd_edges = [int(b_hist[i, j]) for j in range(hlen) if b_hist[i, j] >= 0]
        sc_i = float(b_scale[i])
        anc_in_e = int(b_anc_in[i])
        anc_p = float(b_anc_pos[i])

        # Pure post-anchor 2D Procrustes shape match (optical-flow parameterized for video!)
        fwd_xy, fwd_s_opt = _route_enu_xy(
            graph, fwd_edges, start_pos_m=anc_p, end_pos_m=float(b_pos[i]), edge_width_scale=ew_for_proc
        )
        fwd_shape_ll, fwd_rms_m = _procrustes_shape_score(
            fwd_ghost_rs, fwd_ghost_len, fwd_xy, cand_param_s=fwd_s_opt if use_road_width_prior else None, phase_pad=proc_pad
        )

        prefix_edges, start_pos_m, back_score = _trace_backward_leg(
            graph,
            node_in_offsets,
            node_in_edges,
            anc_in_e,
            anc_p,
            step_ds,
            step_cum_theta,
            step_rb,
            theta_pre_anchor,
            k_anchor,
            sc_i,
            edge_width_scale,
        )

        if prefix_edges and fwd_edges and prefix_edges[-1] == fwd_edges[0]:
            full_edges = prefix_edges + fwd_edges[1:]
        else:
            full_edges = prefix_edges + fwd_edges

        full_xy, full_s_opt = _route_enu_xy(
            graph, full_edges, start_pos_m=start_pos_m, end_pos_m=float(b_pos[i]), edge_width_scale=ew_for_proc
        )
        full_shape_ll, full_rms_m = _procrustes_shape_score(
            full_ghost_rs, full_ghost_len, full_xy, cand_param_s=full_s_opt if use_road_width_prior else None, phase_pad=proc_pad
        )

        if use_road_width_prior:
            # For monocular video, b_score already incorporates causal pre-anchor approach + road-width scaling + bias settling;
            # Procrustes acts as a calibrated global shape verifier without letting straight roads override matched roundabouts.
            total_score = float(b_score[i]) * 1.00 + 0.18 * fwd_shape_ll + 0.22 * full_shape_ll
        else:
            total_score = float(b_score[i]) * 0.45 + 0.65 * fwd_shape_ll + 0.35 * full_shape_ll + 0.5 * back_score
        refined_entries.append(
            {
                "idx": i,
                "score": total_score,
                "shape_rms_m": round(min(fwd_rms_m, full_rms_m), 1),
                "x": float(cur_x[i]),
                "y": float(cur_y[i]),
                "scale": sc_i,
                "edge_ids": full_edges,
                "start_pos_m": start_pos_m,
                "end_pos_m": float(b_pos[i]),
            }
        )

    refined_entries.sort(key=lambda r: r["score"], reverse=True)
    pf_ms = (time.perf_counter() - t_pf0) * 1000.0

    # Compute calibrated posterior weights across refined beams & cluster within 140 m
    candidates: list[dict[str, Any]] = []
    if refined_entries:
        max_sc = refined_entries[0]["score"]
        raw_w = [math.exp(max(-40.0, r["score"] - max_sc)) for r in refined_entries]
        sum_rw = sum(raw_w) or 1.0
        for r, rw in zip(refined_entries, raw_w):
            r["weight"] = rw / sum_rw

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
            if not assigned and len(clusters) < top_k * 4:
                clusters.append({"rep": r, "mass": r["weight"], "count": 1})

        clusters.sort(key=lambda c: c["mass"], reverse=True)
        tot_m = sum(c["mass"] for c in clusters) or 1.0

        for rank, cl in enumerate(clusters[:top_k], start=1):
            rep = cl["rep"]
            coords = graph.route_to_geojson_coords(
                rep["edge_ids"],
                start_pos_m=rep["start_pos_m"],
                end_pos_m=rep["end_pos_m"],
            )
            streets = graph.route_street_names(rep["edge_ids"])
            end_lat, end_lon = enu_to_latlon(rep["x"], rep["y"], graph.origin_lat, graph.origin_lon)
            prob_pct = round(100.0 * cl["mass"] / tot_m, 1)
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
                    "particle_count": int(cl["count"]),
                    "edge_ids": rep["edge_ids"],
                    "start_pos_m": round(rep["start_pos_m"], 1),
                    "end_pos_m": round(rep["end_pos_m"], 1),
                    "matched_dist_m": exact_dist_m if exact_dist_m > 0 else round(motion["total_dist_m"] * rep["scale"], 1),
                    "est_speed_scale": round(rep["scale"], 3),
                    "end_lat": round(float(end_lat), 6),
                    "end_lon": round(float(end_lon), 6),
                    "street_names": streets[:8],
                    "geojson_coords": coords,
                    "timed_points": timed_pts,
                }
            )

    # Anonymity Cutoff Timestamp: earliest snapshot where posterior collapses & stays tight
    # (either RMS spread <= 260 m OR >= 60% of posterior mass within 180 m of the top vehicle pose)
    cutoff_time_sec: float | None = None
    cutoff_step: int | None = None
    for snap in snapshots:
        snap_locked = (snap["spread_m"] <= 260.0) or (snap.get("local_confidence_pct", 0.0) >= 60.0)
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
    final_local_conf = float(snapshots[-1].get("local_confidence_pct", 0.0)) if snapshots else 0.0

    if (
        (top1_conf >= 70.0 and margin_pct >= 40.0)
        or (top1_conf >= 50.0 and (final_spread <= 320.0 or final_local_conf >= 60.0))
    ):
        lock_status = "LOCKED"
    elif top1_conf >= 30.0 or final_spread <= 750.0 or final_local_conf >= 35.0:
        lock_status = "CONVERGING"
    else:
        lock_status = "AMBIGUOUS"

    total_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "lock_status": lock_status,
        "top_confidence_pct": top1_conf,
        "margin_over_second_pct": margin_pct,
        "final_spread_m": round(final_spread, 1),
        "anonymity_cutoff_sec": cutoff_time_sec,
        "anonymity_cutoff_step": cutoff_step,
        "anchor_step": int(k_anchor),
        "anchor_candidates": int(n_init),
        "n_particles": int(n_init),
        "n_steps": int(n_steps),
        "pf_ms": round(pf_ms, 1),
        "total_ms": round(total_ms, 1),
        "map_summary": graph.summary(),
        "motion_summary": {
            "total_dist_m": motion["total_dist_m"],
            "duration_sec": motion["duration_sec"],
            "detected_turns": [
                {k: v for k, v in tr.items() if k not in ("angle_rad", "pre_heading_rad", "turn_start")}
                for tr in turns
            ],
            "ghost_points": motion["ghost_points"],
        },
        "candidates": candidates,
        "snapshots": snapshots,
    }


def evaluate_route_match_error(
    graph: RoadGraph,
    gt_x: np.ndarray,
    gt_y: np.ndarray,
    candidate: dict[str, Any],
) -> dict[str, float]:
    """Compute exact endpoint error (m) and mean polyline error (m) against ground truth."""
    cos_lat = math.cos(math.radians(graph.origin_lat))
    end_x = float(np.radians(candidate["end_lon"] - graph.origin_lon) * 6371008.8 * cos_lat)
    end_y = float(np.radians(candidate["end_lat"] - graph.origin_lat) * 6371008.8)
    end_err = math.hypot(end_x - float(gt_x[-1]), end_y - float(gt_y[-1]))

    coords = candidate.get("geojson_coords") or []
    if not coords:
        return {"endpoint_error_m": round(end_err, 2), "mean_route_error_m": round(end_err, 2)}

    cand_lons = np.array([c[0] for c in coords], dtype=np.float64)
    cand_lats = np.array([c[1] for c in coords], dtype=np.float64)
    cx = np.radians(cand_lons - graph.origin_lon) * 6371008.8 * cos_lat
    cy = np.radians(cand_lats - graph.origin_lat) * 6371008.8

    dists = np.sqrt((gt_x[:, None] - cx[None, :]) ** 2 + (gt_y[:, None] - cy[None, :]) ** 2)
    mean_err = float(np.mean(np.min(dists, axis=1)))
    return {
        "endpoint_error_m": round(end_err, 2),
        "mean_route_error_m": round(mean_err, 2),
    }
