"""Phase 0.5 & Phase 1 release-gate invariant and physics regression tests for DRIFTGEIST."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from driftgeist.matcher import (
    _aligned_bend_rms_deg,
    _enumerate_turn_anchors_numba,
    _local_bends,
    _resample_xy_uniform,
    _select_anchors,
    _stage3_continuous_map_score,
    evaluate_route_match_error,
    match_trajectory_to_osm,
)
from driftgeist.osm_graph import (
    build_road_graph_from_overpass_json,
    enu_to_latlon,
)
from driftgeist.video_vo import (
    extract_compound_maneuvers,
    extract_video_motion,
)
from tests.test_osm_and_matcher import _make_synthetic_overpass_city
from tests.test_video_vo import _make_tile_texture


def _make_single_edge_graph(length_m: float = 80.0):
    origin_lat, origin_lon = 38.7223, -9.1393
    lat0, lon0 = enu_to_latlon(0.0, 0.0, origin_lat, origin_lon)
    lat1, lon1 = enu_to_latlon(length_m, 0.0, origin_lat, origin_lon)
    payload = {
        "elements": [
            {"type": "node", "id": 1, "lat": float(lat0), "lon": float(lon0)},
            {"type": "node", "id": 2, "lat": float(lat1), "lon": float(lon1)},
            {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "residential", "name": "Short Lane"}},
        ]
    }
    return build_road_graph_from_overpass_json(
        payload, "Tiny Map", "tiny_80m", origin_lat, origin_lon, (38.72, -9.14, 38.73, -9.13), 0.5
    )


def test_no_incomplete_false_lock() -> None:
    """Bug #1 Regression (Plan C Exp 3): 400 m drive on an 80 m road MUST NEVER report LOCKED!"""
    g = _make_single_edge_graph(80.0)
    ts = np.arange(0.0, 40.0, 0.2)
    spd = np.full_like(ts, 10.0)  # 400 m trajectory
    yaw = np.zeros_like(ts)

    res = match_trajectory_to_osm(g, ts, spd, yaw, seed=7)
    assert res["lock_status"] == "OUT_OF_MAP", f"Got fake lock: {res['lock_status']}"
    assert res["status_v2"] == "OUT_OF_MAP"
    assert res["top_confidence_pct"] == 0.0
    assert len(res["candidates"]) == 0
    assert res["calibration"]["p_null"] >= 0.9


def test_live_prefix_invariance() -> None:
    """Bug #4 Regression: LIVE mode outputs on identical prefix MUST be bit-for-bit identical."""
    payload = _make_synthetic_overpass_city()
    g = build_road_graph_from_overpass_json(
        payload, "Synth", "synth_live", 38.7223, -9.1393, (38.71, -9.15, 38.74, -9.12), 1.5
    )
    route = g.sample_realistic_route(min_length_m=700.0, max_length_m=950.0, min_turns=4, seed=21)
    ts_full = route["timestamps"]
    spd_full = route["speed_m_s"]
    yaw_full = route["yaw_rate_rad_s"]

    cut = int(len(ts_full) * 0.65)
    # Build two trajectories with identical prefix [:cut] and totally different suffix [cut:]
    yaw_alt = yaw_full.copy()
    spd_alt = spd_full.copy()
    yaw_alt[cut:] = -yaw_alt[cut:] + 0.35
    spd_alt[cut:] = np.clip(spd_alt[cut:] * 1.4, 2.0, 25.0)

    res_a = match_trajectory_to_osm(
        g, ts_full, spd_full, yaw_full, inference_mode="live", seed=42
    )
    res_b = match_trajectory_to_osm(
        g, ts_full, spd_alt, yaw_alt, inference_mode="live", seed=42
    )

    t_cut = float(ts_full[cut - 1]) - 0.5
    snaps_a = [s for s in res_a["snapshots"] if s["time_sec"] <= t_cut]
    snaps_b = [s for s in res_b["snapshots"] if s["time_sec"] <= t_cut]
    assert len(snaps_a) >= 4
    assert len(snaps_a) == len(snaps_b)
    for sa, sb in zip(snaps_a, snaps_b):
        assert sa == sb, f"LIVE future leakage at step {sa['step']}: {sa} != {sb}"


def test_anchor_no_straight_flooding() -> None:
    """Bug #3 Regression: 35 deg target turn must NEVER match straight (< 10 deg) road transitions!"""
    payload = _make_synthetic_overpass_city()
    g = build_road_graph_from_overpass_json(
        payload, "Synth", "synth_anc", 38.7223, -9.1393, (38.71, -9.15, 38.74, -9.12), 1.5
    )
    comp_in, _, comp_out, comp_turn, _ = g.get_composite_turns()
    _, _, _, anc_turn, _ = _enumerate_turn_anchors_numba(
        math.radians(35.0),
        math.radians(36.0),
        g.node_out_offsets,
        g.node_out_edges,
        g.edge_v,
        g.edge_rev,
        g.edge_length,
        g.edge_start_heading,
        g.edge_end_heading,
        g.edge_pt_offsets,
        g.pts_s,
        g.pts_heading,
        g.get_forbidden_packed(),
        comp_in,
        comp_out,
        comp_turn,
    )
    assert len(anc_turn) > 0
    # Zero straight (< 12 deg) or wrong-sign (< 0) anchors!
    assert float(np.min(anc_turn)) >= math.radians(13.0), (
        f"Straight/wrong-sign anchor leaked: min={math.degrees(float(np.min(anc_turn))):.1f} deg"
    )


def test_long_route_over_128_edges() -> None:
    """Bug #6 Regression: parent-pointer trail arena reconstructs > 128 edges without truncation."""
    origin_lat, origin_lon = 38.7223, -9.1393
    # Build a 160-edge serpentine chain (12 m per edge = 1,920 m total) with distinct bends
    elements = []
    n_nodes = 161
    x, y = 0.0, 0.0
    ang = 0.0
    for i in range(n_nodes):
        lat, lon = enu_to_latlon(x, y, origin_lat, origin_lon)
        elements.append({"type": "node", "id": i + 1, "lat": float(lat), "lon": float(lon)})
        if i in (20, 50, 90, 125):
            ang += math.radians(75.0 if i in (20, 90) else -75.0)
        x += 12.0 * math.cos(ang)
        y += 12.0 * math.sin(ang)

    # Create 160 separate ways so each segment is a distinct edge (160 edges total > 128!)
    for i in range(n_nodes - 1):
        elements.append(
            {
                "type": "way",
                "id": 1000 + i,
                "nodes": [i + 1, i + 2],
                "tags": {"highway": "residential", "oneway": "yes", "name": f"Seg {i}"},
            }
        )

    g = build_road_graph_from_overpass_json(
        {"elements": elements}, "LongChain", "long_160", origin_lat, origin_lon, (38.7, -9.2, 38.8, -9.1), 2.0
    )
    assert g.num_edges == 160

    # Generate exact trajectory traversing ~150 edges
    pts_x = g.node_x[:155].astype(np.float64)
    pts_y = g.node_y[:155].astype(np.float64)
    ds = np.hypot(np.diff(pts_x), np.diff(pts_y))
    cum_s = np.concatenate(([0.0], np.cumsum(ds)))
    total_m = float(cum_s[-1])
    speed = 12.0
    dt = 0.2
    ts = np.arange(0.0, total_m / speed, dt)
    s_t = ts * speed
    x_t = np.interp(s_t, cum_s, pts_x)
    y_t = np.interp(s_t, cum_s, pts_y)
    hd = np.unwrap(np.arctan2(np.gradient(y_t), np.gradient(x_t)))
    yaw = np.gradient(hd, dt)
    spd = np.full_like(ts, speed)

    res = match_trajectory_to_osm(g, ts, spd, yaw, seed=5)
    assert len(res["candidates"]) >= 1
    top1 = res["candidates"][0]
    assert len(top1["edge_ids"]) > 135, f"Truncated at <=128 edges! Got {len(top1['edge_ids'])}"
    err = evaluate_route_match_error(g, pts_x, pts_y, top1)
    assert err["mean_route_error_m"] < 15.0


def test_osm_legality_circular_restrictions_and_missing_nodes() -> None:
    """Bug #7 Regression: junction=circular bidirectional, missing-node gap split, Relation:restriction."""
    origin_lat, origin_lon = 38.7223, -9.1393
    coords_xy = {
        1: (0.0, 0.0),
        2: (100.0, 0.0),
        3: (200.0, 0.0),
        4: (100.0, 100.0),
        5: (300.0, 0.0),
        6: (400.0, 0.0),
        # circular junction loop nodes
        10: (0.0, 200.0),
        11: (30.0, 200.0),
        12: (30.0, 230.0),
        13: (0.0, 230.0),
    }
    elements = []
    for nid, (x, y) in coords_xy.items():
        lat, lon = enu_to_latlon(x, y, origin_lat, origin_lon)
        elements.append({"type": "node", "id": nid, "lat": float(lat), "lon": float(lon)})

    elements.extend(
        [
            {"type": "way", "id": 100, "nodes": [1, 2], "tags": {"highway": "primary", "name": "Approach"}},
            {"type": "way", "id": 101, "nodes": [2, 3], "tags": {"highway": "primary", "name": "Straight"}},
            {"type": "way", "id": 102, "nodes": [2, 4], "tags": {"highway": "primary", "name": "LeftTurn"}},
            # Way with MISSING node 999 in the middle -> MUST split into [1,2] and [5,6], NEVER bridge 2->5!
            {"type": "way", "id": 103, "nodes": [1, 2, 999, 5, 6], "tags": {"highway": "residential", "name": "Gapped"}},
            # junction=circular (NO oneway=yes) -> MUST remain bidirectional!
            {"type": "way", "id": 104, "nodes": [10, 11, 12, 13, 10], "tags": {"highway": "tertiary", "junction": "circular", "name": "CircSquare"}},
            # Restriction: no_left_turn from way 100 via node 2 to way 102
            {
                "type": "relation",
                "id": 500,
                "tags": {"type": "restriction", "restriction": "no_left_turn"},
                "members": [
                    {"type": "way", "ref": 100, "role": "from"},
                    {"type": "node", "ref": 2, "role": "via"},
                    {"type": "way", "ref": 102, "role": "to"},
                ],
            },
        ]
    )

    g = build_road_graph_from_overpass_json(
        {"elements": elements}, "LegalityTest", "leg_test", origin_lat, origin_lon, (38.7, -9.2, 38.8, -9.1), 1.0
    )

    # 1. junction=circular MUST have reverse edges (edge_rev >= 0)
    circ_edges = [i for i, nm in enumerate(g.edge_names) if nm == "CircSquare"]
    assert len(circ_edges) >= 2
    assert all(g.edge_rev[e] >= 0 for e in circ_edges), "junction=circular was wrongly forced one-way!"

    # 2. Gapped way MUST NOT contain any edge longer than 110 m (bridging 2->5 would be 200 m!)
    gap_edges = [i for i, nm in enumerate(g.edge_names) if nm == "Gapped"]
    assert all(g.edge_length[e] < 120.0 for e in gap_edges), "Missing node bridged disconnected gap!"

    # 3. Restriction must forbid Approach -> LeftTurn!
    app_e = [i for i, nm in enumerate(g.edge_names) if nm == "Approach" and g.node_x[g.edge_v[i]] > 50.0]
    left_e = [i for i, nm in enumerate(g.edge_names) if nm == "LeftTurn" and g.node_y[g.edge_v[i]] > 50.0]
    assert app_e and left_e
    assert g.is_transition_forbidden(app_e[0], left_e[0]), "OSM no_left_turn restriction not enforced!"


def test_wall_width_speed_invariance(tmp_path: Path) -> None:
    """Bug #2 Regression (Plan C Exp 1): Quadratic ground-plane VO invariant to roadside wall widths."""
    road_tex = _make_tile_texture(512, seed=11)
    wall_tex = _make_tile_texture(512, seed=29)
    width, height, fps, hfov = 480, 270, 16.0, 82.0
    fx = (0.5 * width) / math.tan(math.radians(hfov * 0.5))
    cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
    xs = (np.arange(width, dtype=np.float32) - cx) / fx
    ys = (np.arange(height, dtype=np.float32) - cy) / fx
    xn, yn = np.meshgrid(xs, ys)
    h_cam = 1.35
    z_ground = np.where(yn > 1e-4, h_cam / np.maximum(yn, 1e-4), 1e9)
    z_positions = np.arange(48, dtype=np.float64) * (10.0 / fps)  # exact 10 m/s for 3 s

    measured_speeds = []
    for half_w in (3.5, 7.5, 100.0):  # tight canyon vs normal street vs open viaduct!
        z_wall = np.where(np.abs(xn) > 1e-4, half_w / np.maximum(np.abs(xn), 1e-4), 1e9)
        y_wall = yn * z_wall
        hit_wall = (z_wall < z_ground) & (z_wall < 120.0) & (y_wall > -10.0)
        hit_road = (~hit_wall) & (z_ground < 120.0)
        u_road = (((xn * z_ground) * 24.0) % 512.0).astype(np.float32)
        v_wall = (((y_wall + 12.0) * 20.0) % 512.0).astype(np.float32)

        vpath = tmp_path / f"street_w{int(half_w)}.mp4"
        writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        for z_cam in z_positions:
            frame = np.full((height, width, 3), 210, dtype=np.uint8)
            v_road = (((z_cam + z_ground) * 24.0) % 512.0).astype(np.float32)
            u_wall = (((z_cam + z_wall) * 20.0) % 512.0).astype(np.float32)
            r_img = cv2.remap(road_tex, u_road, v_road, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            w_img = cv2.remap(wall_tex, u_wall, v_wall, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            frame[hit_road] = r_img[hit_road]
            frame[hit_wall] = w_img[hit_wall]
            writer.write(frame)
        writer.release()

        res = extract_video_motion(
            vpath, hfov_deg=hfov, target_fps=8.0, inference_mode="live", speed_estimator="ground_plane"
        )
        mid = (res["timestamps"] >= 0.8) & (res["timestamps"] <= 2.4)
        measured_speeds.append(float(np.median(res["speed_m_s"][mid])))

    swing = max(measured_speeds) / max(min(measured_speeds), 1e-3)
    assert swing <= 1.12, f"Wall-width speed swing too high ({swing:.2f}x): speeds={measured_speeds}"
    for s in measured_speeds:
        assert 7.5 <= s <= 12.5, f"Speed {s:.2f} m/s far from true 10.0 m/s: {measured_speeds}"


def test_symmetric_eval_catches_detour() -> None:
    """Bug #5/Eval Regression: bidirectional metric catches extra 300 m false detour."""
    g = _make_single_edge_graph(400.0)
    gt_x = np.linspace(0.0, 150.0, 30)
    gt_y = np.zeros_like(gt_x)
    # Candidate covers 0..400m (has 250 m extra false detour!)
    cand = {
        "end_lat": float(enu_to_latlon(400.0, 0.0, g.origin_lat, g.origin_lon)[0]),
        "end_lon": float(enu_to_latlon(400.0, 0.0, g.origin_lat, g.origin_lon)[1]),
        "coverage_pct": 100.0,
        "geojson_coords": [
            [float(enu_to_latlon(x, 0.0, g.origin_lat, g.origin_lon)[1]), float(enu_to_latlon(x, 0.0, g.origin_lat, g.origin_lon)[0])]
            for x in np.linspace(0.0, 400.0, 40)
        ],
    }
    err = evaluate_route_match_error(g, gt_x, gt_y, cand)
    assert err["strict_pass"] is False
    assert err["reverse_route_error_m"] > 50.0
    assert err["directed_overlap_pct"] < 55.0


def test_chicane_compound_maneuver_and_grid_symmetry() -> None:
    """Compound (A_net, A_abs) detects straight-through roundabout chicane (-35/+70/-35 deg)."""
    dt = 0.125
    ts = np.arange(0.0, 14.0, dt)
    spd = np.full_like(ts, 9.0)
    yaw = np.zeros_like(ts)
    # -35 deg right -> +70 deg left -> -35 deg right (net = 0 deg, abs = 140 deg!)
    yaw[(ts >= 3.0) & (ts < 4.5)] = -math.radians(35.0) / 1.5
    yaw[(ts >= 4.5) & (ts < 7.0)] = +math.radians(70.0) / 2.5
    yaw[(ts >= 7.0) & (ts < 8.5)] = -math.radians(35.0) / 1.5
    maneuvers = extract_compound_maneuvers(ts, spd, yaw, np.zeros(len(ts), dtype=np.uint8))
    assert any(m["kind"] == "CHICANE_ROUNDABOUT" and m["a_abs_deg"] >= 115.0 for m in maneuvers), (
        f"Missed straight-through roundabout chicane: {maneuvers}"
    )

    # Perfectly uniform Manhattan 6x6 grid -> MUST detect MULTI_MODAL_SYMMETRY (not fake PINPOINT_LOCK!)
    origin_lat, origin_lon = 40.7306, -73.9866
    elements = []
    nid = 1
    grid = np.zeros((6, 6), dtype=int)
    for r in range(6):
        for c in range(6):
            lat, lon = enu_to_latlon(c * 200.0, r * 200.0, origin_lat, origin_lon)
            elements.append({"type": "node", "id": nid, "lat": float(lat), "lon": float(lon)})
            grid[r, c] = nid
            nid += 1
    wid = 1
    for r in range(6):
        elements.append({"type": "way", "id": wid, "nodes": [int(grid[r, c]) for c in range(6)], "tags": {"highway": "secondary", "name": f"St {r}"}})
        wid += 1
    for c in range(6):
        elements.append({"type": "way", "id": wid, "nodes": [int(grid[r, c]) for r in range(6)], "tags": {"highway": "secondary", "name": f"Ave {c}"}})
        wid += 1
    g_grid = build_road_graph_from_overpass_json(
        {"elements": elements}, "UniformGrid", "grid_6x6", origin_lat, origin_lon, (40.72, -74.0, 40.75, -73.96), 1.0
    )
    # Drive straight 180m -> left 90 -> 200m -> right 90 -> 180m (occurs identically at many grid blocks!)
    route = g_grid.sample_realistic_route(min_length_m=520.0, max_length_m=620.0, min_turns=2, seed=3)
    res_grid = match_trajectory_to_osm(g_grid, route["timestamps"], route["speed_m_s"], route["yaw_rate_rad_s"], seed=3)
    assert res_grid["status_v2"] != "PINPOINT_LOCK", (
        f"Fake PINPOINT_LOCK on perfectly symmetric Manhattan grid! {res_grid['status_v2']} {res_grid['calibration']}"
    )
    assert res_grid["calibration"]["n_eff_modes"] >= 1.8


def test_offline_reserves_an_early_turn() -> None:
    turns = [{"step": st, "angle_deg": deg}
             for st, deg in [(12, 31), (99, 95), (140, 110), (189, 125)]]
    offline = _select_anchors(turns, np.zeros(200), 200, False)
    assert turns[0] in offline
    assert len(offline) == 3
    assert _select_anchors(turns, np.zeros(200), 200, True) == [turns[0]]


def test_slow_heading_drift_and_matched_bends() -> None:
    # A progressively rotating monocular frame on a route with both turn signs.
    u = np.linspace(-0.5, 0.5, 63)
    heading = np.interp(u, [-.5, -.32, -.28, -.1, -.04, .16, .22, .5],
                        [0, 0, 1.3, 1.3, -.3, -.3, 1., 1.])

    def integrate(h):
        steps = np.column_stack((np.cos(h), np.sin(h))) * 12.0
        return np.vstack(([0., 0.], np.cumsum(steps, axis=0)))

    road = integrate(heading)
    ghost = integrate(heading + 0.58 * u) / 1.55
    samples, length = _resample_xy_uniform(ghost, 64)
    fit = _stage3_continuous_map_score(samples, length, road)
    assert abs(fit["drift_rad"] + 0.58) < 0.07
    assert fit["rel_shape_err"] < 0.02
    assert fit["heading_mae"] < math.radians(2.0)
    observed, _ = _local_bends(ghost * 1.55, 6.5)
    mapped, _ = _local_bends(road, 6.5)
    shifted = np.interp(np.arange(len(mapped)) - 3, np.arange(len(mapped)), mapped)
    assert _aligned_bend_rms_deg(observed, shifted) < 1.0
    assert _aligned_bend_rms_deg(observed, np.zeros_like(mapped)) > 5.0
