"""Unit tests for DRIFTGEIST OSM graph construction, conventions, and Turn-Anchored Beam Matcher."""

from __future__ import annotations

import math

import numpy as np

from driftgeist.matcher import build_motion_steps, evaluate_route_match_error, match_trajectory_to_osm
from driftgeist.osm_graph import (
    RoadGraph,
    build_road_graph_from_overpass_json,
    enu_to_latlon,
    latlon_to_enu,
    wrap_angle,
)


def _make_synthetic_overpass_city() -> dict:
    """Create a rich asymmetric multi-block Overpass JSON road network (no network needed)."""
    origin_lat, origin_lon = 38.7223, -9.1393

    # Build a 5x5 organic irregular road grid (~1.4 km x 1.4 km) with a distinctive asymmetric wing
    rng = np.random.default_rng(7)
    nodes_xy: dict[int, tuple[float, float]] = {}
    nid = 1
    grid_ids = np.zeros((5, 5), dtype=int)
    for r in range(5):
        for c in range(5):
            # Organic jitter so blocks have realistic varying lengths & non-identical angles
            x = c * 220.0 + float(rng.uniform(-45.0, 45.0))
            y = r * 210.0 + float(rng.uniform(-45.0, 45.0))
            if r == 2 and c == 3:
                x += 80.0
                y -= 55.0
            nodes_xy[nid] = (x, y)
            grid_ids[r, c] = nid
            nid += 1

    # Add a distinct 4-node roundabout loop in the top-right quadrant
    rb_center = (950.0, 920.0)
    rb_ids = []
    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0  # CCW (RHT roundabout)
        nodes_xy[nid] = (rb_center[0] + 45.0 * math.cos(ang), rb_center[1] + 45.0 * math.sin(ang))
        rb_ids.append(nid)
        nid += 1

    elements = []
    for k, (x, y) in nodes_xy.items():
        lat, lon = enu_to_latlon(x, y, origin_lat, origin_lon)
        elements.append({"type": "node", "id": k, "lat": float(lat), "lon": float(lon)})

    wid = 100
    # Horizontal avenues
    for r in range(5):
        elements.append(
            {
                "type": "way",
                "id": wid,
                "nodes": [int(grid_ids[r, c]) for c in range(5)],
                "tags": {"highway": "secondary", "name": f"Avenida Row {r}"},
            }
        )
        wid += 1
    # Vertical streets
    for c in range(5):
        elements.append(
            {
                "type": "way",
                "id": wid,
                "nodes": [int(grid_ids[r, c]) for r in range(5)],
                "tags": {"highway": "residential", "name": f"Rua Col {c}"},
            }
        )
        wid += 1
    # Diagonal shortcut creating unique turn angles
    elements.append(
        {
            "type": "way",
            "id": wid,
            "nodes": [int(grid_ids[0, 1]), int(grid_ids[1, 2]), int(grid_ids[2, 4]), int(rb_ids[4])],
            "tags": {"highway": "primary", "name": "Diagonal Express"},
        }
    )
    wid += 1
    # Roundabout way (oneway CCW)
    elements.append(
        {
            "type": "way",
            "id": wid,
            "nodes": rb_ids + [rb_ids[0]],
            "tags": {"highway": "primary", "junction": "roundabout", "name": "Rotunda Central"},
        }
    )
    return {"elements": elements}


def test_enu_projection_roundtrip_and_angle_convention() -> None:
    origin_lat, origin_lon = 35.6762, 139.6503  # Tokyo
    xs = np.array([0.0, 1000.0, -500.0, 250.0])
    ys = np.array([0.0, -750.0, 1200.0, 400.0])
    lats, lons = enu_to_latlon(xs, ys, origin_lat, origin_lon)
    xs2, ys2 = latlon_to_enu(lats, lons, origin_lat, origin_lon)
    assert np.allclose(xs, xs2, atol=1e-4)
    assert np.allclose(ys, ys2, atol=1e-4)

    # Turning from East (0) to North (+pi/2) is a LEFT turn => POSITIVE +pi/2
    assert math.isclose(wrap_angle(math.pi / 2 - 0.0), math.pi / 2, abs_tol=1e-9)
    # Turning from East (0) to South (-pi/2) is a RIGHT turn => NEGATIVE -pi/2
    assert math.isclose(wrap_angle(-math.pi / 2 - 0.0), -math.pi / 2, abs_tol=1e-9)


def test_overpass_graph_build_cache_roundtrip(tmp_path) -> None:
    payload = _make_synthetic_overpass_city()
    g = build_road_graph_from_overpass_json(
        payload=payload,
        name="Synthetic Test City",
        cache_key="synth_city",
        origin_lat=38.7223,
        origin_lon=-9.1393,
        bbox=(38.71, -9.15, 38.74, -9.12),
        radius_km=1.5,
    )
    assert g.num_nodes >= 25
    assert g.num_edges >= 60
    assert int(np.sum(g.edge_is_roundabout > 0)) >= 1
    assert g.total_road_km > 5.0

    # Roundabout edges must be strictly one-way (edge_rev == -1)
    rb_idx = np.where(g.edge_is_roundabout > 0)[0]
    assert np.all(g.edge_rev[rb_idx] == -1)

    g.save(cache_dir=tmp_path)
    g2 = RoadGraph.load("synth_city", cache_dir=tmp_path)
    assert g2 is not None
    assert g2.num_edges == g.num_edges
    assert np.allclose(g2.pts_x, g.pts_x)
    assert g2.edge_names == g.edge_names


def test_motion_steps_collapses_stops_and_detects_turns() -> None:
    # 10 s straight @ 10 m/s -> 5 s red-light stop (0 m/s) -> +90 deg LEFT turn -> 10 s straight
    dt = 0.2
    ts = np.arange(0.0, 28.0, dt)
    spd = np.full_like(ts, 10.0)
    yaw = np.zeros_like(ts)
    # Stop from t=10..15s
    spd[(ts >= 10.0) & (ts < 15.0)] = 0.0
    # Smooth +90 deg left turn over 2.0 s at t=16..18s
    turn_mask = (ts >= 16.0) & (ts < 18.0)
    yaw[turn_mask] = (math.pi / 2.0) / 2.0

    motion = build_motion_steps(ts, spd, yaw)
    # Total active distance should exclude the 5 s stop (~23 s * 10 m/s ~= 230 m)
    assert 200.0 <= motion["total_dist_m"] <= 255.0
    assert len(motion["detected_turns"]) >= 1
    t0 = motion["detected_turns"][0]
    assert t0["direction"] == "LEFT"
    assert 65.0 <= t0["angle_deg"] <= 115.0


def test_matcher_recovers_noisy_scaled_route_exact() -> None:
    payload = _make_synthetic_overpass_city()
    g = build_road_graph_from_overpass_json(
        payload=payload,
        name="Synthetic Test City",
        cache_key="synth_city",
        origin_lat=38.7223,
        origin_lon=-9.1393,
        bbox=(38.71, -9.15, 38.74, -9.12),
        radius_km=1.5,
    )
    route = g.sample_realistic_route(min_length_m=650.0, max_length_m=1000.0, min_turns=4, seed=19)

    # Inject +18% monocular speed overestimation + 4 deg/s yaw noise
    rng = np.random.default_rng(99)
    noisy_speed = np.maximum(0.0, route["speed_m_s"] * 1.18 + rng.normal(0.0, 0.5, len(route["speed_m_s"])))
    noisy_yaw = route["yaw_rate_rad_s"] * 0.96 + rng.normal(0.0, math.radians(3.5), len(route["yaw_rate_rad_s"]))

    res = match_trajectory_to_osm(
        g,
        route["timestamps"],
        noisy_speed,
        noisy_yaw,
        is_roundabout=route["is_roundabout"],
        is_tunnel=route["is_tunnel"],
        seed=7,
    )
    assert len(res["candidates"]) >= 1
    assert len(res["snapshots"]) >= 5

    top3_errs = [evaluate_route_match_error(g, route["gt_x"], route["gt_y"], c)["mean_route_error_m"] for c in res["candidates"][:3]]
    assert min(top3_errs) < 25.0, f"Expected <25 m route lock in top-3, got {top3_errs}"
