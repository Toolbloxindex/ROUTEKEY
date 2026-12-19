"""Unit tests for DRIFTGEIST's 3-Channel Hybrid Global/Country Retrieval Engine."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from driftgeist.matcher import _can_pinpoint, _null_probability, build_motion_steps, evaluate_route_match_error
from driftgeist.osm_graph import RoadGraph, build_road_graph_from_overpass_json, enu_to_latlon
from driftgeist.retrieval import (
    TP_TOTAL_KEYS,
    HybridRegionIndex,
    _pack_tp_key_nb,
    _pack_tt_key_nb,
    _pack_turn_pair_key,
    _quantize_angle_bin,
    _quantize_dist_bin,
    compute_dynamic_halo_rings,
)

ORIGIN_LAT = 38.7223
ORIGIN_LON = -9.1393


def _build_multitile_synthetic_city() -> tuple[RoadGraph, dict[str, Any]]:
    """Build a ~15x15 km multi-tile synthetic road network with distinct tile signatures.

    Features:
      * 7x6 tile-aligned neighborhoods spanning ~15.2 km (EW) x 15.0 km (NS).
      * Unique organic street geometry & diagonal arterials per tile.
      * 5 CCW (RHT) roundabouts + 1 CW (LHT) roundabout with distinct radii & arms.
      * 2 tunnels (short ~180 m, long ~650 m).
      * 3 sharp hairpin switchbacks (left and right >= 120 deg).
    """
    nodes_xy: dict[int, tuple[float, float]] = {}
    elements: list[dict[str, Any]] = []
    nid = 1
    wid = 100

    def _add_node(x: float, y: float) -> int:
        nonlocal nid
        cur = nid
        nid += 1
        nodes_xy[cur] = (x, y)
        return cur

    def _add_way(node_ids: list[int], tags: dict[str, str]) -> None:
        nonlocal wid
        cur = wid
        wid += 1
        elements.append({"type": "way", "id": cur, "nodes": node_ids, "tags": tags})

    # Tile pitch ~2,150 m EW x ~2,500 m NS => 7 x 6 spans ~15.0 km x 15.0 km
    n_cols, n_rows = 7, 6
    pitch_x, pitch_y = 2150.0, 2500.0
    x_origin = -0.5 * (n_cols - 1) * pitch_x
    y_origin = -0.5 * (n_rows - 1) * pitch_y

    # Record arterial junction nodes at tile centers/edges to stitch tiles cleanly
    west_port: dict[tuple[int, int], int] = {}
    east_port: dict[tuple[int, int], int] = {}
    south_port: dict[tuple[int, int], int] = {}
    north_port: dict[tuple[int, int], int] = {}

    rb_meta: list[dict[str, Any]] = []
    tun_meta: list[dict[str, Any]] = []
    hp_meta: list[dict[str, Any]] = []

    rb_specs = {
        (1, 1): (28.0, 1, "Rotunda SW"),
        (1, 5): (52.0, 1, "Rotunda SE"),
        (4, 1): (40.0, 1, "Rotunda NW"),
        (4, 5): (64.0, 1, "Rotunda NE"),
        (2, 3): (34.0, 1, "Rotunda Central"),
        (3, 5): (46.0, -1, "British CW Roundabout"),
    }
    tun_specs = {
        (0, 3): (180.0, "Short Tunnel"),
        (5, 2): (650.0, "Long Tunnel"),
    }
    hp_specs = {
        (0, 0): (1, "Left Hairpin SW"),
        (5, 6): (-1, "Right Hairpin NE"),
        (3, 0): (1, "Left Hairpin W"),
    }

    for tr in range(n_rows):
        for tc in range(n_cols):
            # Distinct per-tile RNG gives each neighborhood its own block spacing & angles
            rng = np.random.default_rng(1000 + tr * 31 + tc * 7)
            cx = x_origin + tc * pitch_x
            cy = y_origin + tr * pitch_y

            # Distinct neighborhood turn signature per tile (non-orthogonal streets, unique angles & block lengths)
            row_ang = float(rng.uniform(-0.75, 0.75))
            # Independent column angle (45..135 deg relative to rows) so tiles have distinct corner angles!
            col_ang = row_ang + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.75, 2.35))
            rx_u, ry_u = math.cos(row_ang), math.sin(row_ang)
            cx_u, cy_u = math.cos(col_ang), math.sin(col_ang)
            step_x = float(rng.uniform(110.0, 440.0))
            step_y = float(rng.uniform(110.0, 440.0))
            g_ids = np.zeros((4, 4), dtype=int)
            for r in range(4):
                for c in range(4):
                    ux = (c - 1.5) * step_x + float(rng.uniform(-55.0, 55.0))
                    uy = (r - 1.5) * step_y + float(rng.uniform(-55.0, 55.0))
                    lx = ux * rx_u + uy * cx_u
                    ly = ux * ry_u + uy * cy_u
                    g_ids[r, c] = _add_node(cx + lx, cy + ly)

            west_port[(tr, tc)] = int(g_ids[1, 0])
            east_port[(tr, tc)] = int(g_ids[1, 3])
            south_port[(tr, tc)] = int(g_ids[0, 2])
            north_port[(tr, tc)] = int(g_ids[3, 2])

            for r in range(4):
                _add_way(
                    [int(g_ids[r, c]) for c in range(4)],
                    {"highway": "secondary" if r == 1 else "residential", "name": f"T{tr}_{tc}_Row{r}"},
                )
            for c in range(4):
                _add_way(
                    [int(g_ids[r, c]) for r in range(4)],
                    {"highway": "secondary" if c == 2 else "residential", "name": f"T{tr}_{tc}_Col{c}"},
                )

            # Unique diagonal shortcut inside each tile (varies start/mid/end by tile seed)
            diag_r = int(rng.integers(0, 2))
            diag_ux = float(rng.uniform(-step_x * 0.6, step_x * 0.6))
            diag_uy = float(rng.uniform(-step_y * 0.6, step_y * 0.6))
            dm = _add_node(cx + diag_ux * rx_u + diag_uy * cx_u, cy + diag_ux * ry_u + diag_uy * cy_u)
            if diag_r == 0:
                _add_way(
                    [int(g_ids[0, 0]), dm, int(g_ids[2, 3])],
                    {"highway": "tertiary", "name": f"T{tr}_{tc}_DiagA"},
                )
            else:
                _add_way(
                    [int(g_ids[3, 0]), dm, int(g_ids[1, 3])],
                    {"highway": "tertiary", "name": f"T{tr}_{tc}_DiagB"},
                )

            # Optional roundabout
            if (tr, tc) in rb_specs:
                rad, spin, rname = rb_specs[(tr, tc)]
                rcx = cx + 520.0
                rcy = cy + 480.0
                n_ring = 10
                ring_ids = []
                for k in range(n_ring):
                    ang = spin * (2.0 * math.pi * k / n_ring)
                    ring_ids.append(_add_node(rcx + rad * math.cos(ang), rcy + rad * math.sin(ang)))
                _add_way(
                    ring_ids + [ring_ids[0]],
                    {"highway": "primary", "junction": "roundabout", "name": rname},
                )
                # Connect 4 arms
                _add_way([int(g_ids[2, 3]), ring_ids[5 if spin > 0 else 5]], {"highway": "primary", "name": f"{rname}_W"})
                _add_way([int(g_ids[3, 3]), ring_ids[2]], {"highway": "primary", "name": f"{rname}_N"})
                ext_e = _add_node(rcx + rad + 220.0, rcy + 15.0)
                ext_s = _add_node(rcx + 20.0, rcy - rad - 220.0)
                _add_way([ring_ids[0], ext_e], {"highway": "primary", "name": f"{rname}_E"})
                _add_way([ring_ids[7], ext_s], {"highway": "primary", "name": f"{rname}_S"})
                rb_meta.append({"tr": tr, "tc": tc, "x": rcx, "y": rcy, "spin": spin, "rad": rad, "name": rname})

            # Optional tunnel
            if (tr, tc) in tun_specs:
                tlen, tname = tun_specs[(tr, tc)]
                tx0 = cx - 0.5 * tlen
                ty0 = cy - 680.0
                tn0 = _add_node(tx0, ty0)
                tn1 = _add_node(tx0 + 0.5 * tlen, ty0 + 4.0)
                tn2 = _add_node(tx0 + tlen, ty0)
                _add_way([int(g_ids[0, 1]), tn0], {"highway": "primary", "name": f"{tname}_App"})
                _add_way([tn0, tn1, tn2], {"highway": "primary", "tunnel": "yes", "name": tname})
                _add_way([tn2, int(g_ids[0, 3])], {"highway": "primary", "name": f"{tname}_Exit"})
                tun_meta.append({"tr": tr, "tc": tc, "x": cx, "y": ty0, "len_m": tlen, "name": tname})

            # Optional sharp hairpin switchback (~135 deg)
            if (tr, tc) in hp_specs:
                sgn, hname = hp_specs[(tr, tc)]
                hx0, hy0 = cx - 520.0, cy - 520.0
                hn0 = _add_node(hx0 - 180.0, hy0)
                hn1 = _add_node(hx0, hy0)
                # Heading East (0); +135 deg goes NW (-x, +y), -135 deg goes SW (-x, -y)
                ang = sgn * math.radians(135.0)
                hn2 = _add_node(hx0 + 210.0 * math.cos(ang), hy0 + 210.0 * math.sin(ang))
                _add_way([hn0, hn1], {"highway": "secondary", "name": f"{hname}_In"})
                _add_way([hn1, hn2], {"highway": "secondary", "name": f"{hname}_Out"})
                _add_way([hn0, int(g_ids[0, 0])], {"highway": "secondary", "name": f"{hname}_Link"})
                hp_meta.append({"tr": tr, "tc": tc, "x": hx0, "y": hy0, "sgn": sgn, "name": hname})

    # Stitch adjacent tiles with arterial corridors (so long 4,000 m routes cross multiple tiles!)
    for tr in range(n_rows):
        for tc in range(n_cols):
            if tc + 1 < n_cols:
                _add_way(
                    [east_port[(tr, tc)], west_port[(tr, tc + 1)]],
                    {"highway": "primary", "name": f"Arterial_EW_{tr}_{tc}"},
                )
            if tr + 1 < n_rows:
                _add_way(
                    [north_port[(tr, tc)], south_port[(tr + 1, tc)]],
                    {"highway": "primary", "name": f"Arterial_NS_{tr}_{tc}"},
                )

    for k, (x, y) in nodes_xy.items():
        lat, lon = enu_to_latlon(x, y, ORIGIN_LAT, ORIGIN_LON)
        elements.insert(0, {"type": "node", "id": k, "lat": float(lat), "lon": float(lon)})

    lats = [e["lat"] for e in elements if e["type"] == "node"]
    lons = [e["lon"] for e in elements if e["type"] == "node"]
    bbox = (min(lats), min(lons), max(lats), max(lons))

    graph = build_road_graph_from_overpass_json(
        payload={"elements": elements},
        name="Synthetic 15x15km City",
        cache_key="synth_15x15_city",
        origin_lat=ORIGIN_LAT,
        origin_lon=ORIGIN_LON,
        bbox=bbox,
        radius_km=10.5,
    )
    meta = {
        "roundabouts": rb_meta,
        "tunnels": tun_meta,
        "hairpins": hp_meta,
        "pitch_x": pitch_x,
        "pitch_y": pitch_y,
    }
    return graph, meta


def _simulate_route_from_edge(
    graph: RoadGraph,
    start_edge: int,
    target_dist_m: float,
    min_turns: int,
    seed: int,
    trim_to_target: bool = False,
) -> dict[str, Any]:
    """Sample a legal connected route starting at a chosen edge (crosses tiles when long)."""
    rng = np.random.default_rng(seed)
    edges = [int(start_edge)]
    visited_undir = {
        min(start_edge, int(graph.edge_rev[start_edge]))
        if graph.edge_rev[start_edge] >= 0
        else start_edge
    }
    total_m = float(graph.edge_length[start_edge])
    turn_count = 0
    cur_e = int(start_edge)

    while total_m < target_dist_m and len(edges) < 120:
        v = int(graph.edge_v[cur_e])
        outs = graph.node_out_edges[int(graph.node_out_offsets[v]) : int(graph.node_out_offsets[v + 1])]
        rev_e = int(graph.edge_rev[cur_e])
        cur_h = float(graph.edge_end_heading[cur_e])
        cands = []
        weights = []
        for ne_np in outs:
            ne = int(ne_np)
            if ne == rev_e or ne == cur_e or graph.is_transition_forbidden(cur_e, ne):
                continue
            undir = min(ne, int(graph.edge_rev[ne])) if graph.edge_rev[ne] >= 0 else ne
            if undir in visited_undir:
                continue
            dt = float(((float(graph.edge_start_heading[ne]) - cur_h) + math.pi) % (2.0 * math.pi) - math.pi)
            if abs(dt) > math.radians(150.0):
                continue
            cands.append((ne, dt))
            is_turn = abs(dt) >= math.radians(28.0)
            w = 2.5 if (is_turn and turn_count < min_turns) else 1.0
            if target_dist_m > 2500.0 and graph.edge_highways[ne] == "primary":
                w *= 2.0
            elif target_dist_m < 1500.0 and graph.edge_length[ne] > 600.0:
                w *= 0.15
            weights.append(w)
        if not cands:
            break
        probs = np.array(weights, dtype=np.float64)
        probs /= probs.sum()
        nxt, dt = cands[int(rng.choice(len(cands), p=probs))]
        if abs(dt) >= math.radians(28.0):
            turn_count += 1
        edges.append(nxt)
        visited_undir.add(min(nxt, int(graph.edge_rev[nxt])) if graph.edge_rev[nxt] >= 0 else nxt)
        total_m += float(graph.edge_length[nxt])
        cur_e = nxt

    gt_x_list: list[float] = []
    gt_y_list: list[float] = []
    gt_rb_list: list[int] = []
    gt_tun_list: list[int] = []
    for eid in edges:
        p0 = int(graph.edge_pt_offsets[eid])
        p1 = int(graph.edge_pt_offsets[eid + 1])
        rb = int(graph.edge_is_roundabout[eid])
        tun = int(graph.edge_is_tunnel[eid])
        for p in range(p0, p1):
            px, py = float(graph.pts_x[p]), float(graph.pts_y[p])
            if gt_x_list and math.hypot(px - gt_x_list[-1], py - gt_y_list[-1]) < 0.5:
                continue
            gt_x_list.append(px)
            gt_y_list.append(py)
            gt_rb_list.append(rb)
            gt_tun_list.append(tun)

    gt_x = np.array(gt_x_list, dtype=np.float64)
    gt_y = np.array(gt_y_list, dtype=np.float64)
    ds = np.hypot(np.diff(gt_x), np.diff(gt_y))
    cum_s = np.concatenate(([0.0], np.cumsum(ds)))
    if trim_to_target and cum_s[-1] > target_dist_m:
        cut = int(np.searchsorted(cum_s, target_dist_m, side="right"))
        cut = max(3, min(len(gt_x), cut))
        gt_x = gt_x[:cut]
        gt_y = gt_y[:cut]
        gt_rb_list = gt_rb_list[:cut]
        gt_tun_list = gt_tun_list[:cut]
        ds = np.hypot(np.diff(gt_x), np.diff(gt_y))
        cum_s = np.concatenate(([0.0], np.cumsum(ds)))
    dist_m = float(cum_s[-1])

    from scipy.ndimage import gaussian_filter1d

    dt = 0.2
    s_dense = np.linspace(0.0, dist_m, max(12, int(dist_m / 2.0)) + 1)
    xd = gaussian_filter1d(np.interp(s_dense, cum_s, gt_x), sigma=2.5, mode="nearest")
    yd = gaussian_filter1d(np.interp(s_dense, cum_s, gt_y), sigma=2.5, mode="nearest")
    hd_unw = np.unwrap(np.arctan2(np.gradient(yd), np.gradient(xd)))
    curv = np.abs(np.gradient(hd_unw, s_dense))

    base_speed = float(rng.uniform(10.0, 14.0))
    s_cur = 0.0
    t_cur = 0.0
    ts_list = [0.0]
    s_list = [0.0]
    spd_list: list[float] = []
    while s_cur < dist_m - 1.0 and len(ts_list) < 2500:
        c_here = float(np.interp(s_cur, s_dense, curv))
        v_here = max(4.5, base_speed / (1.0 + 18.0 * c_here))
        spd_list.append(v_here)
        s_cur = min(dist_m, s_cur + v_here * dt)
        t_cur += dt
        ts_list.append(t_cur)
        s_list.append(s_cur)
    spd_list.append(spd_list[-1] if spd_list else base_speed)

    timestamps = np.array(ts_list, dtype=np.float64)
    s_traj = np.array(s_list, dtype=np.float64)
    speed = np.array(spd_list, dtype=np.float64)
    yaw_rate = np.gradient(np.interp(s_traj, s_dense, hd_unw), dt)
    rb_traj = (np.interp(s_traj, cum_s, np.array(gt_rb_list, dtype=np.float64)) > 0.5).astype(np.uint8)
    tun_traj = (np.interp(s_traj, cum_s, np.array(gt_tun_list, dtype=np.float64)) > 0.5).astype(np.uint8)

    edge_tiles = graph.get_edge_tiles()
    gt_tiles = {int(edge_tiles[e]) for e in edges}
    return {
        "edge_ids": edges,
        "gt_tiles": gt_tiles,
        "total_dist_m": dist_m,
        "turn_count": turn_count,
        "timestamps": timestamps,
        "speed_m_s": speed,
        "yaw_rate_rad_s": yaw_rate,
        "is_roundabout": rb_traj,
        "is_tunnel": tun_traj,
    }


def _route_with_bias_and_noise(route: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    noisy_speed = np.maximum(0.0, route["speed_m_s"] * 1.20 + rng.normal(0.0, 0.35, len(route["speed_m_s"])))
    noisy_yaw = route["yaw_rate_rad_s"] + rng.normal(0.0, math.radians(4.0), len(route["yaw_rate_rad_s"]))
    return build_motion_steps(
        route["timestamps"],
        noisy_speed,
        noisy_yaw,
        is_roundabout=route["is_roundabout"],
        is_tunnel=route["is_tunnel"],
    )


def _find_nearest_tile_id(graph: RoadGraph, x: float, y: float) -> int:
    mid_x = 0.5 * (graph.node_x[graph.edge_u] + graph.node_x[graph.edge_v])
    mid_y = 0.5 * (graph.node_y[graph.edge_u] + graph.node_y[graph.edge_v])
    best_e = int(np.argmin((mid_x - x) ** 2 + (mid_y - y) ** 2))
    return int(graph.get_edge_tiles()[best_e])


@pytest.fixture(scope="module")
def city_and_index() -> tuple[RoadGraph, dict[str, Any], HybridRegionIndex]:
    graph, meta = _build_multitile_synthetic_city()
    idx = HybridRegionIndex.build(graph)
    return graph, meta, idx


def test_multitile_city_dimensions_and_index_invariants(
    city_and_index: tuple[RoadGraph, dict[str, Any], HybridRegionIndex],
) -> None:
    graph, _meta, idx = city_and_index
    span_x = float(np.max(graph.node_x) - np.min(graph.node_x))
    span_y = float(np.max(graph.node_y) - np.min(graph.node_y))
    assert span_x >= 12_000.0 and span_y >= 12_000.0
    assert idx.n_tiles >= 30
    assert len(idx.tp_keys) > 50
    assert len(idx.corridor_vecs) > 50
    assert len(idx.rb_tile_id) >= 6
    assert len(idx.hp_tile_id) >= 3
    assert len(idx.tun_tile_id) >= 2

    # Channel B invariants: strictly sorted unique tile_ids per posting + exact IDF formula
    for slot in range(len(idx.tp_keys)):
        o0 = int(idx.tp_offsets[slot])
        o1 = int(idx.tp_offsets[slot + 1])
        post = idx.tp_postings[o0:o1]
        assert len(post) >= 1
        if len(post) > 1:
            assert np.all(np.diff(post.astype(np.int64)) > 0)
        expected_idf = math.log((idx.n_tiles + 1.0) / (len(post) + 1.0))
        assert math.isclose(float(idx.tp_idf[slot]), expected_idf, rel_tol=1e-5, abs_tol=1e-5)

    # Key packing equivalence Python <-> Numba
    for t1, t2, d in [(25.0, -90.0, 25.0), (-135.0, 120.0, 400.0), (88.0, 44.0, 1200.0)]:
        k_py = _pack_turn_pair_key(_quantize_angle_bin(t1), _quantize_angle_bin(t2), _quantize_dist_bin(d))
        k_nb = int(_pack_tp_key_nb(t1, t2, d))
        assert k_py == k_nb
        assert 0 <= k_nb < TP_TOTAL_KEYS

    # Channel C vectors must be L2-normalized float32
    norms = np.linalg.norm(idx.corridor_vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_multitile_retrieval_recall_with_noise_and_speed_bias(
    city_and_index: tuple[RoadGraph, dict[str, Any], HybridRegionIndex],
) -> None:
    graph, _meta, idx = city_and_index
    edge_tiles = graph.get_edge_tiles()

    # Sample 10 routes with >= 5 turns across 10 distinct tiles spread over the ~15x15 km grid
    all_tiles = sorted(int(t) for t in idx.unique_tiles.tolist())
    sampled_routes: list[tuple[int, dict[str, Any]]] = []
    # Spread start order evenly across all tiles and keep the first 10 distinct tiles with a valid 5+-turn route
    order_indices = [(k * 11) % len(all_tiles) for k in range(len(all_tiles))]
    for i, t_idx in enumerate(order_indices):
        if len(sampled_routes) >= 10:
            break
        tid = all_tiles[t_idx]
        cand_edges = np.where(
            (edge_tiles == tid) & (graph.edge_length >= 60.0) & (graph.edge_length <= 500.0)
        )[0]
        if len(cand_edges) == 0:
            continue
        route = None
        for attempt in range(min(80, len(cand_edges) * 4)):
            se = int(cand_edges[(attempt * 5 + i * 3) % len(cand_edges)])
            r = _simulate_route_from_edge(
                graph, se, target_dist_m=1600.0, min_turns=5, seed=2000 + i * 41 + attempt
            )
            if r["total_dist_m"] >= 650.0 and r["turn_count"] >= 5:
                route = r
                break
        if route is not None:
            sampled_routes.append((tid, route))
    assert len(sampled_routes) == 10

    top1_tile_hits = 0
    top5_tile_hits = 0
    top5_corridor_hits = 0
    top5_subgraph_hits = 0
    query_times_ms: list[float] = []

    for i, (_tid, route) in enumerate(sampled_routes):
        motion = _route_with_bias_and_noise(route, seed=9000 + i)
        t0 = time.perf_counter()
        qres = idx.query_tiles(motion, top_tiles=80)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        query_times_ms.append(dt_ms)

        gt_tiles = route["gt_tiles"]
        if qres["tiles"][0] in gt_tiles:
            top1_tile_hits += 1
        if any(t in gt_tiles for t in qres["tiles"][:5]):
            top5_tile_hits += 1

        corridors = idx.retrieve_corridors(graph, motion, max_corridors=5, max_edges_per_corridor=18000)
        assert len(corridors) >= 1
        required_keys = {
            "corridor_rank",
            "rrf_score",
            "seed_tiles",
            "halo_rings",
            "num_edges",
            "center_lat",
            "center_lon",
            "subgraph",
            "channel_breakdown",
        }
        assert required_keys.issubset(corridors[0].keys())
        if any(t in gt_tiles for c in corridors[:5] for t in c["seed_tiles"]):
            top5_corridor_hits += 1
        if any(
            c["subgraph"].edge_tile_id is not None
            and any(t in gt_tiles for t in np.unique(c["subgraph"].edge_tile_id).tolist())
            for c in corridors[:5]
        ):
            top5_subgraph_hits += 1

    tile_recall = top5_tile_hits / 10.0
    corr_recall = top5_corridor_hits / 10.0
    sub_recall = top5_subgraph_hits / 10.0
    median_q_ms = float(np.median(query_times_ms))
    print(
        f"\n[retrieval] N_edges={graph.num_edges} N_tiles={idx.n_tiles} "
        f"build={idx.build_time_ms:.1f}ms median_query={median_q_ms:.2f}ms "
        f"Top1_tile={top1_tile_hits}/10 Top5_tile={top5_tile_hits}/10 "
        f"Top5_corr={top5_corridor_hits}/10 Top5_sub={top5_subgraph_hits}/10"
    )
    assert tile_recall >= 0.90, f"Expected Top-5 tile recall >= 90%, got {top5_tile_hits}/10"
    assert corr_recall >= 0.90, f"Expected Top-5 corridor recall >= 90%, got {top5_corridor_hits}/10"
    assert sub_recall >= 0.90, f"Expected Top-5 subgraph recall >= 90%, got {top5_subgraph_hits}/10"


def test_dynamic_halo_scaling_short_vs_long(
    city_and_index: tuple[RoadGraph, dict[str, Any], HybridRegionIndex],
) -> None:
    graph, _meta, idx = city_and_index

    assert compute_dynamic_halo_rings(400.0, graph.tile_deg, graph.origin_lat) == 1
    assert compute_dynamic_halo_rings(4000.0, graph.tile_deg, graph.origin_lat) == 4

    # Pick a short route (~400 m) and a long multi-tile route (>= 3,500 m)
    interior = np.where(
        (np.array([h == "secondary" for h in graph.edge_highways]))
        & (graph.edge_length >= 150.0)
        & (graph.edge_length <= 320.0)
    )[0]
    short_route = None
    for idx_i in interior:
        r = _simulate_route_from_edge(
            graph, int(idx_i), target_dist_m=420.0, min_turns=1, seed=42, trim_to_target=True
        )
        if 350.0 <= r["total_dist_m"] <= 500.0:
            short_route = r
            break
    assert short_route is not None

    long_route = None
    for k_i, se in enumerate(np.where(graph.edge_length >= 150.0)[0][::13]):
        r = _simulate_route_from_edge(graph, int(se), target_dist_m=4200.0, min_turns=5, seed=100 + k_i)
        if r["total_dist_m"] >= 3500.0:
            long_route = r
            break
    assert long_route is not None
    assert 350.0 <= short_route["total_dist_m"] <= 500.0
    assert long_route["total_dist_m"] >= 3500.0

    short_motion = build_motion_steps(
        short_route["timestamps"], short_route["speed_m_s"], short_route["yaw_rate_rad_s"]
    )
    long_motion = build_motion_steps(
        long_route["timestamps"], long_route["speed_m_s"], long_route["yaw_rate_rad_s"]
    )

    short_corrs = idx.retrieve_corridors(graph, short_motion, max_corridors=3)
    long_corrs = idx.retrieve_corridors(graph, long_motion, max_corridors=3)

    assert short_corrs[0]["halo_rings"] == 1
    assert long_corrs[0]["halo_rings"] >= 3
    assert long_corrs[0]["halo_rings"] > short_corrs[0]["halo_rings"]
    assert long_corrs[0]["num_edges"] >= short_corrs[0]["num_edges"]


def test_save_load_roundtrip_and_query_speed(
    city_and_index: tuple[RoadGraph, dict[str, Any], HybridRegionIndex],
    tmp_path,
) -> None:
    graph, _meta, _idx = city_and_index
    cache_dir = tmp_path / "idx_cache"

    idx1 = HybridRegionIndex.build_or_load(graph, index_cache_dir=cache_dir)
    assert not idx1.loaded_from_cache
    cache_file = cache_dir / f"{graph.cache_key}.dgidx.npz"
    assert cache_file.exists()

    idx2 = HybridRegionIndex.build_or_load(graph, index_cache_dir=cache_dir)
    assert idx2.loaded_from_cache
    for field in ("tt_keys", "tt_offsets", "tt_postings", "tt_idf", "tile_turn_count", "turn_masks"):
        np.testing.assert_array_equal(getattr(idx1, field), getattr(idx2, field))

    route = _simulate_route_from_edge(graph, 50, target_dist_m=950.0, min_turns=4, seed=123)
    motion = _route_with_bias_and_noise(route, seed=456)

    q1 = idx1.query_tiles(motion, top_tiles=40)
    # Warm query timing check after reload
    _ = idx2.query_tiles(motion, top_tiles=40)
    t0 = time.perf_counter()
    q2 = idx2.query_tiles(motion, top_tiles=40)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[cache] file={cache_file.stat().st_size / 1024:.1f}KB reload={idx2.build_time_ms:.2f}ms warm_query={warm_ms:.2f}ms")

    assert q1["tiles"] == q2["tiles"]
    assert np.allclose(q1["scores"], q2["scores"], atol=1e-6)
    assert q1["channel_scores"] == q2["channel_scores"]
    assert warm_ms < 30.0

    # Pre-triple caches are rejected even when the graph identity still matches.
    np.savez(cache_file, schema_version=np.array([1]), num_edges=np.array([graph.num_edges]))
    assert HybridRegionIndex.load(graph, cache_dir) is None

    # Corrupt cache triggers clean rebuild
    cache_file.write_bytes(b"corrupt")
    idx3 = HybridRegionIndex.build_or_load(graph, index_cache_dir=cache_dir)
    assert not idx3.loaded_from_cache
    assert idx3.n_tiles == idx1.n_tiles


def test_channel_a_anchors_and_driving_side_bonus(
    city_and_index: tuple[RoadGraph, dict[str, Any], HybridRegionIndex],
) -> None:
    graph, meta, idx = city_and_index

    # 1) Roundabout soft driving-side bonus: RHT favors CCW, LHT favors CW
    ccw_rb = next(r for r in meta["roundabouts"] if r["spin"] == 1)
    cw_rb = next(r for r in meta["roundabouts"] if r["spin"] == -1)
    ccw_tid = _find_nearest_tile_id(graph, ccw_rb["x"], ccw_rb["y"])
    cw_tid = _find_nearest_tile_id(graph, cw_rb["x"], cw_rb["y"])

    # Synthetic roundabout trajectory: 160 deg CCW loop over ~110 m
    ds = np.full(20, 8.0, dtype=np.float32)
    dh = np.zeros(20, dtype=np.float32)
    rb = np.zeros(20, dtype=np.float32)
    tun = np.zeros(20, dtype=np.float32)
    dh[4:14] = math.radians(16.0)
    dh[3] = math.radians(-12.0)
    dh[14] = math.radians(-12.0)
    rb[4:14] = 1.0
    motion_rb = {"step_ds": ds, "step_dtheta": dh, "step_rb": rb, "step_tun": tun, "detected_turns": [], "total_dist_m": 160.0}

    q_rht = idx.query_tiles(motion_rb, top_tiles=idx.n_tiles, driving_side_hint="RHT")
    q_lht = idx.query_tiles(motion_rb, top_tiles=idx.n_tiles, driving_side_hint="LHT")
    assert q_rht["channel_scores"][ccw_tid]["A"] > q_lht["channel_scores"][ccw_tid]["A"]
    assert q_lht["channel_scores"][cw_tid]["A"] > q_rht["channel_scores"][cw_tid]["A"]

    # 2) Sharp hairpin (>= 115 deg) boosts matching hairpin tile via Channel A
    hp_left = next(h for h in meta["hairpins"] if h["sgn"] == 1)
    hp_tid = _find_nearest_tile_id(graph, hp_left["x"], hp_left["y"])
    motion_hp = {
        "step_ds": np.full(16, 8.0, dtype=np.float32),
        "step_dtheta": np.zeros(16, dtype=np.float32),
        "step_rb": np.zeros(16, dtype=np.float32),
        "step_tun": np.zeros(16, dtype=np.float32),
        "detected_turns": [{"step": 8, "angle_deg": 134.0, "direction": "LEFT"}],
        "total_dist_m": 128.0,
    }
    q_hp = idx.query_tiles(motion_hp, top_tiles=idx.n_tiles)
    assert q_hp["query_stats"]["hairpins"] == 1
    assert q_hp["channel_scores"][hp_tid]["A"] > 0.12

    # 3) Tunnel interval ranks matching-length tunnel tile ahead of mismatched tunnel tile
    short_tun = min(meta["tunnels"], key=lambda t: t["len_m"])
    long_tun = max(meta["tunnels"], key=lambda t: t["len_m"])
    short_tid = _find_nearest_tile_id(graph, short_tun["x"], short_tun["y"])
    long_tid = _find_nearest_tile_id(graph, long_tun["x"], long_tun["y"])

    n_tun = 82  # 82 * 8 m = 656 m tunnel
    motion_tun = {
        "step_ds": np.full(n_tun + 10, 8.0, dtype=np.float32),
        "step_dtheta": np.zeros(n_tun + 10, dtype=np.float32),
        "step_rb": np.zeros(n_tun + 10, dtype=np.float32),
        "step_tun": np.concatenate([np.zeros(5), np.ones(n_tun), np.zeros(5)]).astype(np.float32),
        "detected_turns": [],
        "total_dist_m": float((n_tun + 10) * 8.0),
    }
    q_tun = idx.query_tiles(motion_tun, top_tiles=idx.n_tiles)
    assert q_tun["query_stats"]["tunnels"] == 1
    assert q_tun["channel_scores"][long_tid]["A"] > q_tun["channel_scores"][short_tid]["A"]


def test_max_edges_cap_and_low_turn_fallback(
    city_and_index: tuple[RoadGraph, dict[str, Any], HybridRegionIndex],
) -> None:
    graph, _meta, idx = city_and_index

    # Zero-turn gentle curve query still works cleanly via Channel C
    ds = np.full(45, 8.0, dtype=np.float32)
    dh = np.full(45, math.radians(0.6), dtype=np.float32)
    motion_curve = {
        "step_ds": ds,
        "step_dtheta": dh,
        "step_rb": np.zeros(45, dtype=np.float32),
        "step_tun": np.zeros(45, dtype=np.float32),
        "detected_turns": [],
        "total_dist_m": 360.0,
    }
    corrs = idx.retrieve_corridors(graph, motion_curve, max_corridors=3, max_edges_per_corridor=120)
    assert len(corrs) >= 1
    for c in corrs:
        assert c["num_edges"] <= 120
        assert c["subgraph"].num_edges == c["num_edges"]
        assert set(c["seed_tiles"]) <= set(c["subgraph"].get_edge_tiles())


def test_connected_turn_triples_require_legal_links_and_ignore_scale():
    # Three turns with a straight intermediate junction on the first leg.
    points = [(0, 0), (50, 0), (50, 40), (50, 100), (250, 100), (250, 150)]
    elements = []
    for i, (x, y) in enumerate(points, 1):
        lat, lon = enu_to_latlon(x, y, ORIGIN_LAT, ORIGIN_LON)
        elements.append(dict(type="node", id=i, lat=float(lat), lon=float(lon)))
        if i > 1:
            elements.append(dict(type="way", id=100 + i, nodes=[i - 1, i],
                                 tags={"highway": "secondary", "oneway": "yes"}))
    graph = build_road_graph_from_overpass_json(
        {"elements": elements}, "Turns", "turns", ORIGIN_LAT, ORIGIN_LON,
        (38.71, -9.15, 38.74, -9.12), 1.0,
    )
    index = HybridRegionIndex.build(graph)
    key = _pack_tt_key_nb(90.0, -90.0, 90.0, 100.0, 200.0)
    assert index.tt_keys.tolist() == [key]
    assert int(index.tile_turn_count.sum()) == 3
    turns = [dict(step=i, angle_deg=a) for i, a in [(1, 90), (11, -90), (31, 90)]]
    scores = []
    for scale in (0.63, 1.0, 1.85):
        score, count = index._score_channel_b2({"step_ds": np.full(34, 10.0 * scale), "detected_turns": turns})
        assert count == 1 and score.max() > 0
        scores.append(score)
    np.testing.assert_allclose(scores[0], scores[1])
    np.testing.assert_allclose(scores[1], scores[2])

    # Forbid the straight continuation, leaving all three junction angles intact.
    graph.forbidden_from = np.array([1], dtype=np.int32)
    graph.forbidden_to = np.array([2], dtype=np.int32)
    graph._forbidden_packed = None
    assert len(HybridRegionIndex.build(graph).tt_keys) == 0


def test_curved_pivot_without_a_junction():
    from driftgeist.matcher import _curve_pivots

    # Uneven OSM spacing, with the turn swept over 90 m.
    arc = np.array([0, 10, 25, 30, 45, 50, 55, 65, 75, 90, 100], np.float32)
    headings = np.deg2rad(170.0 + arc * 0.9)
    wrapped = np.arctan2(np.sin(headings), np.cos(headings))
    offsets = np.array([0, len(arc)], np.int32)
    hits = _curve_pivots(math.pi / 2, 0.35, offsets, arc, wrapped)
    assert any(35 <= arc[p] <= 65 and turn > 1.25 for _, p, turn in hits)
    assert not _curve_pivots(-math.pi / 2, 0.35, offsets, arc, wrapped)
    assert not _curve_pivots(math.pi / 2, 0.35, offsets, arc * 4, wrapped)
    assert not _curve_pivots(0.55, 0.6, offsets, arc, np.zeros_like(wrapped))


def test_absolute_fit_cannot_be_overruled_by_a_single_winning_corridor():
    good = dict(heading_mae=math.radians(5), rel_shape_err=0.05, stage3_score=-12,
                coverage_ratio=1.0, bend_rms_deg=2.0)
    assert _can_pinpoint(good, 0.02, 1.0, 0.98, 5)
    for key, value in (("heading_mae", math.radians(13)), ("rel_shape_err", 0.10),
                       ("coverage_ratio", 0.94), ("stage3_score", -35), ("bend_rms_deg", 6.0)):
        weak = {**good, key: value}
        assert not _can_pinpoint(weak, 0.001, 1.0, 0.999, 5)
        assert _null_probability(weak, 477406) > _null_probability(good, 477406)
    assert _null_probability(good, 477406) > _null_probability(good, 5000)
    assert not _can_pinpoint(good, 0.12, 1.0, 0.88, 5)
    assert not _can_pinpoint(good, 0.01, 1.31, 0.98, 5)
    assert not _can_pinpoint(good, 0.01, 1.0, 0.79, 5)
    assert not _can_pinpoint(good, 0.01, 1.0, 0.99, 0)


def test_blind_country_recall_and_cross_country_abstention(monkeypatch):
    """Run on local compiled shards only. No fetching or production cache writes."""
    from driftgeist import server

    root = Path(__file__).resolve().parents[1] / "cache" / "shards"
    regions = ("karlsruhe-regbez", "luxembourg")
    if not all((root / region / "manifest.json").is_file() for region in regions):
        pytest.skip("Requires the two local country benchmark shards")
    negatives = []
    for region in regions:
        graph = RoadGraph.load_shard(root / region)
        monkeypatch.setattr(server.state, "active_graph", graph)
        monkeypatch.setattr(server.state, "active_index", HybridRegionIndex.build(graph))
        hits = locks = 0
        for i in range(5):
            seed = 1000 + 37 * i
            route = graph.sample_realistic_route(min_length_m=680, max_length_m=1150, min_turns=4, seed=seed)
            rng = np.random.default_rng(seed + 77)
            speed = route["speed_m_s"]
            noisy = np.where(speed > 0.25, np.maximum(0.0, 1.15 * speed + rng.normal(0, 0.35, len(speed))), 0.0)
            yaw = route["yaw_rate_rad_s"] + rng.normal(0, math.radians(3.5), len(speed))
            args = (route["timestamps"], noisy, yaw, route["is_roundabout"], route["is_tunnel"])
            if region == regions[0] and i < 3:
                negatives.append((seed, args))
            result = server._match_on_graph_smart(graph, *args, seed=seed)
            hit = False
            if result["candidates"]:
                best = result["candidates"][0]
                ev = evaluate_route_match_error(graph, route["gt_x"], route["gt_y"], best)
                hit = ev["endpoint_error_m"] <= 35.0 and ev["directed_overlap_pct"] >= 85.0
                assert 0.0 <= best["rel_shape_err"]
                if hit:
                    assert set(route["edge_ids"]).intersection(best["edge_ids"])
            hits += int(hit)
            if result["status_v2"] == "PINPOINT_LOCK":
                assert hit, (region, seed, result["calibration"])
                locks += 1
        assert hits >= 4 and locks >= 2, (region, hits, locks)
    for seed, args in negatives:
        result = server._match_on_graph_smart(graph, *args, seed=seed)
        assert result["status_v2"] != "PINPOINT_LOCK", (seed, result["calibration"])
