"""Global OpenStreetMap road-network loader, ENU metric projector, and compact CSR cache.

Coordinate & angle conventions (strictly enforced across DRIFTGEIST):
  * Local ENU meters relative to ``(origin_lat, origin_lon)``:
      +x = East (meters), +y = North (meters)
  * Heading angle ``theta = atan2(dy, dx)`` in ``[-pi, pi]``:
      0 = East, +pi/2 = North, pi = West, -pi/2 = South
  * Signed turn angle ``dtheta = wrap_angle(theta_after - theta_before)``:
      +dtheta = LEFT turn (counterclockwise)
      -dtheta = RIGHT turn (clockwise)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests

EARTH_RADIUS_M = 6371008.8
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "maps"
SAMPLE_STEP_M = 5.0

OVERPASS_MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
)

DRIVABLE_HIGHWAY_REGEX = (
    "^(motorway|trunk|primary|secondary|tertiary|unclassified|"
    "residential|living_street|service|motorway_link|trunk_link|"
    "primary_link|secondary_link|tertiary_link)$"
)

SKIP_SERVICE_SUBTYPES = frozenset(
    {"parking_aisle", "driveway", "emergency_access", "alley", "drive-through"}
)

# Instant zero-network lookup for popular global test cities (any other city uses Nominatim)
BUILTIN_CITIES: dict[str, tuple[float, float, str]] = {
    "lisbon": (38.7223, -9.1393, "Lisbon, Portugal"),
    "lisboa": (38.7223, -9.1393, "Lisbon, Portugal"),
    "porto": (41.1579, -8.6291, "Porto, Portugal"),
    "tokyo": (35.6762, 139.6503, "Tokyo, Japan"),
    "shibuya": (35.6595, 139.7004, "Shibuya, Tokyo, Japan"),
    "london": (51.5074, -0.1278, "London, United Kingdom"),
    "paris": (48.8566, 2.3522, "Paris, France"),
    "karlsruhe": (49.0069, 8.4037, "Karlsruhe, Germany"),
    "san francisco": (37.7749, -122.4194, "San Francisco, USA"),
    "new york": (40.7306, -73.9866, "New York, USA"),
    "sao paulo": (-23.5505, -46.6333, "São Paulo, Brazil"),
    "são paulo": (-23.5505, -46.6333, "São Paulo, Brazil"),
    "sydney": (-33.8688, 151.2093, "Sydney, Australia"),
    "singapore": (1.3521, 103.8198, "Singapore"),
    "amsterdam": (52.3676, 4.9041, "Amsterdam, Netherlands"),
    "zurich": (47.3769, 8.5417, "Zurich, Switzerland"),
    "madrid": (40.4168, -3.7038, "Madrid, Spain"),
    "seoul": (37.5665, 126.9780, "Seoul, South Korea"),
}

USER_AGENT = "DriftGeist/0.1 (local-osint-research; +https://github.com/driftgeist)"


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians cleanly into ``[-pi, pi]``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def latlon_to_enu(
    lat: np.ndarray | float,
    lon: np.ndarray | float,
    origin_lat: float,
    origin_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert WGS84 lat/lon to local ENU meters ``(x_east, y_north)``."""
    cos_lat = math.cos(math.radians(origin_lat))
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    x = np.radians(lon_arr - origin_lon) * EARTH_RADIUS_M * cos_lat
    y = np.radians(lat_arr - origin_lat) * EARTH_RADIUS_M
    return x, y


def enu_to_latlon(
    x: np.ndarray | float,
    y: np.ndarray | float,
    origin_lat: float,
    origin_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert local ENU meters ``(x_east, y_north)`` back to WGS84 ``(lat, lon)``."""
    cos_lat = max(math.cos(math.radians(origin_lat)), 1e-6)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    lat = origin_lat + np.degrees(y_arr / EARTH_RADIUS_M)
    lon = origin_lon + np.degrees(x_arr / (EARTH_RADIUS_M * cos_lat))
    return lat, lon


def geocode_place(query: str, timeout: float = 12.0) -> tuple[float, float, str]:
    """Resolve any place name on Earth to ``(lat, lon, display_name)``."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Place query cannot be empty.")

    # Direct "lat, lon" coordinate input
    coord_match = re.match(
        r"^\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*$",
        cleaned,
    )
    if coord_match:
        lat = float(coord_match.group(1))
        lon = float(coord_match.group(2))
        if not (-85.0 <= lat <= 85.0 and -180.0 <= lon <= 180.0):
            raise ValueError(f"Coordinates out of range: {lat}, {lon}")
        return lat, lon, f"{lat:.4f}, {lon:.4f}"

    key = cleaned.lower()
    if key in BUILTIN_CITIES:
        return BUILTIN_CITIES[key]

    resp = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": cleaned, "format": "json", "limit": 1},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    resp.raise_for_status()
    items = resp.json()
    if not items:
        raise ValueError(f"Could not find location '{cleaned}' on OpenStreetMap.")
    top = items[0]
    return float(top["lat"]), float(top["lon"]), str(top.get("display_name", cleaned))


def compute_bbox(center_lat: float, center_lon: float, radius_km: float) -> tuple[float, float, float, float]:
    """Compute ``(south, west, north, east)`` WGS84 bounding box around a center point."""
    radius_m = float(np.clip(radius_km, 0.5, 25.0)) * 1000.0
    dlat = math.degrees(radius_m / EARTH_RADIUS_M)
    cos_lat = max(math.cos(math.radians(center_lat)), 0.05)
    dlon = math.degrees(radius_m / (EARTH_RADIUS_M * cos_lat))
    return (
        center_lat - dlat,
        center_lon - dlon,
        center_lat + dlat,
        center_lon + dlon,
    )


def _resample_polyline(
    xs: np.ndarray,
    ys: np.ndarray,
    step_m: float = SAMPLE_STEP_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Resample an ENU polyline at approximately ``step_m`` intervals with segment headings."""
    dx = np.diff(xs)
    dy = np.diff(ys)
    seg_lens = np.hypot(dx, dy)
    keep = seg_lens > 1e-3
    if not np.any(keep):
        return (
            xs[:1].astype(np.float32),
            ys[:1].astype(np.float32),
            np.zeros(1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            0.0,
        )

    # Filter out duplicate consecutive points cleanly
    clean_x = np.concatenate(([xs[0]], xs[1:][keep]))
    clean_y = np.concatenate(([ys[0]], ys[1:][keep]))
    seg_lens = seg_lens[keep]
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_s[-1])

    n_steps = max(1, int(round(total_len / step_m)))
    sample_s = np.linspace(0.0, total_len, n_steps + 1, dtype=np.float64)
    rx = np.interp(sample_s, cum_s, clean_x)
    ry = np.interp(sample_s, cum_s, clean_y)

    # Tangent heading per sample point (forward difference, last point inherits final segment)
    rdx = np.diff(rx)
    rdy = np.diff(ry)
    seg_h = np.arctan2(rdy, rdx)
    rh = np.empty(len(rx), dtype=np.float64)
    rh[:-1] = seg_h
    rh[-1] = seg_h[-1]

    return (
        rx.astype(np.float32),
        ry.astype(np.float32),
        sample_s.astype(np.float32),
        rh.astype(np.float32),
        total_len,
    )


@dataclass
class RoadGraph:
    """Compact vectorized directed road network ready for Numba particle filtering."""

    name: str
    cache_key: str
    origin_lat: float
    origin_lon: float
    bbox: tuple[float, float, float, float]  # (south, west, north, east)
    radius_km: float

    # Nodes (junctions): shape (N_nodes,)
    node_x: np.ndarray
    node_y: np.ndarray
    # CSR outgoing directed edges per node: node_out_offsets shape (N_nodes + 1,)
    node_out_offsets: np.ndarray
    node_out_edges: np.ndarray

    # Directed edges: shape (N_edges,)
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_rev: np.ndarray  # reverse directed edge id or -1 if oneway
    edge_length: np.ndarray
    edge_start_heading: np.ndarray
    edge_end_heading: np.ndarray
    edge_is_roundabout: np.ndarray  # uint8
    edge_is_tunnel: np.ndarray  # uint8
    edge_is_bridge: np.ndarray  # uint8
    edge_oneway: np.ndarray  # uint8

    # Flattened resampled polyline points across all edges
    edge_pt_offsets: np.ndarray  # shape (N_edges + 1,)
    pts_x: np.ndarray
    pts_y: np.ndarray
    pts_s: np.ndarray
    pts_heading: np.ndarray

    # Human-readable metadata per edge
    edge_names: list[str]
    edge_highways: list[str]

    @property
    def num_nodes(self) -> int:
        return int(len(self.node_x))

    @property
    def num_edges(self) -> int:
        return int(len(self.edge_u))

    @property
    def total_road_km(self) -> float:
        # Count two-way roads once, one-way roads once
        oneway_m = float(np.sum(self.edge_length[self.edge_rev < 0]))
        twoway_m = float(np.sum(self.edge_length[self.edge_rev >= 0])) * 0.5
        return round((oneway_m + twoway_m) / 1000.0, 2)

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cache_key": self.cache_key,
            "origin_lat": round(self.origin_lat, 6),
            "origin_lon": round(self.origin_lon, 6),
            "bbox": [round(v, 6) for v in self.bbox],
            "radius_km": round(self.radius_km, 2),
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "total_road_km": self.total_road_km,
            "roundabout_edges": int(np.sum(self.edge_is_roundabout > 0)),
            "tunnel_edges": int(np.sum(self.edge_is_tunnel > 0)),
        }

    def edge_point_at(self, edge_id: int, pos_m: float) -> tuple[float, float, float]:
        """Interpolate ``(x, y, heading)`` at arc position ``pos_m`` along ``edge_id``."""
        p0 = int(self.edge_pt_offsets[edge_id])
        p1 = int(self.edge_pt_offsets[edge_id + 1])
        s_arr = self.pts_s[p0:p1]
        if len(s_arr) <= 1 or pos_m <= 0.0:
            return float(self.pts_x[p0]), float(self.pts_y[p0]), float(self.pts_heading[p0])
        if pos_m >= s_arr[-1]:
            return float(self.pts_x[p1 - 1]), float(self.pts_y[p1 - 1]), float(self.pts_heading[p1 - 1])
        idx = int(np.searchsorted(s_arr, pos_m, side="right")) - 1
        idx = max(0, min(idx, len(s_arr) - 2))
        s0 = float(s_arr[idx])
        s1 = float(s_arr[idx + 1])
        t = (pos_m - s0) / max(s1 - s0, 1e-6)
        x = float(self.pts_x[p0 + idx]) * (1.0 - t) + float(self.pts_x[p0 + idx + 1]) * t
        y = float(self.pts_y[p0 + idx]) * (1.0 - t) + float(self.pts_y[p0 + idx + 1]) * t
        h = float(self.pts_heading[p0 + idx])
        return x, y, h

    def edge_latlon_polyline(
        self,
        edge_id: int,
        start_s: float = 0.0,
        end_s: float | None = None,
    ) -> list[list[float]]:
        """Return ``[[lon, lat], ...]`` GeoJSON coordinates for an edge (or sub-span)."""
        p0 = int(self.edge_pt_offsets[edge_id])
        p1 = int(self.edge_pt_offsets[edge_id + 1])
        s_arr = self.pts_s[p0:p1]
        x_arr = self.pts_x[p0:p1]
        y_arr = self.pts_y[p0:p1]
        total = float(s_arr[-1])
        lo = float(np.clip(start_s, 0.0, total))
        hi = total if end_s is None else float(np.clip(end_s, lo, total))

        if hi - lo < 1e-3:
            x, y, _ = self.edge_point_at(edge_id, lo)
            lat, lon = enu_to_latlon(x, y, self.origin_lat, self.origin_lon)
            return [[round(float(lon), 6), round(float(lat), 6)]]

        mask = (s_arr > lo + 1e-3) & (s_arr < hi - 1e-3)
        sx0, sy0, _ = self.edge_point_at(edge_id, lo)
        sx1, sy1, _ = self.edge_point_at(edge_id, hi)
        xs = np.concatenate(([sx0], x_arr[mask], [sx1]))
        ys = np.concatenate(([sy0], y_arr[mask], [sy1]))
        lats, lons = enu_to_latlon(xs, ys, self.origin_lat, self.origin_lon)
        return [
            [round(float(lo_v), 6), round(float(la_v), 6)]
            for lo_v, la_v in zip(lons, lats)
        ]

    def route_to_geojson_coords(
        self,
        edge_ids: list[int],
        start_pos_m: float = 0.0,
        end_pos_m: float | None = None,
    ) -> list[list[float]]:
        """Stitch a contiguous sequence of directed edges into a single ``[[lon, lat], ...]`` line."""
        coords: list[list[float]] = []
        n = len(edge_ids)
        for i, eid in enumerate(edge_ids):
            if eid < 0 or eid >= self.num_edges:
                continue
            s0 = start_pos_m if i == 0 else 0.0
            s1 = end_pos_m if (i == n - 1 and end_pos_m is not None) else None
            seg = self.edge_latlon_polyline(eid, start_s=s0, end_s=s1)
            if coords and seg and coords[-1] == seg[0]:
                coords.extend(seg[1:])
            else:
                coords.extend(seg)
        return coords

    def route_street_names(self, edge_ids: list[int]) -> list[str]:
        """Return deduplicated ordered street names traversed along ``edge_ids``."""
        names: list[str] = []
        for eid in edge_ids:
            if 0 <= eid < self.num_edges:
                nm = self.edge_names[eid].strip()
                if nm and (not names or names[-1] != nm):
                    names.append(nm)
        return names

    def sample_realistic_route(
        self,
        min_length_m: float = 550.0,
        max_length_m: float = 1100.0,
        min_turns: int = 4,
        seed: int | None = None,
        prefer_roundabout: bool = False,
    ) -> dict[str, Any]:
        """Sample a realistic multi-turn drivable route from this real OSM road graph.

        Avoids instant U-turns and tiny dead-end traps, returning exact ground-truth
        ENU positions, WGS84 GeoJSON polyline, street names, and smooth 5 Hz ground-truth
        ``(timestamps, speed_m_s, yaw_rate_rad_s)`` for benchmarking or interactive demos.
        """
        rng = np.random.default_rng(seed)
        # Prefer interior edges (not right on the map border) with decent connectivity
        x_lo, x_hi = np.percentile(self.node_x, [15, 85])
        y_lo, y_hi = np.percentile(self.node_y, [15, 85])
        interior_edges = [
            e
            for e in range(self.num_edges)
            if self.edge_length[e] >= 25.0
            and x_lo <= self.node_x[self.edge_u[e]] <= x_hi
            and y_lo <= self.node_y[self.edge_u[e]] <= y_hi
        ]
        if not interior_edges:
            interior_edges = [e for e in range(self.num_edges) if self.edge_length[e] >= 15.0]
        if not interior_edges:
            raise RuntimeError("RoadGraph has no drivable edges long enough to sample a route.")

        best_candidate: tuple[int, list[int], float, float] | None = None
        for _attempt in range(250):
            if prefer_roundabout and np.any(self.edge_is_roundabout > 0):
                rb_edges = np.where(self.edge_is_roundabout > 0)[0]
                start_e = int(rng.choice(rb_edges))
                start_pos = 0.0
            else:
                start_e = int(rng.choice(interior_edges))
                start_pos = float(rng.uniform(0.0, max(0.0, self.edge_length[start_e] - 20.0)))

            edges = [start_e]
            visited_undirected = {min(start_e, int(self.edge_rev[start_e])) if self.edge_rev[start_e] >= 0 else start_e}
            total_m = float(self.edge_length[start_e] - start_pos)
            turn_count = 0
            cur_e = start_e
            target_len = float(rng.uniform(min_length_m, max_length_m))

            while total_m < target_len and len(edges) < 40:
                v = int(self.edge_v[cur_e])
                o0 = int(self.node_out_offsets[v])
                o1 = int(self.node_out_offsets[v + 1])
                outs = self.node_out_edges[o0:o1]
                rev_e = int(self.edge_rev[cur_e])
                cur_h = float(self.edge_end_heading[cur_e])

                cands = []
                weights = []
                for ne in outs:
                    ne_i = int(ne)
                    if ne_i == rev_e or ne_i == cur_e:
                        continue
                    undir = min(ne_i, int(self.edge_rev[ne_i])) if self.edge_rev[ne_i] >= 0 else ne_i
                    if undir in visited_undirected:
                        continue
                    dtheta = float(wrap_angle(float(self.edge_start_heading[ne_i]) - cur_h))
                    if abs(dtheta) > math.radians(145.0):
                        continue
                    cands.append((ne_i, dtheta))
                    # Slightly favor turns when we still need turns for an interesting route
                    is_turn = abs(dtheta) >= math.radians(32.0)
                    w = 2.6 if (is_turn and turn_count < min_turns) else 1.0
                    if self.edge_is_roundabout[ne_i]:
                        w *= 2.0
                    weights.append(w)

                if not cands:
                    break
                probs = np.array(weights, dtype=np.float64)
                probs /= probs.sum()
                pick_idx = int(rng.choice(len(cands), p=probs))
                next_e, dtheta = cands[pick_idx]
                if abs(dtheta) >= math.radians(32.0):
                    turn_count += 1
                edges.append(next_e)
                undir = min(next_e, int(self.edge_rev[next_e])) if self.edge_rev[next_e] >= 0 else next_e
                visited_undirected.add(undir)
                total_m += float(self.edge_length[next_e])
                cur_e = next_e

            end_pos = float(self.edge_length[edges[-1]])
            if total_m > target_len and len(edges) > 1:
                overshoot = total_m - target_len
                if end_pos - overshoot >= 15.0:
                    end_pos -= overshoot
                    total_m = target_len

            if total_m >= min_length_m and turn_count >= min_turns:
                best_candidate = (turn_count, edges, start_pos, end_pos)
                break
            if best_candidate is None or (turn_count, total_m) > (best_candidate[0], 0.0):
                if total_m >= min_length_m * 0.7:
                    best_candidate = (turn_count, edges, start_pos, end_pos)

        if best_candidate is None:
            raise RuntimeError("Could not sample a valid connected route in this OSM area.")

        turn_count, edges, start_pos, end_pos = best_candidate

        # Build dense ground-truth ENU polyline along the sampled route
        gt_x_list: list[float] = []
        gt_y_list: list[float] = []
        gt_rb_list: list[int] = []
        gt_tun_list: list[int] = []
        for i, eid in enumerate(edges):
            p0 = int(self.edge_pt_offsets[eid])
            p1 = int(self.edge_pt_offsets[eid + 1])
            s_arr = self.pts_s[p0:p1]
            x_arr = self.pts_x[p0:p1]
            y_arr = self.pts_y[p0:p1]
            lo = start_pos if i == 0 else 0.0
            hi = end_pos if i == len(edges) - 1 else float(s_arr[-1])
            sx0, sy0, _ = self.edge_point_at(eid, lo)
            sx1, sy1, _ = self.edge_point_at(eid, hi)
            mask = (s_arr > lo + 1e-3) & (s_arr < hi - 1e-3)
            xs = np.concatenate(([sx0], x_arr[mask], [sx1]))
            ys = np.concatenate(([sy0], y_arr[mask], [sy1]))
            rb = int(self.edge_is_roundabout[eid])
            tun = int(self.edge_is_tunnel[eid])
            for j in range(len(xs)):
                if gt_x_list and math.hypot(xs[j] - gt_x_list[-1], ys[j] - gt_y_list[-1]) < 0.5:
                    continue
                gt_x_list.append(float(xs[j]))
                gt_y_list.append(float(ys[j]))
                gt_rb_list.append(rb)
                gt_tun_list.append(tun)

        gt_x = np.array(gt_x_list, dtype=np.float64)
        gt_y = np.array(gt_y_list, dtype=np.float64)
        ds = np.hypot(np.diff(gt_x), np.diff(gt_y))
        cum_s = np.concatenate(([0.0], np.cumsum(ds)))
        total_dist_m = float(cum_s[-1])

        # Simulate realistic smooth vehicle driving at 5 Hz (slower on turns, faster on straights)
        fps = 5.0
        dt = 1.0 / fps
        # Sample evenly every 2 m to compute local curvature smoothly
        s_dense = np.linspace(0.0, total_dist_m, max(10, int(total_dist_m / 2.0)) + 1)
        xd = np.interp(s_dense, cum_s, gt_x)
        yd = np.interp(s_dense, cum_s, gt_y)
        # Apply light physical turning-radius smoothing (~8 m Gaussian) like a real car
        from scipy.ndimage import gaussian_filter1d

        xd_s = gaussian_filter1d(xd, sigma=3.0, mode="nearest")
        yd_s = gaussian_filter1d(yd, sigma=3.0, mode="nearest")
        hd_s = np.arctan2(np.gradient(yd_s), np.gradient(xd_s))
        hd_unwrapped = np.unwrap(hd_s)
        curv = np.abs(np.gradient(hd_unwrapped, s_dense))  # rad/m

        # Speed slows down realistically in corners: 5.5 m/s in sharp turns, 12.5 m/s on straights
        base_speed = float(rng.uniform(10.0, 14.5))
        s_cur = 0.0
        ts_list: list[float] = [0.0]
        s_list: list[float] = [0.0]
        spd_list: list[float] = []
        t_cur = 0.0
        while s_cur < total_dist_m - 1.0 and len(ts_list) < 900:
            c_here = float(np.interp(s_cur, s_dense, curv))
            v_here = max(4.5, base_speed / (1.0 + 18.0 * c_here))
            spd_list.append(v_here)
            s_cur = min(total_dist_m, s_cur + v_here * dt)
            t_cur += dt
            ts_list.append(t_cur)
            s_list.append(s_cur)
        spd_list.append(spd_list[-1] if spd_list else base_speed)

        timestamps = np.array(ts_list, dtype=np.float64)
        s_traj = np.array(s_list, dtype=np.float64)
        speed = np.array(spd_list, dtype=np.float64)
        heading_traj = np.interp(s_traj, s_dense, hd_unwrapped)
        yaw_rate = np.gradient(heading_traj, dt)
        rb_traj = np.interp(s_traj, cum_s, np.array(gt_rb_list, dtype=np.float64)) > 0.5
        tun_traj = np.interp(s_traj, cum_s, np.array(gt_tun_list, dtype=np.float64)) > 0.5

        lats, lons = enu_to_latlon(gt_x, gt_y, self.origin_lat, self.origin_lon)
        geojson_coords = [[round(float(lo), 6), round(float(la), 6)] for lo, la in zip(lons, lats)]

        return {
            "edge_ids": edges,
            "start_pos_m": start_pos,
            "end_pos_m": end_pos,
            "turn_count": turn_count,
            "total_dist_m": round(total_dist_m, 1),
            "duration_sec": round(float(timestamps[-1]), 1),
            "street_names": self.route_street_names(edges),
            "geojson_coords": geojson_coords,
            "gt_x": gt_x,
            "gt_y": gt_y,
            "timestamps": timestamps,
            "speed_m_s": speed,
            "yaw_rate_rad_s": yaw_rate,
            "is_roundabout": rb_traj.astype(np.uint8),
            "is_tunnel": tun_traj.astype(np.uint8),
        }

    def save(self, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
        """Persist compact binary graph to disk for instant future reload."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path = cache_dir / f"{self.cache_key}.npz"
        meta_path = cache_dir / f"{self.cache_key}.meta.json"
        np.savez_compressed(
            npz_path,
            node_x=self.node_x,
            node_y=self.node_y,
            node_out_offsets=self.node_out_offsets,
            node_out_edges=self.node_out_edges,
            edge_u=self.edge_u,
            edge_v=self.edge_v,
            edge_rev=self.edge_rev,
            edge_length=self.edge_length,
            edge_start_heading=self.edge_start_heading,
            edge_end_heading=self.edge_end_heading,
            edge_is_roundabout=self.edge_is_roundabout,
            edge_is_tunnel=self.edge_is_tunnel,
            edge_is_bridge=self.edge_is_bridge,
            edge_oneway=self.edge_oneway,
            edge_pt_offsets=self.edge_pt_offsets,
            pts_x=self.pts_x,
            pts_y=self.pts_y,
            pts_s=self.pts_s,
            pts_heading=self.pts_heading,
        )
        meta = {
            "name": self.name,
            "cache_key": self.cache_key,
            "origin_lat": self.origin_lat,
            "origin_lon": self.origin_lon,
            "bbox": list(self.bbox),
            "radius_km": self.radius_km,
            "edge_names": self.edge_names,
            "edge_highways": self.edge_highways,
        }
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return npz_path

    @classmethod
    def load(cls, cache_key: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> "RoadGraph | None":
        npz_path = cache_dir / f"{cache_key}.npz"
        meta_path = cache_dir / f"{cache_key}.meta.json"
        if not (npz_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        d = np.load(npz_path)
        return cls(
            name=meta["name"],
            cache_key=meta["cache_key"],
            origin_lat=float(meta["origin_lat"]),
            origin_lon=float(meta["origin_lon"]),
            bbox=tuple(float(v) for v in meta["bbox"]),
            radius_km=float(meta["radius_km"]),
            node_x=d["node_x"],
            node_y=d["node_y"],
            node_out_offsets=d["node_out_offsets"],
            node_out_edges=d["node_out_edges"],
            edge_u=d["edge_u"],
            edge_v=d["edge_v"],
            edge_rev=d["edge_rev"],
            edge_length=d["edge_length"],
            edge_start_heading=d["edge_start_heading"],
            edge_end_heading=d["edge_end_heading"],
            edge_is_roundabout=d["edge_is_roundabout"],
            edge_is_tunnel=d["edge_is_tunnel"],
            edge_is_bridge=d["edge_is_bridge"],
            edge_oneway=d["edge_oneway"],
            edge_pt_offsets=d["edge_pt_offsets"],
            pts_x=d["pts_x"],
            pts_y=d["pts_y"],
            pts_s=d["pts_s"],
            pts_heading=d["pts_heading"],
            edge_names=meta["edge_names"],
            edge_highways=meta["edge_highways"],
        )


def _fetch_overpass_json(bbox: tuple[float, float, float, float], timeout_s: int = 60) -> dict[str, Any]:
    """Fetch drivable OSM ways + nodes from Overpass with automatic mirror fallback."""
    south, west, north, east = bbox
    query = (
        f"[out:json][timeout:{timeout_s}];\n"
        f'(\n'
        f'  way["highway"~"{DRIVABLE_HIGHWAY_REGEX}"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        f');\n'
        f"(._;>;);\n"
        f"out body;\n"
    )
    last_err: Exception | None = None
    for mirror in OVERPASS_MIRRORS:
        try:
            resp = requests.post(
                mirror,
                data={"data": query},
                headers={"User-Agent": USER_AGENT},
                timeout=timeout_s + 15,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = RuntimeError(f"Overpass {mirror} HTTP {resp.status_code}")
                time.sleep(0.6)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if "elements" in payload:
                return payload
            last_err = RuntimeError(f"Unexpected Overpass payload from {mirror}")
        except Exception as exc:
            last_err = exc
            time.sleep(0.4)
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def build_road_graph_from_overpass_json(
    payload: dict[str, Any],
    name: str,
    cache_key: str,
    origin_lat: float,
    origin_lon: float,
    bbox: tuple[float, float, float, float],
    radius_km: float,
) -> RoadGraph:
    """Convert raw Overpass JSON elements into a compact junction-to-junction ``RoadGraph``."""
    raw_nodes: dict[int, tuple[float, float]] = {}
    raw_ways: list[dict[str, Any]] = []
    for elem in payload.get("elements", []):
        etype = elem.get("type")
        if etype == "node":
            raw_nodes[int(elem["id"])] = (float(elem["lat"]), float(elem["lon"]))
        elif etype == "way":
            nds = elem.get("nodes") or []
            if len(nds) >= 2:
                raw_ways.append(elem)

    if not raw_ways:
        raise ValueError(f"No drivable OSM roads found in '{name}'. Try a larger radius or different area.")

    # Count references per OSM node across all ways to identify true junctions
    node_ref_count: dict[int, int] = {}
    for w in raw_ways:
        nds = w["nodes"]
        for nid in nds:
            node_ref_count[nid] = node_ref_count.get(nid, 0) + 1
        # Way endpoints are always junctions
        node_ref_count[nds[0]] = max(node_ref_count[nds[0]], 2)
        node_ref_count[nds[-1]] = max(node_ref_count[nds[-1]], 2)

    # Map OSM junction node IDs -> dense integer indices [0 .. N_nodes - 1]
    junction_id_to_idx: dict[int, int] = {}
    j_lats: list[float] = []
    j_lons: list[float] = []

    def _get_junction_idx(osm_nid: int) -> int:
        idx = junction_id_to_idx.get(osm_nid)
        if idx is None:
            lat, lon = raw_nodes[osm_nid]
            idx = len(j_lats)
            junction_id_to_idx[osm_nid] = idx
            j_lats.append(lat)
            j_lons.append(lon)
        return idx

    edge_u_list: list[int] = []
    edge_v_list: list[int] = []
    edge_rev_list: list[int] = []
    edge_len_list: list[float] = []
    edge_sh_list: list[float] = []
    edge_eh_list: list[float] = []
    edge_rb_list: list[int] = []
    edge_tun_list: list[int] = []
    edge_br_list: list[int] = []
    edge_ow_list: list[int] = []
    edge_names: list[str] = []
    edge_highways: list[str] = []

    pts_x_chunks: list[np.ndarray] = []
    pts_y_chunks: list[np.ndarray] = []
    pts_s_chunks: list[np.ndarray] = []
    pts_h_chunks: list[np.ndarray] = []
    pt_offsets: list[int] = [0]

    def _add_directed_edge(
        u_idx: int,
        v_idx: int,
        xs: np.ndarray,
        ys: np.ndarray,
        is_rb: int,
        is_tun: int,
        is_br: int,
        is_ow: int,
        road_name: str,
        highway: str,
    ) -> int:
        rx, ry, rs, rh, length_m = _resample_polyline(xs, ys, step_m=SAMPLE_STEP_M)
        if length_m < 1.5 or len(rx) < 2:
            return -1
        eid = len(edge_u_list)
        edge_u_list.append(u_idx)
        edge_v_list.append(v_idx)
        edge_rev_list.append(-1)
        edge_len_list.append(length_m)
        edge_sh_list.append(float(rh[0]))
        edge_eh_list.append(float(rh[-1]))
        edge_rb_list.append(is_rb)
        edge_tun_list.append(is_tun)
        edge_br_list.append(is_br)
        edge_ow_list.append(is_ow)
        edge_names.append(road_name)
        edge_highways.append(highway)

        pts_x_chunks.append(rx)
        pts_y_chunks.append(ry)
        pts_s_chunks.append(rs)
        pts_h_chunks.append(rh)
        pt_offsets.append(pt_offsets[-1] + len(rx))
        return eid

    for w in raw_ways:
        nds = [nid for nid in w["nodes"] if nid in raw_nodes]
        if len(nds) < 2:
            continue
        tags = w.get("tags") or {}
        highway = str(tags.get("highway", ""))
        if highway == "service":
            srv_type = str(tags.get("service", "")).lower()
            access = str(tags.get("access", "")).lower()
            if srv_type in SKIP_SERVICE_SUBTYPES or access in ("private", "no"):
                continue
        road_name = str(tags.get("name") or tags.get("ref") or "")
        oneway_tag = str(tags.get("oneway", "")).lower()
        is_rb = 1 if str(tags.get("junction", "")).lower() in ("roundabout", "circular") else 0
        is_tun = 1 if str(tags.get("tunnel", "")).lower() in ("yes", "building_passage", "avalanche_protector") else 0
        is_br = 1 if str(tags.get("bridge", "")).lower() in ("yes", "viaduct", "aqueduct") else 0
        is_mw = highway in ("motorway", "motorway_link")

        allow_fwd = oneway_tag != "-1"
        allow_rev = not (oneway_tag in ("yes", "true", "1") or is_rb or (is_mw and oneway_tag != "no"))
        if oneway_tag == "-1":
            allow_rev = True
        is_ow = 1 if (allow_fwd != allow_rev) else 0

        # Split way into junction-to-junction chains
        split_indices = [0]
        for idx_in_way in range(1, len(nds) - 1):
            if node_ref_count.get(nds[idx_in_way], 0) >= 2:
                split_indices.append(idx_in_way)
        split_indices.append(len(nds) - 1)

        for a_i, b_i in zip(split_indices[:-1], split_indices[1:]):
            chain = nds[a_i : b_i + 1]
            if len(chain) < 2:
                continue
            lats = np.array([raw_nodes[nid][0] for nid in chain], dtype=np.float64)
            lons = np.array([raw_nodes[nid][1] for nid in chain], dtype=np.float64)
            xs, ys = latlon_to_enu(lats, lons, origin_lat, origin_lon)

            u_idx = _get_junction_idx(chain[0])
            v_idx = _get_junction_idx(chain[-1])

            fwd_id = -1
            rev_id = -1
            if allow_fwd:
                fwd_id = _add_directed_edge(u_idx, v_idx, xs, ys, is_rb, is_tun, is_br, is_ow, road_name, highway)
            if allow_rev:
                rev_id = _add_directed_edge(
                    v_idx,
                    u_idx,
                    xs[::-1],
                    ys[::-1],
                    is_rb,
                    is_tun,
                    is_br,
                    is_ow,
                    road_name,
                    highway,
                )
            if fwd_id >= 0 and rev_id >= 0:
                edge_rev_list[fwd_id] = rev_id
                edge_rev_list[rev_id] = fwd_id

    if not edge_u_list:
        raise ValueError(f"Road graph for '{name}' had zero valid edges after cleanup.")

    n_nodes = len(j_lats)
    node_x, node_y = latlon_to_enu(np.array(j_lats), np.array(j_lons), origin_lat, origin_lon)

    # Build CSR outgoing adjacency list per junction node
    out_buckets: list[list[int]] = [[] for _ in range(n_nodes)]
    for eid, u_idx in enumerate(edge_u_list):
        out_buckets[u_idx].append(eid)

    node_out_offsets = np.zeros(n_nodes + 1, dtype=np.int32)
    flat_out: list[int] = []
    for i, bucket in enumerate(out_buckets):
        node_out_offsets[i] = len(flat_out)
        flat_out.extend(bucket)
    node_out_offsets[n_nodes] = len(flat_out)

    return RoadGraph(
        name=name,
        cache_key=cache_key,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        bbox=bbox,
        radius_km=radius_km,
        node_x=node_x.astype(np.float32),
        node_y=node_y.astype(np.float32),
        node_out_offsets=node_out_offsets,
        node_out_edges=np.array(flat_out, dtype=np.int32),
        edge_u=np.array(edge_u_list, dtype=np.int32),
        edge_v=np.array(edge_v_list, dtype=np.int32),
        edge_rev=np.array(edge_rev_list, dtype=np.int32),
        edge_length=np.array(edge_len_list, dtype=np.float32),
        edge_start_heading=np.array(edge_sh_list, dtype=np.float32),
        edge_end_heading=np.array(edge_eh_list, dtype=np.float32),
        edge_is_roundabout=np.array(edge_rb_list, dtype=np.uint8),
        edge_is_tunnel=np.array(edge_tun_list, dtype=np.uint8),
        edge_is_bridge=np.array(edge_br_list, dtype=np.uint8),
        edge_oneway=np.array(edge_ow_list, dtype=np.uint8),
        edge_pt_offsets=np.array(pt_offsets, dtype=np.int32),
        pts_x=np.concatenate(pts_x_chunks).astype(np.float32),
        pts_y=np.concatenate(pts_y_chunks).astype(np.float32),
        pts_s=np.concatenate(pts_s_chunks).astype(np.float32),
        pts_heading=np.concatenate(pts_h_chunks).astype(np.float32),
        edge_names=edge_names,
        edge_highways=edge_highways,
    )


def make_cache_key(lat: float, lon: float, radius_km: float) -> str:
    raw = f"{lat:.4f}_{lon:.4f}_{radius_km:.2f}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"osm_{digest}_{radius_km:.1f}km"


def load_or_fetch_city_graph(
    query: str,
    radius_km: float = 3.5,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> RoadGraph:
    """Resolve any place on Earth (or ``lat, lon``), load from cache or fetch via Overpass."""
    lat, lon, display_name = geocode_place(query)
    radius_clamped = float(np.clip(radius_km, 0.5, 15.0))
    cache_key = make_cache_key(lat, lon, radius_clamped)

    if not force_refresh:
        cached = RoadGraph.load(cache_key, cache_dir=cache_dir)
        if cached is not None:
            return cached

    bbox = compute_bbox(lat, lon, radius_clamped)
    payload = _fetch_overpass_json(bbox)
    graph = build_road_graph_from_overpass_json(
        payload=payload,
        name=display_name,
        cache_key=cache_key,
        origin_lat=lat,
        origin_lon=lon,
        bbox=bbox,
        radius_km=radius_clamped,
    )
    graph.save(cache_dir=cache_dir)
    return graph
