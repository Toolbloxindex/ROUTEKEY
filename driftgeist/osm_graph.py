"""Global OpenStreetMap road-network loader, ENU metric projector, Rust shard loader,
Roundabout Super-Nodes, Dual-Carriageway Composite Turns, and OSM Turn Restrictions.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests

EARTH_RADIUS_M = 6371008.8
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "maps"
SAMPLE_STEP_M = 5.0

OVERPASS_MIRRORS = (
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
)

DRIVABLE_HIGHWAY_REGEX = (
    "^(motorway|trunk|primary|secondary|tertiary|unclassified|"
    "residential|living_street|service|motorway_link|trunk_link|"
    "primary_link|secondary_link|tertiary_link)$"
)

HIGHWAY_CODE_TO_NAME: tuple[str, ...] = (
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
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
    "hong kong": (22.3193, 114.1694, "Hong Kong"),
    "amsterdam": (52.3676, 4.9041, "Amsterdam, Netherlands"),
    "zurich": (47.3769, 8.5417, "Zurich, Switzerland"),
    "madrid": (40.4168, -3.7038, "Madrid, Spain"),
    "seoul": (37.5665, 126.9780, "Seoul, South Korea"),
    "toronto": (43.6532, -79.3832, "Toronto, Canada"),
    "luxembourg": (49.6116, 6.1319, "Luxembourg City, Luxembourg"),
    "reykjavik": (64.1466, -21.9426, "Reykjavik, Iceland"),
}

USER_AGENT = "DriftGeist/0.2 (global-osm-geolocation-research)"


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians cleanly into ``[-pi, pi]``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """True WGS84 spherical geodesic distance in meters."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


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
    # Handle antimeridian wrapping cleanly
    dlon = ((lon_arr - origin_lon + 180.0) % 360.0) - 180.0
    x = np.radians(dlon) * EARTH_RADIUS_M * cos_lat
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
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lat, lon


def geocode_place(query: str, timeout: float = 12.0) -> tuple[float, float, str]:
    """Resolve any place name on Earth to ``(lat, lon, display_name)``."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Place query cannot be empty.")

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
    """Compute ``(south, west, north, east)`` WGS84 bounding box around a center point (uncapped radius)."""
    radius_m = max(0.25, float(radius_km)) * 1000.0
    dlat = math.degrees(radius_m / EARTH_RADIUS_M)
    cos_lat = max(math.cos(math.radians(center_lat)), 0.05)
    dlon = math.degrees(radius_m / (EARTH_RADIUS_M * cos_lat))
    return (
        max(-85.0, center_lat - dlat),
        max(-180.0, center_lon - dlon),
        min(85.0, center_lat + dlat),
        min(180.0, center_lon + dlon),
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

    clean_x = np.concatenate(([xs[0]], xs[1:][keep]))
    clean_y = np.concatenate(([ys[0]], ys[1:][keep]))
    seg_lens = seg_lens[keep]
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_s[-1])

    n_steps = max(1, int(round(total_len / step_m)))
    sample_s = np.linspace(0.0, total_len, n_steps + 1, dtype=np.float64)
    rx = np.interp(sample_s, cum_s, clean_x)
    ry = np.interp(sample_s, cum_s, clean_y)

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


def _compute_tile_id(lat: float, lon: float, tile_deg: float = 0.025) -> int:
    """Compact deterministic spatial tile ID (~2.7 km grid at equator)."""
    iy = int(math.floor((lat + 90.0) / tile_deg)) & 0xFFFF
    ix = int(math.floor((lon + 180.0) / tile_deg)) & 0xFFFF
    return (iy << 16) | ix


@dataclass
class RoundaboutSuperNode:
    """Compiled structural descriptor of a tagged or untagged roundabout."""

    super_id: int
    center_x: float
    center_y: float
    radius_m: float
    circumference_m: float
    spin_ccw: int  # +1 for CCW (RHT), -1 for CW (LHT), 0 unknown
    ring_edges: list[int]
    entry_edges: list[int]
    exit_edges: list[int]
    # Precomputed arm-to-arm descriptors: (entry_e, exit_e, net_turn_rad, abs_turn_rad, arc_len_m)
    arm_transitions: list[tuple[int, int, float, float, float]]


@dataclass
class RoadGraph:
    """Compact vectorized directed road network ready for Numba beam search & global retrieval."""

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

    # Phase 1+ extensions (all have clean defaults for backwards compatibility)
    # Turn restrictions: sorted CSR or flat pairs (from_edge -> to_edge forbidden)
    forbidden_from: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    forbidden_to: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    edge_tile_id: np.ndarray | None = None
    tile_deg: float = 0.025
    source_kind: str = "overpass"  # "overpass" | "pbf_shard" | "subgraph"

    # Lazily computed caches (never serialized as heavy dicts)
    _forbidden_set: set[tuple[int, int]] | None = field(default=None, repr=False, compare=False)
    _forbidden_packed: np.ndarray | None = field(default=None, repr=False, compare=False)
    _node_in_cache: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False, compare=False)
    _roundabout_supernodes: list[RoundaboutSuperNode] | None = field(default=None, repr=False, compare=False)
    _composite_turns: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def num_nodes(self) -> int:
        return int(len(self.node_x))

    @property
    def num_edges(self) -> int:
        return int(len(self.edge_u))

    @property
    def total_road_km(self) -> float:
        oneway_m = float(np.sum(self.edge_length[self.edge_rev < 0]))
        twoway_m = float(np.sum(self.edge_length[self.edge_rev >= 0])) * 0.5
        return round((oneway_m + twoway_m) / 1000.0, 2)

    def get_reverse_adjacency(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cached CSR incoming edges per node ``(node_in_offsets, node_in_edges)``."""
        if self._node_in_cache is None:
            n_nodes = self.num_nodes
            counts = np.bincount(self.edge_v, minlength=n_nodes).astype(np.int32)
            offsets = np.zeros(n_nodes + 1, dtype=np.int32)
            np.cumsum(counts, out=offsets[1:])
            order = np.argsort(self.edge_v, kind="mergesort").astype(np.int32)
            self._node_in_cache = (offsets, order)
        return self._node_in_cache

    def get_forbidden_packed(self) -> np.ndarray:
        """Sorted int64 array of packed ``(from_edge << 32) | to_edge`` forbidden transitions for Numba O(log R)."""
        if self._forbidden_packed is None:
            if len(self.forbidden_from) == 0:
                self._forbidden_packed = np.empty(0, dtype=np.int64)
            else:
                packed = (self.forbidden_from.astype(np.int64) << 32) | (
                    self.forbidden_to.astype(np.int64) & 0xFFFFFFFF
                )
                self._forbidden_packed = np.unique(packed)
        return self._forbidden_packed

    def is_transition_forbidden(self, from_edge: int, to_edge: int) -> bool:
        if len(self.forbidden_from) == 0:
            return False
        if self._forbidden_set is None:
            self._forbidden_set = set(zip(self.forbidden_from.tolist(), self.forbidden_to.tolist()))
        return (int(from_edge), int(to_edge)) in self._forbidden_set

    def get_edge_tiles(self) -> np.ndarray:
        """Return per-edge spatial tile IDs (computed lazily if not pre-populated)."""
        if self.edge_tile_id is not None and len(self.edge_tile_id) == self.num_edges:
            return self.edge_tile_id
        mid_x = 0.5 * (self.node_x[self.edge_u] + self.node_x[self.edge_v])
        mid_y = 0.5 * (self.node_y[self.edge_u] + self.node_y[self.edge_v])
        lats, lons = enu_to_latlon(mid_x, mid_y, self.origin_lat, self.origin_lon)
        iy = np.floor((lats + 90.0) / self.tile_deg).astype(np.int64) & 0xFFFF
        ix = np.floor((lons + 180.0) / self.tile_deg).astype(np.int64) & 0xFFFF
        self.edge_tile_id = ((iy << 16) | ix).astype(np.uint32)
        return self.edge_tile_id

    def get_roundabout_supernodes(self) -> list[RoundaboutSuperNode]:
        """Detect tagged AND untagged geometric traffic circles and compile arm-to-arm descriptors."""
        if self._roundabout_supernodes is not None:
            return self._roundabout_supernodes

        node_in_offsets, node_in_edges = self.get_reverse_adjacency()
        supernodes: list[RoundaboutSuperNode] = []
        visited_edges: set[int] = set()

        def _compile_loop(ring_edges: list[int], super_id: int) -> RoundaboutSuperNode | None:
            if not ring_edges:
                return None
            ring_set = set(ring_edges)
            circ = float(sum(float(self.edge_length[e]) for e in ring_edges))
            if circ < 25.0 or circ > 550.0:
                return None

            ring_nodes = [int(self.edge_u[e]) for e in ring_edges]
            cx = float(np.mean(self.node_x[ring_nodes]))
            cy = float(np.mean(self.node_y[ring_nodes]))
            radii = np.hypot(self.node_x[ring_nodes] - cx, self.node_y[ring_nodes] - cy)
            rad_m = float(np.mean(radii))
            if rad_m < 4.0 or rad_m > 110.0:
                return None

            # Determine spin sense via signed polygon area (Shoelace): >0 = CCW (RHT), <0 = CW (LHT)
            signed_area2 = 0.0
            for e in ring_edges:
                u = int(self.edge_u[e])
                v = int(self.edge_v[e])
                signed_area2 += float(self.node_x[u] * self.node_y[v] - self.node_x[v] * self.node_y[u])
            spin = 1 if signed_area2 > 1e-3 else (-1 if signed_area2 < -1e-3 else 0)

            entry_edges: list[int] = []
            exit_edges: list[int] = []
            node_to_ring_pos = {int(self.edge_u[e]): idx for idx, e in enumerate(ring_edges)}
            for n_id in ring_nodes:
                for ii in range(int(node_in_offsets[n_id]), int(node_in_offsets[n_id + 1])):
                    ie = int(node_in_edges[ii])
                    if ie not in ring_set:
                        entry_edges.append(ie)
                for oo in range(int(self.node_out_offsets[n_id]), int(self.node_out_offsets[n_id + 1])):
                    oe = int(self.node_out_edges[oo])
                    if oe not in ring_set:
                        exit_edges.append(oe)

            # Deduplicate preserving order
            entry_edges = list(dict.fromkeys(entry_edges))
            exit_edges = list(dict.fromkeys(exit_edges))

            # Precompute arm-to-arm transitions (entry -> ring arc -> exit)
            arm_transitions: list[tuple[int, int, float, float, float]] = []
            m_ring = len(ring_edges)
            if m_ring >= 2 and entry_edges and exit_edges:
                for en_e in entry_edges[:12]:
                    en_node = int(self.edge_v[en_e])
                    if en_node not in node_to_ring_pos:
                        continue
                    pos_start = node_to_ring_pos[en_node]
                    h_en = float(self.edge_end_heading[en_e])
                    for ex_e in exit_edges[:12]:
                        if ex_e == int(self.edge_rev[en_e]):
                            continue
                        ex_node = int(self.edge_u[ex_e])
                        if ex_node not in node_to_ring_pos:
                            continue
                        pos_end = node_to_ring_pos[ex_node]
                        # Walk ring from pos_start to pos_end
                        steps = (pos_end - pos_start) % m_ring
                        if steps == 0:
                            steps = m_ring  # full 360 loop
                        arc_len = 0.0
                        abs_turn = 0.0
                        h_prev = h_en
                        for s_i in range(steps):
                            re_id = ring_edges[(pos_start + s_i) % m_ring]
                            arc_len += float(self.edge_length[re_id])
                            h_s = float(self.edge_start_heading[re_id])
                            h_e = float(self.edge_end_heading[re_id])
                            abs_turn += abs(float(wrap_angle(h_s - h_prev)))
                            abs_turn += abs(float(wrap_angle(h_e - h_s)))
                            h_prev = h_e
                        h_ex = float(self.edge_start_heading[ex_e])
                        abs_turn += abs(float(wrap_angle(h_ex - h_prev)))
                        net_turn = float(wrap_angle(h_ex - h_en))
                        # Also capture chicane/full turn when going >= 180 deg around ring
                        arm_transitions.append((en_e, ex_e, net_turn, abs_turn, arc_len))

            return RoundaboutSuperNode(
                super_id=super_id,
                center_x=cx,
                center_y=cy,
                radius_m=rad_m,
                circumference_m=circ,
                spin_ccw=spin,
                ring_edges=ring_edges,
                entry_edges=entry_edges,
                exit_edges=exit_edges,
                arm_transitions=arm_transitions,
            )

        # Pass 1: Connected components of tagged roundabout edges
        rb_edges = np.where(self.edge_is_roundabout > 0)[0]
        for start_e in rb_edges:
            e0 = int(start_e)
            if e0 in visited_edges:
                continue
            # Follow ring forward along tagged roundabout edges
            ring: list[int] = [e0]
            visited_edges.add(e0)
            cur = e0
            start_u = int(self.edge_u[e0])
            for _ in range(32):
                v = int(self.edge_v[cur])
                if v == start_u:
                    break
                nxt = -1
                for oo in range(int(self.node_out_offsets[v]), int(self.node_out_offsets[v + 1])):
                    cand = int(self.node_out_edges[oo])
                    if self.edge_is_roundabout[cand] > 0 and cand not in visited_edges:
                        nxt = cand
                        break
                if nxt < 0:
                    break
                ring.append(nxt)
                visited_edges.add(nxt)
                cur = nxt
            sn = _compile_loop(ring, len(supernodes))
            if sn is not None:
                supernodes.append(sn)

        # Pass 2: Detect untagged geometric one-way loops (3..10 edges, 35..320m circumference, >=3 external arms)
        if self.num_edges <= 120_000:
            oneway_short = np.where(
                (self.edge_is_roundabout == 0)
                & (self.edge_rev < 0)
                & (self.edge_length >= 5.0)
                & (self.edge_length <= 75.0)
            )[0]
            for start_e in oneway_short:
                e0 = int(start_e)
                if e0 in visited_edges:
                    continue
                start_u = int(self.edge_u[e0])
                ring = [e0]
                seen_local = {e0}
                cur = e0
                circ = float(self.edge_length[e0])
                closed = False
                for _ in range(10):
                    v = int(self.edge_v[cur])
                    if v == start_u:
                        closed = len(ring) >= 3
                        break
                    # Pick one-way continuation curving consistently
                    h_cur = float(self.edge_end_heading[cur])
                    best_c = -1
                    best_turn = 1e9
                    for oo in range(int(self.node_out_offsets[v]), int(self.node_out_offsets[v + 1])):
                        cand = int(self.node_out_edges[oo])
                        if cand in seen_local or self.edge_rev[cand] >= 0 or self.edge_length[cand] > 75.0:
                            continue
                        dt = abs(float(wrap_angle(float(self.edge_start_heading[cand]) - h_cur)))
                        if dt < 1.25 and dt < best_turn:
                            best_turn = dt
                            best_c = cand
                    if best_c < 0:
                        break
                    circ += float(self.edge_length[best_c])
                    if circ > 340.0:
                        break
                    ring.append(best_c)
                    seen_local.add(best_c)
                    cur = best_c
                if closed and 35.0 <= circ <= 340.0:
                    sn = _compile_loop(ring, len(supernodes))
                    if sn is not None and (len(sn.entry_edges) + len(sn.exit_edges)) >= 4:
                        for re_id in ring:
                            visited_edges.add(re_id)
                        supernodes.append(sn)

        self._roundabout_supernodes = supernodes
        return supernodes

    def get_composite_turns(
        self, max_link_len_m: float = 28.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pre-index dual-carriageway 2-hop composite turns (e_in -> short link < 28m -> e_out).

        Returns ``(c_in, c_link, c_out, c_turn_rad, c_link_len)``.
        """
        if self._composite_turns is not None:
            return self._composite_turns

        node_in_offsets, node_in_edges = self.get_reverse_adjacency()
        c_in: list[int] = []
        c_link: list[int] = []
        c_out: list[int] = []
        c_turn: list[float] = []
        c_len: list[float] = []

        short_links = np.where((self.edge_length >= 3.0) & (self.edge_length <= max_link_len_m))[0]
        for link_e_np in short_links:
            link_e = int(link_e_np)
            if self.edge_is_roundabout[link_e] > 0:
                continue
            u = int(self.edge_u[link_e])
            v = int(self.edge_v[link_e])
            rev_link = int(self.edge_rev[link_e])
            i0, i1 = int(node_in_offsets[u]), int(node_in_offsets[u + 1])
            o0, o1 = int(self.node_out_offsets[v]), int(self.node_out_offsets[v + 1])
            if (i1 - i0) > 6 or (o1 - o0) > 6:
                continue
            link_len = float(self.edge_length[link_e])
            for ii in range(i0, i1):
                e_in = int(node_in_edges[ii])
                if e_in == link_e or e_in == rev_link or self.edge_length[e_in] < 12.0:
                    continue
                if self.is_transition_forbidden(e_in, link_e):
                    continue
                h_in = float(self.edge_end_heading[e_in])
                for oo in range(o0, o1):
                    e_out = int(self.node_out_edges[oo])
                    if e_out == link_e or e_out == rev_link or e_out == e_in or e_out == int(self.edge_rev[e_in]):
                        continue
                    if self.edge_length[e_out] < 12.0:
                        continue
                    if self.is_transition_forbidden(link_e, e_out):
                        continue
                    h_out = float(self.edge_start_heading[e_out])
                    tot_turn = float(wrap_angle(h_out - h_in))
                    if abs(tot_turn) >= math.radians(24.0):
                        c_in.append(e_in)
                        c_link.append(link_e)
                        c_out.append(e_out)
                        c_turn.append(tot_turn)
                        c_len.append(link_len)

        self._composite_turns = (
            np.array(c_in, dtype=np.int32),
            np.array(c_link, dtype=np.int32),
            np.array(c_out, dtype=np.int32),
            np.array(c_turn, dtype=np.float32),
            np.array(c_len, dtype=np.float32),
        )
        return self._composite_turns

    def extract_subgraph_by_edges(self, keep_edge_ids: np.ndarray, sub_name: str | None = None) -> "RoadGraph":
        """Slice a fast standalone sub-RoadGraph containing only ``keep_edge_ids`` (for tiled retrieval)."""
        keep_e = np.unique(np.asarray(keep_edge_ids, dtype=np.int32))
        keep_e = keep_e[(keep_e >= 0) & (keep_e < self.num_edges)]
        if len(keep_e) == 0:
            raise ValueError("Cannot build empty subgraph.")

        old_to_new_e = np.full(self.num_edges, -1, dtype=np.int32)
        old_to_new_e[keep_e] = np.arange(len(keep_e), dtype=np.int32)

        old_u = self.edge_u[keep_e]
        old_v = self.edge_v[keep_e]
        keep_n = np.unique(np.concatenate([old_u, old_v]))
        old_to_new_n = np.full(self.num_nodes, -1, dtype=np.int32)
        old_to_new_n[keep_n] = np.arange(len(keep_n), dtype=np.int32)

        new_u = old_to_new_n[old_u]
        new_v = old_to_new_n[old_v]
        old_rev = self.edge_rev[keep_e]
        new_rev = np.where(old_rev >= 0, old_to_new_e[np.maximum(old_rev, 0)], -1).astype(np.int32)

        # Build local ENU re-centered at subgraph centroid for meter accuracy on large shards!
        sub_nx_old = self.node_x[keep_n]
        sub_ny_old = self.node_y[keep_n]
        sub_lats, sub_lons = enu_to_latlon(sub_nx_old, sub_ny_old, self.origin_lat, self.origin_lon)
        sub_origin_lat = float(np.mean(sub_lats))
        sub_origin_lon = float(np.mean(sub_lons))
        dx_shift, dy_shift = latlon_to_enu(sub_origin_lat, sub_origin_lon, self.origin_lat, self.origin_lon)
        dx_s = float(dx_shift)
        dy_s = float(dy_shift)
        new_node_x = (sub_nx_old - dx_s).astype(np.float32)
        new_node_y = (sub_ny_old - dy_s).astype(np.float32)

        # Slice polyline arrays cleanly
        p0s = self.edge_pt_offsets[keep_e]
        p1s = self.edge_pt_offsets[keep_e + 1]
        lens = p1s - p0s
        new_pt_offsets = np.zeros(len(keep_e) + 1, dtype=np.int32)
        np.cumsum(lens, out=new_pt_offsets[1:])
        total_pts = int(new_pt_offsets[-1])
        new_pts_x = np.empty(total_pts, dtype=np.float32)
        new_pts_y = np.empty(total_pts, dtype=np.float32)
        new_pts_s = np.empty(total_pts, dtype=np.float32)
        new_pts_h = np.empty(total_pts, dtype=np.float32)
        for idx, (a, b) in enumerate(zip(p0s, p1s)):
            dst0 = int(new_pt_offsets[idx])
            dst1 = int(new_pt_offsets[idx + 1])
            new_pts_x[dst0:dst1] = self.pts_x[a:b] - dx_s
            new_pts_y[dst0:dst1] = self.pts_y[a:b] - dy_s
            new_pts_s[dst0:dst1] = self.pts_s[a:b]
            new_pts_h[dst0:dst1] = self.pts_heading[a:b]

        # CSR outgoing edges
        n_sub_nodes = len(keep_n)
        out_counts = np.bincount(new_u, minlength=n_sub_nodes).astype(np.int32)
        node_out_offsets = np.zeros(n_sub_nodes + 1, dtype=np.int32)
        np.cumsum(out_counts, out=node_out_offsets[1:])
        node_out_edges = np.argsort(new_u, kind="mergesort").astype(np.int32)

        # Remap turn restrictions
        if len(self.forbidden_from) > 0:
            nf = old_to_new_e[self.forbidden_from]
            nt = old_to_new_e[self.forbidden_to]
            valid_r = (nf >= 0) & (nt >= 0)
            sub_ff = nf[valid_r].astype(np.int32)
            sub_ft = nt[valid_r].astype(np.int32)
        else:
            sub_ff = np.empty(0, dtype=np.int32)
            sub_ft = np.empty(0, dtype=np.int32)

        bbox = (
            float(np.min(sub_lats)),
            float(np.min(sub_lons)),
            float(np.max(sub_lats)),
            float(np.max(sub_lons)),
        )
        rad_km = max(
            0.5,
            0.5 * haversine_m(bbox[0], bbox[1], bbox[2], bbox[3]) / 1000.0,
        )

        return RoadGraph(
            name=sub_name or f"{self.name} (Corridor)",
            cache_key=f"{self.cache_key}_sub",
            origin_lat=sub_origin_lat,
            origin_lon=sub_origin_lon,
            bbox=bbox,
            radius_km=round(rad_km, 2),
            node_x=new_node_x,
            node_y=new_node_y,
            node_out_offsets=node_out_offsets,
            node_out_edges=node_out_edges,
            edge_u=new_u.astype(np.int32),
            edge_v=new_v.astype(np.int32),
            edge_rev=new_rev,
            edge_length=self.edge_length[keep_e].copy(),
            edge_start_heading=self.edge_start_heading[keep_e].copy(),
            edge_end_heading=self.edge_end_heading[keep_e].copy(),
            edge_is_roundabout=self.edge_is_roundabout[keep_e].copy(),
            edge_is_tunnel=self.edge_is_tunnel[keep_e].copy(),
            edge_is_bridge=self.edge_is_bridge[keep_e].copy(),
            edge_oneway=self.edge_oneway[keep_e].copy(),
            edge_pt_offsets=new_pt_offsets,
            pts_x=new_pts_x,
            pts_y=new_pts_y,
            pts_s=new_pts_s,
            pts_heading=new_pts_h,
            edge_names=[self.edge_names[int(e)] for e in keep_e],
            edge_highways=[self.edge_highways[int(e)] for e in keep_e],
            forbidden_from=sub_ff,
            forbidden_to=sub_ft,
            edge_tile_id=self.edge_tile_id[keep_e].copy() if self.edge_tile_id is not None else None,
            tile_deg=self.tile_deg,
            source_kind="subgraph",
        )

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
            "num_restrictions": int(len(self.forbidden_from)),
            "source_kind": self.source_kind,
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
        """Sample a realistic multi-turn legal drivable route from this OSM road graph."""
        rng = np.random.default_rng(seed)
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
                    if self.is_transition_forbidden(cur_e, ne_i):
                        continue
                    undir = min(ne_i, int(self.edge_rev[ne_i])) if self.edge_rev[ne_i] >= 0 else ne_i
                    if undir in visited_undirected:
                        continue
                    dtheta = float(wrap_angle(float(self.edge_start_heading[ne_i]) - cur_h))
                    if abs(dtheta) > math.radians(145.0):
                        continue
                    cands.append((ne_i, dtheta))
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

        fps = 5.0
        dt = 1.0 / fps
        s_dense = np.linspace(0.0, total_dist_m, max(10, int(total_dist_m / 2.0)) + 1)
        xd = np.interp(s_dense, cum_s, gt_x)
        yd = np.interp(s_dense, cum_s, gt_y)
        from scipy.ndimage import gaussian_filter1d

        xd_s = gaussian_filter1d(xd, sigma=3.0, mode="nearest")
        yd_s = gaussian_filter1d(yd, sigma=3.0, mode="nearest")
        hd_s = np.arctan2(np.gradient(yd_s), np.gradient(xd_s))
        hd_unwrapped = np.unwrap(hd_s)
        curv = np.abs(np.gradient(hd_unwrapped, s_dense))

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
        save_kwargs: dict[str, Any] = dict(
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
            forbidden_from=self.forbidden_from,
            forbidden_to=self.forbidden_to,
        )
        if self.edge_tile_id is not None:
            save_kwargs["edge_tile_id"] = self.edge_tile_id
        np.savez_compressed(npz_path, **save_kwargs)
        meta = {
            "schema_version": 2,
            "name": self.name,
            "cache_key": self.cache_key,
            "origin_lat": self.origin_lat,
            "origin_lon": self.origin_lon,
            "bbox": list(self.bbox),
            "radius_km": self.radius_km,
            "tile_deg": self.tile_deg,
            "source_kind": self.source_kind,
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
        ff = d["forbidden_from"] if "forbidden_from" in d.files else np.empty(0, dtype=np.int32)
        ft = d["forbidden_to"] if "forbidden_to" in d.files else np.empty(0, dtype=np.int32)
        et = d["edge_tile_id"] if "edge_tile_id" in d.files else None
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
            forbidden_from=ff,
            forbidden_to=ft,
            edge_tile_id=et,
            tile_deg=float(meta.get("tile_deg", 0.025)),
            source_kind=str(meta.get("source_kind", "overpass")),
        )

    @classmethod
    def load_shard(cls, shard_dir: str | Path) -> "RoadGraph":
        """Zero-copy load a native Rust-compiled Geofabrik ``.osm.pbf`` binary shard."""
        sdir = Path(shard_dir)
        manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))

        node_x = np.fromfile(sdir / "node_x.f32", dtype="<f4")
        node_y = np.fromfile(sdir / "node_y.f32", dtype="<f4")
        node_out_offsets = np.fromfile(sdir / "node_out_offsets.i32", dtype="<i4")
        node_out_edges = np.fromfile(sdir / "node_out_edges.i32", dtype="<i4")

        edge_u = np.fromfile(sdir / "edge_u.i32", dtype="<i4")
        edge_v = np.fromfile(sdir / "edge_v.i32", dtype="<i4")
        edge_rev = np.fromfile(sdir / "edge_rev.i32", dtype="<i4")
        edge_length = np.fromfile(sdir / "edge_length.f32", dtype="<f4")
        edge_start_heading = np.fromfile(sdir / "edge_start_heading.f32", dtype="<f4")
        edge_end_heading = np.fromfile(sdir / "edge_end_heading.f32", dtype="<f4")
        edge_flags = np.fromfile(sdir / "edge_flags.u8", dtype=np.uint8)
        edge_hw_codes = np.fromfile(sdir / "edge_highway.u8", dtype=np.uint8)
        edge_tile_id = (
            np.fromfile(sdir / "edge_tile_id.u32", dtype="<u4")
            if (sdir / "edge_tile_id.u32").exists()
            else None
        )

        edge_pt_offsets = np.fromfile(sdir / "edge_pt_offsets.i32", dtype="<i4")
        pts_x = np.fromfile(sdir / "pts_x.f32", dtype="<f4")
        pts_y = np.fromfile(sdir / "pts_y.f32", dtype="<f4")
        pts_s = np.fromfile(sdir / "pts_s.f32", dtype="<f4")
        pts_heading = np.fromfile(sdir / "pts_heading.f32", dtype="<f4")

        # Unpack bitmask flags: bit0=roundabout, bit1=tunnel, bit2=bridge, bit3=oneway
        edge_is_roundabout = (edge_flags & 1).astype(np.uint8)
        edge_is_tunnel = ((edge_flags >> 1) & 1).astype(np.uint8)
        edge_is_bridge = ((edge_flags >> 2) & 1).astype(np.uint8)
        edge_oneway = ((edge_flags >> 3) & 1).astype(np.uint8)

        # Turn restrictions (expand MANDATORY kind=2 into forbidden siblings cleanly)
        rf_path = sdir / "restrictions_from.i32"
        rt_path = sdir / "restrictions_to.i32"
        rk_path = sdir / "restrictions_kind.u8"
        ff_list: list[int] = []
        ft_list: list[int] = []
        if rf_path.exists() and rt_path.exists() and rf_path.stat().st_size > 0:
            r_from = np.fromfile(rf_path, dtype="<i4")
            r_to = np.fromfile(rt_path, dtype="<i4")
            r_kind = (
                np.fromfile(rk_path, dtype=np.uint8)
                if rk_path.exists()
                else np.ones(len(r_from), dtype=np.uint8)
            )
            only_map: dict[int, set[int]] = {}
            for fe, te, kd in zip(r_from.tolist(), r_to.tolist(), r_kind.tolist()):
                if fe < 0 or fe >= len(edge_u) or te < 0 or te >= len(edge_u):
                    continue
                if kd == 1:
                    ff_list.append(fe)
                    ft_list.append(te)
                elif kd == 2:
                    only_map.setdefault(fe, set()).add(te)
            for fe, allowed_set in only_map.items():
                v = int(edge_v[fe])
                for oo in range(int(node_out_offsets[v]), int(node_out_offsets[v + 1])):
                    oe = int(node_out_edges[oo])
                    if oe not in allowed_set:
                        ff_list.append(fe)
                        ft_list.append(oe)

        names_path = sdir / "edge_names.txt"
        if names_path.exists():
            edge_names = names_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(edge_names) < len(edge_u):
                edge_names.extend([""] * (len(edge_u) - len(edge_names)))
            elif len(edge_names) > len(edge_u):
                edge_names = edge_names[: len(edge_u)]
        else:
            edge_names = [""] * len(edge_u)

        n_hw_table = len(HIGHWAY_CODE_TO_NAME)
        edge_highways = [
            HIGHWAY_CODE_TO_NAME[c] if c < n_hw_table else "unclassified"
            for c in edge_hw_codes.tolist()
        ]

        g = cls(
            name=str(manifest.get("name", sdir.name)),
            cache_key=f"shard_{sdir.name}",
            origin_lat=float(manifest["origin_lat"]),
            origin_lon=float(manifest["origin_lon"]),
            bbox=tuple(float(v) for v in manifest["bbox"]),
            radius_km=float(manifest.get("radius_km", 25.0)),
            node_x=node_x,
            node_y=node_y,
            node_out_offsets=node_out_offsets,
            node_out_edges=node_out_edges,
            edge_u=edge_u,
            edge_v=edge_v,
            edge_rev=edge_rev,
            edge_length=edge_length,
            edge_start_heading=edge_start_heading,
            edge_end_heading=edge_end_heading,
            edge_is_roundabout=edge_is_roundabout,
            edge_is_tunnel=edge_is_tunnel,
            edge_is_bridge=edge_is_bridge,
            edge_oneway=edge_oneway,
            edge_pt_offsets=edge_pt_offsets,
            pts_x=pts_x,
            pts_y=pts_y,
            pts_s=pts_s,
            pts_heading=pts_heading,
            edge_names=edge_names,
            edge_highways=edge_highways,
            forbidden_from=np.array(ff_list, dtype=np.int32),
            forbidden_to=np.array(ft_list, dtype=np.int32),
            edge_tile_id=edge_tile_id,
            tile_deg=float(manifest.get("tile_deg", 0.025)),
            source_kind="pbf_shard",
        )
        # Pre-wire incoming adjacency if Rust already emitted it!
        in_off_path = sdir / "node_in_offsets.i32"
        in_edg_path = sdir / "node_in_edges.i32"
        if in_off_path.exists() and in_edg_path.exists():
            g._node_in_cache = (
                np.fromfile(in_off_path, dtype="<i4"),
                np.fromfile(in_edg_path, dtype="<i4"),
            )
        return g


def _fetch_overpass_json(bbox: tuple[float, float, float, float], timeout_s: int = 60) -> dict[str, Any]:
    """Fetch drivable OSM ways, nodes, AND turn-restriction relations from Overpass."""
    south, west, north, east = bbox
    query = (
        f"[out:json][timeout:{timeout_s}];\n"
        f"(\n"
        f'  way["highway"~"{DRIVABLE_HIGHWAY_REGEX}"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        f'  relation["type"="restriction"]({south:.6f},{west:.6f},{north:.6f},{east:.6f});\n'
        f");\n"
        f"out body;\n"
        f">;\n"
        f"out skel qt;\n"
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
            if payload.get("elements"):
                return payload
            last_err = RuntimeError(f"Empty/unexpected Overpass payload from {mirror}")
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
    """Convert raw Overpass JSON elements into a legal junction-to-junction ``RoadGraph``.

    Enforces Phase 1 OSM legality fixes:
      * ``junction=circular`` is NOT forced one-way unless ``oneway=yes/true/1``.
      * Missing intermediate nodes split a way cleanly (never bridge disconnected geometry!).
      * Parses ``Relation:restriction`` (``no_*`` and ``only_*`` via-node turn restrictions).
    """
    raw_nodes: dict[int, tuple[float, float]] = {}
    raw_ways: list[dict[str, Any]] = []
    raw_restrictions: list[dict[str, Any]] = []
    for elem in payload.get("elements", []):
        etype = elem.get("type")
        if etype == "node":
            raw_nodes[int(elem["id"])] = (float(elem["lat"]), float(elem["lon"]))
        elif etype == "way":
            nds = elem.get("nodes") or []
            if len(nds) >= 2:
                raw_ways.append(elem)
        elif etype == "relation":
            tags = elem.get("tags") or {}
            if str(tags.get("type", "")).lower() == "restriction":
                raw_restrictions.append(elem)

    if not raw_ways:
        raise ValueError(f"No drivable OSM roads found in '{name}'. Try a larger radius or different area.")

    # Split every way into contiguous present-node runs FIRST so missing nodes NEVER bridge gaps!
    way_runs: list[tuple[dict[str, Any], list[int]]] = []
    node_ref_count: dict[int, int] = {}
    for w in raw_ways:
        tags = w.get("tags") or {}
        highway = str(tags.get("highway", ""))
        if not highway:
            continue
        if highway == "service":
            srv_type = str(tags.get("service", "")).lower()
            access = str(tags.get("access", "")).lower()
            if srv_type in SKIP_SERVICE_SUBTYPES or access in ("private", "no"):
                continue
        motor_access = str(tags.get("motor_vehicle", tags.get("vehicle", ""))).lower()
        if motor_access in ("no", "private"):
            continue

        cur_run: list[int] = []
        for nid in w["nodes"]:
            if nid in raw_nodes:
                cur_run.append(int(nid))
            else:
                if len(cur_run) >= 2:
                    way_runs.append((w, cur_run))
                cur_run = []
        if len(cur_run) >= 2:
            way_runs.append((w, cur_run))

    # Mark restriction via-nodes as forced junctions so via-node restrictions map cleanly to edges!
    via_nodes_forced: set[int] = set()
    for rel in raw_restrictions:
        for mem in rel.get("members") or []:
            if mem.get("type") == "node" and mem.get("role") == "via":
                via_nodes_forced.add(int(mem["ref"]))

    for _, run in way_runs:
        for nid in run:
            node_ref_count[nid] = node_ref_count.get(nid, 0) + 1
        node_ref_count[run[0]] = max(node_ref_count[run[0]], 2)
        node_ref_count[run[-1]] = max(node_ref_count[run[-1]], 2)
    for vn in via_nodes_forced:
        if vn in node_ref_count:
            node_ref_count[vn] = max(node_ref_count[vn], 2)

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
    # Map (osm_way_id, v_node_idx) -> incoming directed edge_ids; (osm_way_id, u_node_idx) -> outgoing directed edge_ids
    way_in_at_node: dict[tuple[int, int], list[int]] = {}
    way_out_at_node: dict[tuple[int, int], list[int]] = {}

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
        osm_way_id: int,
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

        if osm_way_id >= 0:
            way_in_at_node.setdefault((osm_way_id, v_idx), []).append(eid)
            way_out_at_node.setdefault((osm_way_id, u_idx), []).append(eid)

        pts_x_chunks.append(rx)
        pts_y_chunks.append(ry)
        pts_s_chunks.append(rs)
        pts_h_chunks.append(rh)
        pt_offsets.append(pt_offsets[-1] + len(rx))
        return eid

    for w, nds in way_runs:
        tags = w.get("tags") or {}
        osm_wid = int(w.get("id", -1))
        highway = str(tags.get("highway", ""))
        name_tag = str(tags.get("name") or "").strip()
        ref_tag = str(tags.get("ref") or "").strip()
        if name_tag and ref_tag and ref_tag.lower() not in name_tag.lower():
            road_name = f"{name_tag} ({ref_tag})"
        else:
            road_name = name_tag or ref_tag
        oneway_tag = str(tags.get("oneway", "")).lower()
        junction_tag = str(tags.get("junction", "")).lower()

        # OSM Legality Fix: junction=roundabout is implied oneway (unless oneway=no);
        # junction=circular is NOT forced oneway!
        is_roundabout_tag = junction_tag == "roundabout"
        is_rb = 1 if junction_tag in ("roundabout", "circular") else 0
        is_tun = 1 if str(tags.get("tunnel", "")).lower() in ("yes", "building_passage", "avalanche_protector") else 0
        is_br = 1 if str(tags.get("bridge", "")).lower() in ("yes", "viaduct", "aqueduct") else 0
        is_mw = highway in ("motorway", "motorway_link")

        allow_fwd = oneway_tag != "-1"
        implied_oneway = (is_roundabout_tag and oneway_tag != "no") or (is_mw and oneway_tag != "no")
        allow_rev = not (oneway_tag in ("yes", "true", "1") or implied_oneway)
        if oneway_tag == "-1":
            allow_rev = True
        is_ow = 1 if (allow_fwd != allow_rev) else 0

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
                fwd_id = _add_directed_edge(
                    u_idx, v_idx, xs, ys, is_rb, is_tun, is_br, is_ow, road_name, highway, osm_wid
                )
            if allow_rev:
                rev_id = _add_directed_edge(
                    v_idx, u_idx, xs[::-1], ys[::-1], is_rb, is_tun, is_br, is_ow, road_name, highway, osm_wid
                )
            if fwd_id >= 0 and rev_id >= 0:
                edge_rev_list[fwd_id] = rev_id
                edge_rev_list[rev_id] = fwd_id

    if not edge_u_list:
        raise ValueError(f"Road graph for '{name}' had zero valid edges after cleanup.")

    n_nodes = len(j_lats)
    node_x, node_y = latlon_to_enu(np.array(j_lats), np.array(j_lons), origin_lat, origin_lon)

    out_buckets: list[list[int]] = [[] for _ in range(n_nodes)]
    for eid, u_idx in enumerate(edge_u_list):
        out_buckets[u_idx].append(eid)

    node_out_offsets = np.zeros(n_nodes + 1, dtype=np.int32)
    flat_out: list[int] = []
    for i, bucket in enumerate(out_buckets):
        node_out_offsets[i] = len(flat_out)
        flat_out.extend(bucket)
    node_out_offsets[n_nodes] = len(flat_out)

    # Resolve OSM Relation:restriction onto directed (from_edge, to_edge) forbidden pairs
    ff_list: list[int] = []
    ft_list: list[int] = []
    for rel in raw_restrictions:
        rtags = rel.get("tags") or {}
        rval = str(rtags.get("restriction") or rtags.get("restriction:motorcar") or "").lower()
        if not (rval.startswith("no_") or rval.startswith("only_")):
            continue
        from_ways: list[int] = []
        to_ways: list[int] = []
        via_nodes: list[int] = []
        for mem in rel.get("members") or []:
            role = str(mem.get("role", ""))
            mtype = str(mem.get("type", ""))
            mref = int(mem.get("ref", -1))
            if mtype == "way" and role == "from":
                from_ways.append(mref)
            elif mtype == "way" and role == "to":
                to_ways.append(mref)
            elif mtype == "node" and role == "via":
                via_nodes.append(mref)
        if not (from_ways and to_ways and via_nodes):
            continue
        for vn in via_nodes:
            v_idx = junction_id_to_idx.get(vn)
            if v_idx is None:
                continue
            f_edges: list[int] = []
            for fw in from_ways:
                f_edges.extend(way_in_at_node.get((fw, v_idx), ()))
            t_edges: list[int] = []
            for tw in to_ways:
                t_edges.extend(way_out_at_node.get((tw, v_idx), ()))
            if not f_edges or not t_edges:
                continue
            if rval.startswith("no_"):
                for fe in f_edges:
                    for te in t_edges:
                        ff_list.append(fe)
                        ft_list.append(te)
            elif rval.startswith("only_"):
                allowed = set(t_edges)
                for fe in f_edges:
                    for oe in out_buckets[v_idx]:
                        if oe not in allowed:
                            ff_list.append(fe)
                            ft_list.append(oe)

    g = RoadGraph(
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
        forbidden_from=np.array(ff_list, dtype=np.int32),
        forbidden_to=np.array(ft_list, dtype=np.int32),
        source_kind="overpass",
    )
    g.get_edge_tiles()
    return g


def make_cache_key(lat: float, lon: float, radius_km: float) -> str:
    raw = f"v2_{lat:.4f}_{lon:.4f}_{radius_km:.2f}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"osm_{digest}_{radius_km:.1f}km"


def load_or_fetch_city_graph(
    query: str,
    radius_km: float = 3.5,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> RoadGraph:
    """Resolve any place on Earth (or ``lat, lon``) with uncapped radius, loading from cache,
    Overpass (<= 25 km), or Rust-sliced Geofabrik PBF (> 25 km) so arbitrarily large radii work reliably."""
    lat, lon, display_name = geocode_place(query)
    radius_val = max(0.25, float(radius_km))
    cache_key = make_cache_key(lat, lon, radius_val)

    if not force_refresh:
        cached = RoadGraph.load(cache_key, cache_dir=cache_dir)
        if cached is not None:
            return cached

    bbox = compute_bbox(lat, lon, radius_val)

    # For very large manual radii (> 25 km) where Overpass public mirrors time out,
    # try slicing the exact bbox natively with Rust driftgeist-compile from the covering Geofabrik region.
    if radius_val > 25.0:
        try:
            from driftgeist.geofabrik_catalog import (
                DEFAULT_SHARDS_DIR,
                RUST_COMPILER_BIN,
                compile_geofabrik_region,
                get_catalog,
            )
            if RUST_COMPILER_BIN.exists():
                cat = get_catalog()
                tokens = [p.strip() for p in display_name.split(",") if p.strip()]
                region_rec = None
                # Search from most specific (state/region) to country
                for cand_q in reversed(tokens[-3:]):
                    hits = cat.search(cand_q, limit=3)
                    if hits:
                        region_rec = hits[0]
                        break
                if region_rec is not None:
                    shard_out = compile_geofabrik_region(
                        region_rec["id"],
                        shards_dir=DEFAULT_SHARDS_DIR,
                        bbox=bbox,
                        force_rebuild=True,
                        max_pbf_mb=4096.0,
                        custom_shard_id=cache_key,
                    )
                    g_shard = RoadGraph.load_shard(shard_out)
                    g_shard.radius_km = round(radius_val, 2)
                    return g_shard
        except Exception as exc:
            logger.warning("Wide-radius Rust PBF slice fallback to Overpass (%s): %s", display_name, exc)

    payload = _fetch_overpass_json(bbox)
    graph = build_road_graph_from_overpass_json(
        payload=payload,
        name=display_name,
        cache_key=cache_key,
        origin_lat=lat,
        origin_lon=lon,
        bbox=bbox,
        radius_km=radius_val,
    )
    graph.save(cache_dir=cache_dir)
    return graph
