"""FastAPI server (v2) for DRIFTGEIST — Worldwide Clue-Guided GPS-Free Video Geolocation.

Key v2 upgrades:
  * Fail-closed privacy mode: when ``privacy_blur=True``, NEVER falls back to serving raw
    unblurred uploads, validates blurred preview integrity, and deletes raw ``input.*``
    immediately after VO extraction.
  * Smart worldwide search without gigabyte downloads: ``/api/clues/search`` resolves any
    city/coordinates (Tier 1 Overpass ~1-12 MB) or any of 554 Geofabrik countries/regions
    (Tier 2 streaming Rust compile -> compact binary shard + auto-delete raw PBF), with
    transparent MB estimates and LRU storage budget management (``/api/storage/prune``).
  * Seamless Country/Multi-Region 3-Channel Hybrid Retrieval when active graph exceeds
    city scale (> 28,000 edges) or when ``search_scope="all_installed"``.
  * Strict inference mode contract (``live`` / ``fixed_lag`` / ``offline``), honest lock
    states (``PINPOINT_LOCK``, ``ROAD_IDENTIFIED``, ``REGION_IDENTIFIED``,
    ``MULTI_MODAL_SYMMETRY``, ``SEARCHING``, ``OUT_OF_MAP``), and symmetric evaluation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from driftgeist import __version__
from driftgeist.auto_search import AutoSearchRegistry, run_auto_discovery_sync
from driftgeist.geo_prior import STORAGE_TIERS
from driftgeist.geofabrik_catalog import (
    DEFAULT_SHARDS_DIR,
    RUST_COMPILER_BIN,
    compile_geofabrik_region,
    get_catalog,
    get_storage_summary,
    list_compiled_shards,
    prune_cache_lru,
)
from driftgeist.matcher import (
    build_motion_steps,
    evaluate_route_match_error,
    match_trajectory_to_osm,
)
from driftgeist.osm_graph import (
    BUILTIN_CITIES,
    DEFAULT_CACHE_DIR,
    RoadGraph,
    geocode_place,
    latlon_to_enu,
    load_or_fetch_city_graph,
)
from driftgeist.video_vo import FOV_PRESETS, extract_video_motion

logger = logging.getLogger("driftgeist.server")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent / "web"
MAPS_CACHE_DIR = DEFAULT_CACHE_DIR
SHARDS_CACHE_DIR = DEFAULT_SHARDS_DIR
INDEX_CACHE_DIR = PROJECT_ROOT / "cache" / "indices"
JOBS_CACHE_DIR = PROJECT_ROOT / "cache" / "jobs"
BENCHMARKS_MANIFEST = PROJECT_ROOT / "benchmarks" / "data" / "manifest.json"

LARGE_GRAPH_EDGE_THRESHOLD = 28_000

PRESET_CITIES: list[str] = [
    "Lisbon",
    "Karlsruhe",
    "Tokyo",
    "London",
    "San Francisco",
    "Paris",
    "New York",
    "Singapore",
    "Zurich",
    "Sydney",
]

JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
MAP_KEY_RE = re.compile(r"^[a-zA-Z0-9_.-]{1,160}$")
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


class _ServerState:
    def __init__(self) -> None:
        self.active_graph: RoadGraph | None = None
        self.active_index: Any = None  # Cached HybridRegionIndex for large shards
        self.map_lock = asyncio.Lock()
        self.auto_registry = AutoSearchRegistry()
        self.initial_city: str | None = os.environ.get("DRIFTGEIST_CITY") or None
        self.initial_radius_km: float = float(os.environ.get("DRIFTGEIST_RADIUS_KM", "3.0"))


state = _ServerState()


def configure_startup(city: str | None = None, radius_km: float = 3.0) -> None:
    state.initial_city = city
    state.initial_radius_km = float(radius_km)


def _format_fov_label(key: str, hfov_deg: float | None) -> str:
    if key.lower() == "auto":
        return "Auto (Zero-Shot)"
    base = key.replace("_", " ").replace("-", " ").title()
    return f"{base} ({hfov_deg:.0f}°)" if hfov_deg is not None else base


def _serialize_fov_presets() -> list[dict[str, Any]]:
    return [
        {"id": str(k), "label": _format_fov_label(str(k), float(v)), "hfov_deg": float(v)}
        for k, v in FOV_PRESETS.items()
    ]


def _get_system_info() -> dict[str, Any]:
    chip = platform.processor() or platform.machine() or "x86_64 CPU"
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        chip = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    elif platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=2.0, check=False,
            )
            if proc.stdout.strip():
                chip = proc.stdout.strip()
        except Exception:
            pass

    gpu_name: str | None = None
    cuda_ready = False
    mps_ready = False
    depth_deps = False
    tv_deps = False
    try:
        import torch

        if torch.cuda.is_available():
            cuda_ready = True
            gpu_name = torch.cuda.get_device_name(0)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_ready = True
            gpu_name = f"{chip} (Apple Metal MPS)" if "apple" in chip.lower() else "Apple Metal (MPS)"
        import transformers  # noqa: F401
        depth_deps = True
        import torchvision  # noqa: F401
        tv_deps = True
    except Exception:
        pass

    ocr_ready = False
    try:
        import rapidocr_onnxruntime  # noqa: F401
        ocr_ready = True
    except Exception:
        pass

    return {
        "chip": gpu_name or chip,
        "cpu": chip,
        "gpu": gpu_name,
        "cuda_ready": cuda_ready,
        "mps_ready": mps_ready,
        "depth_ready": bool((cuda_ready or mps_ready) and depth_deps),
        "neural_vo_ready": True,
        "geo_prior_ready": bool(depth_deps),
        "ocr_ready": bool(ocr_ready),
        "arch": platform.machine(),
        "cores": os.cpu_count() or 1,
        "os": platform.system(),
    }


def _scan_cached_maps(cache_dir: Path | None = None) -> list[dict[str, Any]]:
    target_dir = cache_dir if cache_dir is not None else MAPS_CACHE_DIR
    if not target_dir.exists():
        return []
    entries: list[tuple[float, dict[str, Any]]] = []
    for meta_path in target_dir.glob("*.meta.json"):
        cache_key = meta_path.name[: -len(".meta.json")]
        npz_path = target_dir / f"{cache_key}.npz"
        if not npz_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            mtime = meta_path.stat().st_mtime
            size_mb = round((npz_path.stat().st_size + meta_path.stat().st_size) / (1024.0 * 1024.0), 2)
            entries.append(
                (
                    mtime,
                    {
                        "name": str(meta.get("name", cache_key)),
                        "cache_key": str(meta.get("cache_key", cache_key)),
                        "origin_lat": round(float(meta.get("origin_lat", 0.0)), 6),
                        "origin_lon": round(float(meta.get("origin_lon", 0.0)), 6),
                        "bbox": [round(float(v), 6) for v in meta.get("bbox", [0, 0, 0, 0])],
                        "radius_km": round(float(meta.get("radius_km", 3.0)), 2),
                        "num_edges": len(meta.get("edge_names", [])),
                        "size_mb": size_mb,
                    },
                )
            )
        except Exception as exc:
            logger.warning("Skipping unreadable cached map meta %s: %s", meta_path, exc)
    entries.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in entries]


def _load_startup_cached_map() -> RoadGraph | None:
    cached = _scan_cached_maps()
    if cached:
        target = next((m for m in cached if "karlsruhe" in m["name"].lower() or "lisbon" in m["name"].lower()), cached[0])
        try:
            graph = RoadGraph.load(target["cache_key"], cache_dir=MAPS_CACHE_DIR)
            if graph is not None:
                return graph
        except Exception as exc:
            logger.warning("Failed to auto-load cached map %s: %s", target["cache_key"], exc)
    shards = list_compiled_shards(SHARDS_CACHE_DIR)
    if shards:
        try:
            return RoadGraph.load_shard(shards[0]["path"])
        except Exception as exc:
            logger.warning("Failed to auto-load compiled shard %s: %s", shards[0]["shard_id"], exc)
    return None


async def _ensure_active_graph() -> RoadGraph:
    if state.active_graph is not None:
        return state.active_graph
    async with state.map_lock:
        if state.active_graph is not None:
            return state.active_graph
        graph = await asyncio.to_thread(_load_startup_cached_map)
        if graph is None:
            graph = await asyncio.to_thread(load_or_fetch_city_graph, "Lisbon", 3.0, MAPS_CACHE_DIR)
        state.active_graph = graph
        state.active_index = None
        return graph


def _match_on_graph_smart(
    graph: RoadGraph,
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    yaw_rate_rad_s: np.ndarray,
    is_roundabout: np.ndarray | None = None,
    is_tunnel: np.ndarray | None = None,
    use_road_width_prior: bool = False,
    inference_mode: str = "offline",
    driving_side_hint: str | None = None,
    top_k: int = 5,
    seed: int = 42,
    visual_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a city beam directly or seed a joint beam from country-wide retrieval."""
    if graph.num_edges <= LARGE_GRAPH_EDGE_THRESHOLD:
        res = match_trajectory_to_osm(
            graph=graph,
            timestamps=timestamps,
            speed_m_s=speed_m_s,
            yaw_rate_rad_s=yaw_rate_rad_s,
            is_roundabout=is_roundabout,
            is_tunnel=is_tunnel,
            use_road_width_prior=use_road_width_prior,
            inference_mode=inference_mode,
            top_k=top_k,
            seed=seed,
            visual_context=visual_context,
        )
        res["retrieval_meta"] = {"used_3channel": False, "corridors_searched": 1, "graph_edges": graph.num_edges}
        return res

    # Country/region scale: retrieve without copying overlapping subgraphs.
    from driftgeist.retrieval import HybridRegionIndex

    t_ret0 = time.perf_counter()
    if state.active_graph is graph and state.active_index is not None:
        h_idx = state.active_index
    else:
        h_idx = HybridRegionIndex.build_or_load(graph, index_cache_dir=INDEX_CACHE_DIR)
        if state.active_graph is graph:
            state.active_index = h_idx

    live = str(inference_mode).strip().lower() == "live"
    motion = build_motion_steps(
        timestamps=timestamps,
        speed_m_s=speed_m_s,
        yaw_rate_rad_s=yaw_rate_rad_s,
        is_roundabout=is_roundabout,
        is_tunnel=is_tunnel,
        causal=live,
    )
    corridors = h_idx.retrieve_corridors(
        graph=graph,
        motion=motion,
        max_corridors=10,
        max_edges_per_corridor=16000,
        screen=not live and not use_road_width_prior,
        materialize=False,
        driving_side_hint=driving_side_hint,
    )
    ret_ms = (time.perf_counter() - t_ret0) * 1000.0

    if not corridors:
        # Fallback: no corridors matched -> honest OUT_OF_MAP
        return {
            "lock_status": "OUT_OF_MAP",
            "status_v2": "OUT_OF_MAP",
            "inference_mode": inference_mode,
            "top_confidence_pct": 0.0,
            "margin_over_second_pct": 0.0,
            "final_spread_m": 9999.0,
            "coverage_pct": 0.0,
            "calibration": {"p_25": 0.0, "p_100": 0.0, "p_1000": 0.0, "p_null": 1.0,
                            "n_eff_modes": 0.0, "top1_p": 0.0},
            "anonymity_cutoff_sec": None,
            "anonymity_cutoff_step": None,
            "anchor_step": 0,
            "anchors_used": 0,
            "anchor_candidates": 0,
            "n_particles": 0,
            "n_steps": len(motion["step_ds"]),
            "pf_ms": round(ret_ms, 1),
            "total_ms": round(ret_ms, 1),
            "map_summary": graph.summary(),
            "motion_summary": {
                "total_dist_m": motion["total_dist_m"],
                "duration_sec": motion["duration_sec"],
                "detected_turns": motion["detected_turns"],
                "ghost_points": motion["ghost_points"],
            },
            "candidates": [],
            "snapshots": [],
            "retrieval_meta": {"used_3channel": True, "retrieval_ms": round(ret_ms, 1), "corridors_searched": 0},
        }

    # Compare all corridors in one beam and one spatial posterior. With screened
    # junctions the beam can follow the original graph across any tile boundary.
    proposals = corridors[0].get("proposals")
    tile_to_corridor = {}
    for cor in corridors:
        for tile in cor["tiles"]:
            tile_to_corridor.setdefault(tile, cor)
    search_graph = graph
    if proposals is None:
        # Without a reliable pivot (e.g. low-turn clips), run the unrestricted
        # multi-anchor search on the union. Slice once and retain global IDs.
        edge_ids = np.unique(np.concatenate([c["edge_ids"] for c in corridors]))
        search_graph = graph.extract_subgraph_by_edges(edge_ids)

    result = match_trajectory_to_osm(
        graph=search_graph, timestamps=timestamps, speed_m_s=speed_m_s,
        yaw_rate_rad_s=yaw_rate_rad_s, is_roundabout=is_roundabout, is_tunnel=is_tunnel,
        beam_width=(9000 if graph.num_edges >= 1_000_000 else 6000) if proposals else 10000, max_anchors=3 if proposals else 2,
        use_road_width_prior=use_road_width_prior, inference_mode=inference_mode,
        top_k=top_k, seed=seed, junction_proposals=proposals, region_num_edges=graph.num_edges,
        visual_context=visual_context,
    )
    for cand in result["candidates"]:
        if proposals is None:
            cand["edge_ids"] = edge_ids[cand["edge_ids"]].tolist()
        matches = [tile_to_corridor[t] for t in graph.get_edge_tiles()[cand["edge_ids"]] if t in tile_to_corridor]
        if matches:
            cor = min(matches, key=lambda c: c["corridor_rank"])
            cand["corridor_rank"] = cor["corridor_rank"]
            cand["corridor_rrf"] = cor["rrf_score"]

    result["map_summary"] = graph.summary()
    result["pf_ms"] = result["total_ms"] = round((time.perf_counter() - t_ret0) * 1000.0, 1)
    result["retrieval_meta"] = {
        "used_3channel": True,
        "retrieval_ms": round(ret_ms, 1),
        "corridors_searched": len(corridors),
        "junctions_verified": sum(len(p["in"]) for p in [proposals, *proposals.get("alternatives", [])])
                              if proposals else 0,
        "graph_edges": graph.num_edges,
        "corridor_edges": [c["num_edges"] for c in corridors],
        "halo_rings": [c["halo_rings"] for c in corridors],
    }
    return result


def _ensure_h264_mp4(video_path: Path) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists():
        return video_path
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            probe = subprocess.run(
                [
                    ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=codec_name",
                    "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
                ],
                capture_output=True, text=True, timeout=8.0, check=False,
            )
            if probe.stdout.strip().lower() in ("h264", "avc1"):
                return video_path
        except Exception:
            pass
    h264_path = video_path.with_name(f"{video_path.stem}_h264.mp4")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(video_path),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(h264_path),
            ],
            capture_output=True, text=True, timeout=90.0, check=False,
        )
        if proc.returncode == 0 and h264_path.exists() and h264_path.stat().st_size > 0:
            h264_path.replace(video_path)
    except Exception as exc:
        logger.warning("ffmpeg H.264 transcode skipped for %s: %s", video_path, exc)
        h264_path.unlink(missing_ok=True)
    return video_path


@asynccontextmanager
async def lifespan(_app: FastAPI):
    JOBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if state.initial_city:
        try:
            graph = await asyncio.to_thread(
                load_or_fetch_city_graph, state.initial_city, state.initial_radius_km, MAPS_CACHE_DIR
            )
            state.active_graph = graph
        except Exception as exc:
            logger.warning("Could not preload '%s': %s; falling back to cache", state.initial_city, exc)
            state.active_graph = await asyncio.to_thread(_load_startup_cached_map)
    else:
        state.active_graph = await asyncio.to_thread(_load_startup_cached_map)
    yield


app = FastAPI(
    title="DRIFTGEIST",
    description="Worldwide GPS-free video & trajectory geolocation via OpenStreetMap turn geometry",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MapLoadRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    radius_km: float = Field(default=3.0, ge=0.25)
    mode: str = Field(default="city", description="'city' | 'region_shard' | 'cached'")
    force_refresh: bool = False


class MapDeleteRequest(BaseModel):
    key: str = Field(..., min_length=1, max_length=160)
    kind: str = Field(default="auto", description="'auto' | 'city' | 'shard'")


class StressTestRequest(BaseModel):
    scale_error: float = Field(default=1.15, ge=0.55, le=1.80)
    yaw_noise_deg: float = Field(default=4.0, ge=0.0, le=20.0)
    min_turns: int = Field(default=4, ge=2, le=8)
    prefer_roundabout: bool = False
    inference_mode: str = Field(default="offline")
    seed: int | None = None


class StoragePruneRequest(BaseModel):
    max_total_mb: float = Field(default=2048.0, ge=50.0, le=32768.0)


class RunSampleRequest(BaseModel):
    drive_id: str = Field(..., min_length=1, max_length=120)
    fov_preset: str = Field(default="auto")
    max_duration_sec: float = Field(default=180.0, ge=10.0, le=300.0)
    inference_mode: str = Field(default="offline")
    speed_estimator: str = Field(default="neural")
    driving_side_clue: str = Field(default="auto")
    auto_load_map: bool = True


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    sys_info = _get_system_info()
    storage = get_storage_summary(MAPS_CACHE_DIR, SHARDS_CACHE_DIR, JOBS_CACHE_DIR)
    return {
        "version": __version__,
        "chip": sys_info["chip"],
        "system": sys_info,
        "map_summary": state.active_graph.summary() if state.active_graph is not None else None,
        "cached_maps": _scan_cached_maps(),
        "compiled_shards": storage["shards"],
        "storage": {k: v for k, v in storage.items() if k != "shards"},
        "storage_tiers": list(STORAGE_TIERS.values()),
        "preset_cities": PRESET_CITIES,
        "builtin_cities": sorted({display for (_, _, display) in BUILTIN_CITIES.values()}),
        "fov_presets": _serialize_fov_presets(),
        "inference_modes": ["offline", "live", "fixed_lag"],
        "speed_estimators": ["neural", "ground_plane", "fused", "depth"],
        "video_vo_ready": True,
        "depth_gpu_ready": bool(sys_info["depth_ready"]),
        "neural_vo_ready": bool(sys_info["neural_vo_ready"]),
        "geo_prior_ready": bool(sys_info["geo_prior_ready"]),
        "max_radius_km": None,
        "rust_compiler_ready": RUST_COMPILER_BIN.exists(),
    }


@app.get("/api/clues/search")
async def api_clues_search(
    q: str = Query(default="", max_length=200),
    driving_side: str = Query(default="auto", max_length=16),
    radius_km: float = Query(default=4.0, ge=0.25),
) -> dict[str, Any]:
    """Resolve user geographic clues BEFORE downloading anything, showing exact MB footprint!"""
    catalog = get_catalog()
    ds = driving_side.strip().upper() if driving_side.strip().upper() in ("LHT", "RHT") else None
    installed = {s["shard_id"]: s for s in list_compiled_shards(SHARDS_CACHE_DIR)}

    matches = catalog.search(q, driving_side=ds, limit=8)
    region_options: list[dict[str, Any]] = []
    for idx, rec in enumerate(matches):
        rid = rec["id"]
        inst = installed.get(re.sub(r"[^a-zA-Z0-9_-]+", "_", rid))
        pbf_mb = None
        if inst is None and idx < 3:
            pbf_mb = await asyncio.to_thread(catalog.probe_pbf_size_mb, rid, 4.0)
        region_options.append(
            {
                "id": rid,
                "name": rec["name"],
                "parent": rec["parent"],
                "driving_side": rec["driving_side"],
                "installed": inst is not None,
                "installed_size_mb": inst["size_mb"] if inst else None,
                "est_download_mb": pbf_mb,
                "est_compiled_mb": round(pbf_mb * 1.65, 1) if pbf_mb else None,
            }
        )

    city_option: dict[str, Any] | None = None
    if q.strip():
        try:
            lat, lon, display = await asyncio.to_thread(geocode_place, q.strip(), 6.0)
            est_mb = round(max(0.6, 0.35 * (radius_km ** 1.6)), 1)
            city_option = {
                "query": q.strip(),
                "display_name": display,
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "radius_km": round(radius_km, 1),
                "est_download_mb": est_mb,
            }
        except Exception:
            city_option = None

    return {
        "query": q,
        "driving_side": ds or "AUTO",
        "city_option": city_option,
        "region_options": region_options,
        "rust_compiler_ready": RUST_COMPILER_BIN.exists(),
    }


@app.post("/api/map/load")
async def api_map_load(req: MapLoadRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Map query cannot be empty.")

    mode = req.mode.strip().lower()
    async with state.map_lock:
        try:
            graph: RoadGraph | None = None
            if mode == "region_shard" or query.startswith("shard_"):
                rid = query[len("shard_"):] if query.startswith("shard_") else query
                shard_dir = SHARDS_CACHE_DIR / rid
                if (shard_dir / "manifest.json").exists() and not req.force_refresh:
                    graph = await asyncio.to_thread(RoadGraph.load_shard, shard_dir)
                else:
                    out_dir = await asyncio.to_thread(
                        compile_geofabrik_region, rid, SHARDS_CACHE_DIR, None, bool(req.force_refresh)
                    )
                    graph = await asyncio.to_thread(RoadGraph.load_shard, out_dir)
            elif query.startswith("osm_") and not req.force_refresh:
                graph = await asyncio.to_thread(RoadGraph.load, query, MAPS_CACHE_DIR)
                if graph is None:
                    raise ValueError(f"Cached map '{query}' not found.")
            else:
                graph = await asyncio.to_thread(
                    load_or_fetch_city_graph, query, float(req.radius_km), MAPS_CACHE_DIR, bool(req.force_refresh)
                )

            state.active_graph = graph
            state.active_index = None
            # Keep cache lean automatically (< 2 GB budget)
            keep_set = {graph.cache_key, graph.cache_key.replace("shard_", "")}
            await asyncio.to_thread(
                prune_cache_lru, MAPS_CACHE_DIR, SHARDS_CACHE_DIR, JOBS_CACHE_DIR, 2048.0, keep_set
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Map load failed for query=%r mode=%r", query, mode)
            raise HTTPException(status_code=502, detail=f"Failed to load OSM map: {exc}") from exc

    summary = graph.summary()
    storage = get_storage_summary(MAPS_CACHE_DIR, SHARDS_CACHE_DIR, JOBS_CACHE_DIR)
    return {
        **summary,
        "map_summary": summary,
        "cached_maps": _scan_cached_maps(),
        "compiled_shards": storage["shards"],
        "storage": {k: v for k, v in storage.items() if k != "shards"},
    }


def _path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def _delete_installed_map_sync(
    key: str,
    kind: str,
    maps_dir: Path,
    shards_dir: Path,
    indices_dir: Path,
) -> dict[str, Any]:
    raw_key = str(key or "").strip()
    if not raw_key or ".." in raw_key or not MAP_KEY_RE.match(raw_key):
        raise ValueError(f"Invalid map key: {raw_key!r}")

    req_kind = str(kind or "auto").strip().lower()
    if req_kind not in ("auto", "city", "shard"):
        raise ValueError(f"Invalid map kind: {req_kind!r}")

    idx_root = indices_dir.resolve()
    freed_bytes = 0

    def _remove_index_files(cache_key: str) -> int:
        removed_b = 0
        if not indices_dir.exists():
            return 0
        for suffix in (".dgidx.npz", ".dgidx.tmp.npz"):
            idx_p = (indices_dir / f"{cache_key}{suffix}").resolve()
            if idx_p.is_relative_to(idx_root) and idx_p.is_file():
                removed_b += _path_size_bytes(idx_p)
                idx_p.unlink(missing_ok=True)
        return removed_b

    shard_candidate = raw_key[len("shard_"):] if raw_key.startswith("shard_") else raw_key
    is_shard = req_kind == "shard" or (
        req_kind == "auto"
        and (raw_key.startswith("shard_") or (shards_dir / shard_candidate).is_dir())
    )

    if is_shard:
        if not shard_candidate or ".." in shard_candidate or not MAP_KEY_RE.match(shard_candidate):
            raise ValueError(f"Invalid shard id: {raw_key!r}")
        shards_root = shards_dir.resolve()
        shard_dir = (shards_dir / shard_candidate).resolve()
        if not shard_dir.is_relative_to(shards_root) or shard_dir == shards_root:
            raise ValueError(f"Invalid shard path: {raw_key!r}")
        if not shard_dir.is_dir():
            raise FileNotFoundError(f"Installed shard '{shard_candidate}' not found.")
        freed_bytes += _path_size_bytes(shard_dir)
        shutil.rmtree(shard_dir)
        full_key = f"shard_{shard_candidate}"
        freed_bytes += _remove_index_files(full_key)
        return {
            "deleted_kind": "shard",
            "deleted_key": full_key,
            "shard_id": shard_candidate,
            "freed_mb": round(freed_bytes / (1024.0 * 1024.0), 2),
        }

    maps_root = maps_dir.resolve()
    meta_p = (maps_dir / f"{raw_key}.meta.json").resolve()
    npz_p = (maps_dir / f"{raw_key}.npz").resolve()
    if not meta_p.is_relative_to(maps_root) or not npz_p.is_relative_to(maps_root):
        raise ValueError(f"Invalid map path: {raw_key!r}")
    if not meta_p.exists() and not npz_p.exists():
        raise FileNotFoundError(f"Installed map '{raw_key}' not found.")
    freed_bytes += _path_size_bytes(meta_p) + _path_size_bytes(npz_p)
    meta_p.unlink(missing_ok=True)
    npz_p.unlink(missing_ok=True)
    freed_bytes += _remove_index_files(raw_key)
    return {
        "deleted_kind": "city",
        "deleted_key": raw_key,
        "shard_id": None,
        "freed_mb": round(freed_bytes / (1024.0 * 1024.0), 2),
    }


@app.post("/api/map/delete")
async def api_map_delete(req: MapDeleteRequest) -> dict[str, Any]:
    async with state.map_lock:
        try:
            res = await asyncio.to_thread(
                _delete_installed_map_sync,
                req.key,
                req.kind,
                MAPS_CACHE_DIR,
                SHARDS_CACHE_DIR,
                INDEX_CACHE_DIR,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to delete map key=%r kind=%r", req.key, req.kind)
            raise HTTPException(status_code=500, detail=f"Failed to delete map: {exc}") from exc

        active_cleared = False
        if state.active_graph is not None:
            ak = state.active_graph.cache_key
            if ak in (res["deleted_key"], req.key.strip()) or (
                res["shard_id"] and ak in (res["shard_id"], f"shard_{res['shard_id']}")
            ):
                state.active_graph = None
                state.active_index = None
                active_cleared = True

    storage = get_storage_summary(MAPS_CACHE_DIR, SHARDS_CACHE_DIR, JOBS_CACHE_DIR)
    return {
        "deleted_key": res["deleted_key"],
        "deleted_kind": res["deleted_kind"],
        "freed_mb": res["freed_mb"],
        "active_cleared": active_cleared,
        "map_summary": state.active_graph.summary() if state.active_graph is not None else None,
        "cached_maps": _scan_cached_maps(),
        "compiled_shards": storage["shards"],
        "storage": {k: v for k, v in storage.items() if k != "shards"},
    }


@app.post("/api/storage/prune")
async def api_storage_prune(req: StoragePruneRequest) -> dict[str, Any]:
    keep = set()
    if state.active_graph is not None:
        keep.add(state.active_graph.cache_key)
        keep.add(state.active_graph.cache_key.replace("shard_", ""))
    res = await asyncio.to_thread(
        prune_cache_lru, MAPS_CACHE_DIR, SHARDS_CACHE_DIR, JOBS_CACHE_DIR, float(req.max_total_mb), keep
    )
    return {
        "removed": res["removed"],
        "storage": {k: v for k, v in res["storage"].items() if k != "shards"},
        "compiled_shards": res["storage"]["shards"],
        "cached_maps": _scan_cached_maps(),
    }


def _run_stress_test_sync(graph: RoadGraph, req: StressTestRequest) -> dict[str, Any]:
    actual_seed = (
        int(req.seed)
        if req.seed is not None
        else int(np.random.default_rng().integers(1, 2_000_000_000))
    )
    route = graph.sample_realistic_route(
        min_length_m=600.0,
        max_length_m=1050.0,
        min_turns=int(req.min_turns),
        seed=actual_seed,
        prefer_roundabout=bool(req.prefer_roundabout),
    )

    rng = np.random.default_rng(actual_seed + 1337)
    clean_speed = np.asarray(route["speed_m_s"], dtype=np.float64)
    clean_yaw = np.asarray(route["yaw_rate_rad_s"], dtype=np.float64)

    speed_jitter = rng.normal(0.0, 0.35, size=len(clean_speed))
    noisy_speed = np.where(
        clean_speed > 0.25,
        np.maximum(0.0, clean_speed * float(req.scale_error) + speed_jitter),
        0.0,
    )
    yaw_sigma_rad = math.radians(float(req.yaw_noise_deg))
    noisy_yaw = clean_yaw + rng.normal(0.0, yaw_sigma_rad, size=len(clean_yaw))

    match_result = _match_on_graph_smart(
        graph=graph,
        timestamps=route["timestamps"],
        speed_m_s=noisy_speed,
        yaw_rate_rad_s=noisy_yaw,
        is_roundabout=route["is_roundabout"],
        is_tunnel=route["is_tunnel"],
        use_road_width_prior=False,
        inference_mode=req.inference_mode,
        top_k=5,
        seed=actual_seed,
    )

    gt_x = route["gt_x"]
    gt_y = route["gt_y"]
    candidates = match_result.get("candidates", [])
    matched_rank: int | None = None

    for cand in candidates:
        err = evaluate_route_match_error(graph, gt_x, gt_y, cand)
        cand["endpoint_error_m"] = err["endpoint_error_m"]
        cand["mean_route_error_m"] = err["mean_route_error_m"]
        cand["directed_overlap_pct"] = err["directed_overlap_pct"]
        cand["strict_pass"] = err["strict_pass"]
        if matched_rank is None and err["strict_pass"]:
            matched_rank = int(cand["rank"])

    top1_err = candidates[0]["endpoint_error_m"] if candidates else None
    top1_mean_err = candidates[0]["mean_route_error_m"] if candidates else None
    top1_overlap = candidates[0]["directed_overlap_pct"] if candidates else 0.0
    best_top3_err = min(c["endpoint_error_m"] for c in candidates[:3]) if candidates else None

    return {
        **match_result,
        "mode": "stress_test",
        "seed": actual_seed,
        "ground_truth": {
            "geojson_coords": route["geojson_coords"],
            "street_names": route["street_names"],
            "total_dist_m": route["total_dist_m"],
            "turn_count": route["turn_count"],
            "duration_sec": route["duration_sec"],
            "injected_scale_error": round(float(req.scale_error), 3),
            "injected_yaw_noise_deg": round(float(req.yaw_noise_deg), 2),
        },
        "eval": {
            "top1_error_m": top1_err,
            "top1_mean_route_error_m": top1_mean_err,
            "top1_overlap_pct": top1_overlap,
            "top1_strict_pass": bool(candidates[0]["strict_pass"]) if candidates else False,
            "best_top3_error_m": best_top3_err,
            "matched_rank": matched_rank,
        },
    }


@app.post("/api/stress-test")
async def api_stress_test(req: StressTestRequest) -> dict[str, Any]:
    graph = await _ensure_active_graph()
    try:
        return await asyncio.to_thread(_run_stress_test_sync, graph, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Stress test failed")
        raise HTTPException(status_code=500, detail=f"Stress test failed: {exc}") from exc


def _should_try_alt_optics(match_result: dict[str, Any]) -> bool:
    """Return True if a zero-download aspect-prior match failed to lock cleanly."""
    st = str(match_result.get("status_v2") or "")
    p_null = float((match_result.get("calibration") or {}).get("p_null", 1.0))
    return st in ("OUT_OF_MAP", "SEARCHING", "MULTI_MODAL_SYMMETRY") or p_null > 0.25


def _alt_optics_is_strictly_better(base_res: dict[str, Any], alt_res: dict[str, Any]) -> bool:
    """Adopt wide-radial zero-download rescue ONLY when it yields a clearly superior calibrated fit."""
    alt_cands = alt_res.get("candidates") or []
    if not alt_cands:
        return False
    alt_pnull = float((alt_res.get("calibration") or {}).get("p_null", 1.0))
    if alt_pnull >= 0.40:
        return False
    base_cands = base_res.get("candidates") or []
    if not base_cands:
        return True
    base_pnull = float((base_res.get("calibration") or {}).get("p_null", 1.0))
    alt_sc = float(alt_cands[0].get("score", -999.0))
    base_sc = float(base_cands[0].get("score", -999.0))
    if alt_pnull <= base_pnull - 0.15 and alt_sc >= base_sc - 1.0:
        return True
    if alt_sc >= base_sc + 4.0 and alt_pnull <= base_pnull + 0.05:
        return True
    return False


def _run_locate_video_sync(
    graph: RoadGraph,
    input_path: Path,
    preview_path: Path | None,
    fov_preset: str,
    max_duration_sec: float,
    inference_mode: str,
    speed_estimator: str,
    driving_side_clue: str,
    job_dir: Path,
    delete_raw_after: bool = True,
    hfov_deg: float | None = None,
) -> tuple[dict[str, Any], Path]:
    max_dur = float(np.clip(max_duration_sec, 10.0, 300.0))
    visual_context: dict[str, Any] | None = None
    try:
        from concurrent.futures import ThreadPoolExecutor

        def _run_vis() -> dict[str, Any] | None:
            if str(inference_mode).strip().lower() == "live":
                return None
            try:
                from driftgeist.visual_rerank import extract_visual_context

                return extract_visual_context(input_path, max_duration_sec=max_dur)
            except Exception as exc:
                logger.debug("Visual rerank extraction skipped: %s", exc)
                return None

        # Extract Stage 3.5 visual context concurrently with VO so wall-clock overhead is ~0s!
        with ThreadPoolExecutor(max_workers=1) as vis_pool:
            vis_fut = vis_pool.submit(_run_vis)
            vo = extract_video_motion(
                video_path=str(input_path),
                fov_preset=fov_preset,
                hfov_deg=hfov_deg,
                privacy_blur=False,
                target_fps=8.0,
                max_duration_sec=max_dur,
                output_preview_path=str(preview_path) if preview_path is not None else None,
                inference_mode=inference_mode,
                speed_estimator=speed_estimator,
                return_extended=True,
            )
            visual_context = vis_fut.result()

        if preview_path is not None and preview_path.exists() and preview_path.stat().st_size > 256:
            served_path = _ensure_h264_mp4(preview_path)
        else:
            served_path = job_dir / "preview.mp4"
            shutil.copyfile(input_path, served_path)
            served_path = _ensure_h264_mp4(served_path)
    finally:
        # Remove raw upload after clean preview transcode so disk cache stays compact
        if delete_raw_after and input_path.exists():
            input_path.unlink(missing_ok=True)

    ds_clue = driving_side_clue.strip().upper()
    if ds_clue not in ("RHT", "LHT"):
        ds_clue = vo.get("vo_v2", {}).get("driving_side_hint") or ""

    match_result = _match_on_graph_smart(
        graph=graph,
        timestamps=vo["timestamps"],
        speed_m_s=vo["speed_m_s"],
        yaw_rate_rad_s=vo["yaw_rate_rad_s"],
        is_roundabout=vo.get("is_roundabout"),
        is_tunnel=vo.get("is_tunnel"),
        use_road_width_prior=False,
        inference_mode=inference_mode,
        driving_side_hint=ds_clue or None,
        top_k=5,
        seed=42,
        visual_context=visual_context,
    )

    # Zero-download wide-dashcam rescue when running on aspect_prior (no AnyCalib/DepthPro installed)
    alt_vo = vo.get("alt_optics_vo")
    if alt_vo and str(inference_mode).strip().lower() != "live" and _should_try_alt_optics(match_result):
        alt_res = _match_on_graph_smart(
            graph=graph,
            timestamps=alt_vo["timestamps"],
            speed_m_s=alt_vo["speed_m_s"],
            yaw_rate_rad_s=alt_vo["yaw_rate_rad_s"],
            is_roundabout=alt_vo.get("is_roundabout"),
            is_tunnel=alt_vo.get("is_tunnel"),
            use_road_width_prior=False,
            inference_mode=inference_mode,
            driving_side_hint=ds_clue or None,
            top_k=5,
            seed=42,
            visual_context=visual_context,
        )
        if _alt_optics_is_strictly_better(match_result, alt_res):
            match_result = alt_res
            if isinstance(vo.get("meta"), dict):
                vo["meta"]["hfov_deg"] = alt_vo["hfov_deg"]
            if isinstance(vo.get("vo_v2"), dict):
                vo["vo_v2"]["fov_source"] = alt_vo["fov_source"]
                vo["vo_v2"]["k1_est"] = alt_vo["k1_est"]

    return (
        {
            **match_result,
            "mode": "video",
            "vo_meta": vo.get("meta", {}),
            "vo_v2": vo.get("vo_v2", {}),
            "entropy": vo.get("entropy", {}),
            "maneuvers": vo.get("maneuvers", []),
            "raw_deleted": bool(delete_raw_after),
            "fov_preset": fov_preset,
        },
        served_path,
    )


@app.post("/api/locate-video")
async def api_locate_video(
    video: UploadFile = File(...),
    fov_preset: str = Form("auto"),
    max_duration_sec: float = Form(180.0),
    inference_mode: str = Form("offline"),
    speed_estimator: str = Form("neural"),
    driving_side_clue: str = Form("auto"),
) -> dict[str, Any]:
    graph = await _ensure_active_graph()

    orig_name = video.filename or "clip.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        ext = ".mp4"

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_CACHE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"

    try:
        with input_path.open("wb") as out_f:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    finally:
        await video.close()

    if not input_path.exists() or input_path.stat().st_size == 0:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    preview_path = job_dir / "preview.mp4"

    try:
        payload, served_path = await asyncio.to_thread(
            _run_locate_video_sync,
            graph,
            input_path,
            preview_path,
            str(fov_preset),
            float(max_duration_sec),
            str(inference_mode),
            str(speed_estimator),
            str(driving_side_clue),
            job_dir,
            True,
        )
    except ValueError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Video geolocation failed for job=%s", job_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Video geolocation failed: {exc}") from exc

    job_meta = {
        "job_id": job_id,
        "original_filename": orig_name,
        "served_file": served_path.name,
    }
    (job_dir / "job.json").write_text(json.dumps(job_meta), encoding="utf-8")

    payload["job_id"] = job_id
    payload["video_url"] = f"/api/video/{job_id}"
    payload["filename"] = orig_name
    return payload


@app.post("/api/auto-locate")
async def api_auto_locate(
    video: UploadFile = File(...),
    storage_tier: str = Form("balanced"),
    fov_preset: str = Form("auto"),
    max_duration_sec: float = Form(180.0),
    inference_mode: str = Form("offline"),
    speed_estimator: str = Form("neural"),
    driving_side_clue: str = Form("auto"),
    region_hint: str = Form(""),
) -> StreamingResponse:
    """Worldwide Auto-Map Discovery: streams real-time SSE events across ranking, download, compile, search, and eviction."""
    orig_name = video.filename or "clip.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        ext = ".mp4"

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_CACHE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{ext}"

    try:
        with input_path.open("wb") as out_f:
            while True:
                chunk = await video.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    finally:
        await video.close()

    if not input_path.exists() or input_path.stat().st_size == 0:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    preview_path = job_dir / "preview.mp4"
    job = state.auto_registry.register(job_id)

    def _on_graph(selected_graph: RoadGraph) -> None:
        state.active_graph = selected_graph
        state.active_index = None

    def _worker() -> None:
        try:
            out = run_auto_discovery_sync(
                job=job,
                video_path=input_path,
                preview_path=preview_path,
                orig_filename=orig_name,
                storage_tier=storage_tier,
                fov_preset=fov_preset,
                max_duration_sec=float(max_duration_sec),
                inference_mode=inference_mode,
                speed_estimator=speed_estimator,
                driving_side_clue=driving_side_clue,
                region_hint=region_hint,
                maps_dir=MAPS_CACHE_DIR,
                shards_dir=SHARDS_CACHE_DIR,
                indices_dir=INDEX_CACHE_DIR,
                jobs_dir=JOBS_CACHE_DIR,
                extract_vo_fn=extract_video_motion,
                match_graph_fn=_match_on_graph_smart,
                ensure_h264_fn=_ensure_h264_mp4,
                on_graph_selected=_on_graph,
                delete_raw_after=True,
            )
            served = out["served_path"] if out else preview_path
            if served.exists():
                job_meta = {
                    "job_id": job_id,
                    "original_filename": orig_name,
                    "served_file": served.name,
                }
                (job_dir / "job.json").write_text(json.dumps(job_meta), encoding="utf-8")
        except Exception as exc:
            logger.exception("Auto-discovery failed for job=%s", job_id)
            job.emit("error", {"detail": str(exc)})
        finally:
            if input_path.exists():
                input_path.unlink(missing_ok=True)
            job.finish()

    import threading
    t = threading.Thread(target=_worker, name=f"auto-locate-{job_id}", daemon=True)
    t.start()

    async def _sse_gen():
        import queue as _q
        while True:
            try:
                ev = await asyncio.to_thread(job.events.get, True, 1.0)
            except _q.Empty:
                yield ": heartbeat\n\n"
                continue
            if ev is None:
                break
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(
        _sse_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/auto-locate/{job_id}/cancel")
async def api_auto_locate_cancel(job_id: str) -> dict[str, Any]:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job id.")
    ok = state.auto_registry.cancel(job_id)
    return {"job_id": job_id, "cancelled": bool(ok)}


@app.get("/api/benchmarks/samples")
async def api_benchmark_samples() -> dict[str, Any]:
    """List real-world GT driving clips available locally for one-click accuracy demos."""
    if not BENCHMARKS_MANIFEST.exists():
        return {"samples": []}
    try:
        data = json.loads(BENCHMARKS_MANIFEST.read_text(encoding="utf-8"))
        samples = data.get("clips") or data.get("samples") or []
        return {"samples": samples}
    except Exception:
        return {"samples": []}


@app.post("/api/benchmarks/run-sample")
async def api_benchmark_run_sample(req: RunSampleRequest) -> dict[str, Any]:
    """Run a local manifest benchmark clip in 1 click (with fail-closed privacy blur & GT evaluation)."""
    if not BENCHMARKS_MANIFEST.exists():
        raise HTTPException(status_code=404, detail="Benchmark manifest not found.")
    try:
        manifest = json.loads(BENCHMARKS_MANIFEST.read_text(encoding="utf-8"))
        samples = manifest.get("clips") or manifest.get("samples") or []
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read benchmark manifest: {exc}") from exc

    clip = next((s for s in samples if str(s.get("drive_id", "")) == req.drive_id), None)
    if clip is None:
        raise HTTPException(status_code=404, detail=f"Reference clip '{req.drive_id}' not found.")

    data_root = BENCHMARKS_MANIFEST.parent.resolve()
    v_rel = clip.get("video_file") or clip.get("video_path")
    if not v_rel:
        raise HTTPException(status_code=404, detail="Clip video path missing.")
    vpath = (data_root / str(v_rel)).resolve()
    if data_root not in vpath.parents or not vpath.is_file():
        raise HTTPException(status_code=404, detail="Reference clip video file missing on host.")

    # Resolve target coordinates/bbox for this reference clip so 1-click Run
    # can auto-load a matching local city extract when the active map doesn't cover the full route.
    target_latlon: tuple[float, float] | None = None
    target_bbox: tuple[float, float, float, float] | None = None
    if clip.get("has_gt") and clip.get("gt_file"):
        gt_probe = (data_root / str(clip["gt_file"])).resolve()
        if data_root in gt_probe.parents and gt_probe.is_file():
            try:
                gt_meta = json.loads(gt_probe.read_text(encoding="utf-8"))
                glat = np.asarray(gt_meta["lat"], dtype=np.float64)
                glon = np.asarray(gt_meta["lon"], dtype=np.float64)
                if len(glat) > 0 and len(glon) > 0:
                    target_latlon = (float(np.mean(glat)), float(np.mean(glon)))
                    target_bbox = (
                        float(np.min(glat)),
                        float(np.min(glon)),
                        float(np.max(glat)),
                        float(np.max(glon)),
                    )
            except Exception:
                target_latlon = None
                target_bbox = None
    if target_latlon is None and isinstance(clip.get("start_latlon"), (list, tuple)) and len(clip["start_latlon"]) == 2:
        try:
            target_latlon = (float(clip["start_latlon"][0]), float(clip["start_latlon"][1]))
        except Exception:
            target_latlon = None

    def _graph_covers_clip(g: RoadGraph | None) -> bool:
        if g is None:
            return False
        if target_bbox is not None:
            s_lat, w_lon, n_lat, e_lon = g.bbox
            gs, gw, gn, ge = target_bbox
            pad = 0.0025  # ~250 m margin so route never clips a map edge
            return bool(s_lat + pad <= gs and gn <= n_lat - pad and w_lon + pad <= gw and ge <= e_lon - pad)
        if target_latlon is not None:
            s_lat, w_lon, n_lat, e_lon = g.bbox
            la, lo = target_latlon
            return bool(s_lat <= la <= n_lat and w_lon <= lo <= e_lon)
        reg = str(clip.get("region") or "").split(",")[0].strip().lower()
        return bool(reg and reg in str(g.name or "").lower())

    auto_loaded_map = False
    if req.auto_load_map and not _graph_covers_clip(state.active_graph):
        map_query = (
            f"{target_latlon[0]:.4f}, {target_latlon[1]:.4f}"
            if target_latlon is not None
            else str(clip.get("region") or "").strip()
        )
        if map_query:
            async with state.map_lock:
                if not _graph_covers_clip(state.active_graph):
                    try:
                        loaded = await asyncio.to_thread(
                            load_or_fetch_city_graph, map_query, 4.5, MAPS_CACHE_DIR, False
                        )
                        state.active_graph = loaded
                        state.active_index = None
                        auto_loaded_map = True
                    except Exception as exc:
                        logger.warning("Auto-load map failed for sample %s (%s): %s", req.drive_id, map_query, exc)

    graph = await _ensure_active_graph()

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_CACHE_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    preview_path = job_dir / "preview.mp4"

    ds_clue = req.driving_side_clue.strip()
    if ds_clue.lower() == "auto" and clip.get("driving_side") in ("RHT", "LHT"):
        ds_clue = str(clip["driving_side"])
    hfov_override = None
    if req.fov_preset.strip().lower() == "auto":
        # Only pass true calibrated intrinsics (never rough diagonal/approx specs like 115 deg)
        raw_fov = clip.get("hfov_deg")
        if raw_fov is not None:
            hfov_override = float(raw_fov)

    try:
        payload, served_path = await asyncio.to_thread(
            _run_locate_video_sync,
            graph,
            vpath,
            preview_path,
            str(req.fov_preset),
            float(req.max_duration_sec),
            str(req.inference_mode),
            str(req.speed_estimator),
            ds_clue,
            job_dir,
            False,  # NEVER delete local benchmark source video!
            hfov_override,
        )
    except ValueError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Sample benchmark run failed for drive_id=%s", req.drive_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Sample run failed: {exc}") from exc

    job_meta = {
        "job_id": job_id,
        "original_filename": vpath.name,
        "served_file": served_path.name,
    }
    (job_dir / "job.json").write_text(json.dumps(job_meta), encoding="utf-8")

    # Attach optional Ground-Truth polyline + symmetric evaluation scorecard if clip has GT
    gt_geojson_coords: list[list[float]] | None = None
    gt_in_active_map: bool | None = None
    evaluation: dict[str, Any] | None = None
    if clip.get("has_gt") and clip.get("gt_file"):
        gt_path = (data_root / str(clip["gt_file"])).resolve()
        if data_root in gt_path.parents and gt_path.is_file():
            try:
                gt = json.loads(gt_path.read_text(encoding="utf-8"))
                gt_lat = np.asarray(gt["lat"], dtype=np.float64)
                gt_lon = np.asarray(gt["lon"], dtype=np.float64)
                step_sub = max(1, len(gt_lat) // 240)
                gt_geojson_coords = [
                    [round(float(lo), 6), round(float(la), 6)]
                    for lo, la in zip(gt_lon[::step_sub], gt_lat[::step_sub])
                ]
                s_lat, w_lon, n_lat, e_lon = graph.bbox
                mid_lat, mid_lon = float(np.mean(gt_lat)), float(np.mean(gt_lon))
                gt_in_active_map = bool(s_lat <= mid_lat <= n_lat and w_lon <= mid_lon <= e_lon)
                cands = payload.get("candidates") or []
                if gt_in_active_map and cands:
                    gt_x, gt_y = latlon_to_enu(gt_lat, gt_lon, graph.origin_lat, graph.origin_lon)
                    ev1 = evaluate_route_match_error(graph, gt_x, gt_y, cands[0])
                    best_rank = None
                    best_top3 = ev1["symmetric_route_error_m"]
                    for c in cands[:3]:
                        evc = evaluate_route_match_error(graph, gt_x, gt_y, c)
                        best_top3 = min(best_top3, evc["symmetric_route_error_m"])
                        if best_rank is None and (
                            evc["strict_pass"]
                            or (evc["endpoint_error_m"] <= 45.0 and evc["directed_overlap_pct"] >= 80.0)
                        ):
                            best_rank = int(c["rank"])
                    evaluation = {
                        **ev1,
                        "best_top3_mean_error_m": round(float(best_top3), 2),
                        "best_matching_rank": best_rank,
                    }
            except Exception as exc:
                logger.warning("GT overlay attachment skipped for %s: %s", req.drive_id, exc)

    payload["job_id"] = job_id
    payload["video_url"] = f"/api/video/{job_id}"
    payload["filename"] = vpath.name
    payload["sample_drive_id"] = req.drive_id
    payload["sample_region"] = clip.get("region")
    payload["auto_loaded_map"] = auto_loaded_map
    if auto_loaded_map:
        payload["map_summary"] = graph.summary()
    if gt_geojson_coords is not None:
        payload["gt_geojson_coords"] = gt_geojson_coords
    if gt_in_active_map is not None:
        payload["gt_in_active_map"] = gt_in_active_map
    if evaluation is not None:
        payload["evaluation"] = evaluation
    return payload


@app.get("/api/video/{job_id}")
async def api_video(job_id: str) -> FileResponse:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job id.")
    job_dir = JOBS_CACHE_DIR / job_id
    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail="Video job not found.")

    target: Path | None = None
    job_meta_path = job_dir / "job.json"
    if job_meta_path.exists():
        try:
            meta = json.loads(job_meta_path.read_text(encoding="utf-8"))
            cand = job_dir / str(meta.get("served_file", ""))
            if cand.is_file() and cand.resolve().parent == job_dir.resolve():
                target = cand
        except Exception:
            target = None

    if target is None:
        preview = job_dir / "preview.mp4"
        if preview.is_file():
            target = preview

    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail="Video preview asset not available.")

    ext = target.suffix.lower()
    media_type = {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
    }.get(ext, "application/octet-stream")
    return FileResponse(path=str(target), media_type=media_type, filename=target.name)


class _NoCacheStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Any) -> Any:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


if WEB_DIR.exists():
    app.mount("/", _NoCacheStaticFiles(directory=str(WEB_DIR), html=True), name="web")
