"""FastAPI server for DRIFTGEIST — Global GPS-free video/trajectory geolocation."""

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
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from driftgeist import __version__
from driftgeist.matcher import evaluate_route_match_error, match_trajectory_to_osm
from driftgeist.osm_graph import (
    BUILTIN_CITIES,
    DEFAULT_CACHE_DIR,
    RoadGraph,
    load_or_fetch_city_graph,
)
from driftgeist.video_vo import FOV_PRESETS, extract_video_motion

logger = logging.getLogger("driftgeist.server")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent / "web"
MAPS_CACHE_DIR = DEFAULT_CACHE_DIR
JOBS_CACHE_DIR = PROJECT_ROOT / "cache" / "jobs"

PRESET_CITIES: list[str] = [
    "Lisbon",
    "Tokyo",
    "London",
    "San Francisco",
    "Paris",
    "Karlsruhe",
    "New York",
    "São Paulo",
    "Sydney",
    "Singapore",
]

DEFAULT_FOV_PRESETS: dict[str, Any] = {
    "auto": {"label": "Auto Detect", "hfov_deg": None},
    "phone_wide": {"label": "Phone Wide (75°)", "hfov_deg": 75.0},
    "dashcam": {"label": "Dashcam (105°)", "hfov_deg": 105.0},
    "action_cam": {"label": "Action Cam (125°)", "hfov_deg": 125.0},
    "narrow": {"label": "Standard / Narrow (60°)", "hfov_deg": 60.0},
}

JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


class _ServerState:
    def __init__(self) -> None:
        self.active_graph: RoadGraph | None = None
        self.map_lock = asyncio.Lock()
        self.initial_city: str | None = os.environ.get("DRIFTGEIST_CITY") or None
        self.initial_radius_km: float = float(os.environ.get("DRIFTGEIST_RADIUS_KM", "3.0"))


state = _ServerState()


def configure_startup(city: str | None = None, radius_km: float = 3.0) -> None:
    """Optionally specify a city & radius to preload when FastAPI starts."""
    state.initial_city = city
    state.initial_radius_km = float(radius_km)


def _import_video_vo() -> tuple[Any, Any]:
    """Return the video visual odometry extractor and FOV presets."""
    return extract_video_motion, FOV_PRESETS


def _serialize_fov_presets() -> list[dict[str, Any]]:
    _, raw_presets = _import_video_vo()
    source = raw_presets if raw_presets else DEFAULT_FOV_PRESETS
    out: list[dict[str, Any]] = []

    if isinstance(source, dict):
        for key, val in source.items():
            k_str = str(key)
            if isinstance(val, dict):
                hfov = val.get("hfov_deg", val.get("fov_deg", val.get("fov")))
                label = val.get("label") or _format_fov_label(k_str, hfov)
                out.append({"id": k_str, "label": str(label), "hfov_deg": hfov})
            elif isinstance(val, (int, float)):
                out.append(
                    {
                        "id": k_str,
                        "label": _format_fov_label(k_str, float(val)),
                        "hfov_deg": float(val),
                    }
                )
            elif val is None:
                out.append({"id": k_str, "label": _format_fov_label(k_str, None), "hfov_deg": None})
            else:
                out.append({"id": k_str, "label": str(val), "hfov_deg": None})
    elif isinstance(source, (list, tuple)):
        for item in source:
            if isinstance(item, dict) and "id" in item:
                out.append(item)
            else:
                s = str(item)
                out.append({"id": s, "label": _format_fov_label(s, None), "hfov_deg": None})

    return out


def _format_fov_label(key: str, hfov_deg: float | None) -> str:
    if key.lower() == "auto":
        return "Auto Detect" if hfov_deg is None else f"Auto ({hfov_deg:.0f}°)"
    base = key.replace("_", " ").replace("-", " ").title()
    if hfov_deg is not None:
        return f"{base} ({hfov_deg:.0f}°)"
    return base


def _get_chip_info() -> dict[str, Any]:
    chip = platform.processor() or platform.machine() or "Unknown CPU"
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            brand = proc.stdout.strip()
            if brand:
                chip = brand
        except Exception:
            pass
    return {
        "chip": chip,
        "arch": platform.machine(),
        "cores": os.cpu_count() or 1,
        "os": platform.system(),
    }


def _scan_cached_maps(cache_dir: Path = MAPS_CACHE_DIR) -> list[dict[str, Any]]:
    """Scan ``cache/maps/*.meta.json`` for cached city graphs without loading heavy NPZs."""
    if not cache_dir.exists():
        return []
    entries: list[tuple[float, dict[str, Any]]] = []
    for meta_path in cache_dir.glob("*.meta.json"):
        cache_key = meta_path.name[: -len(".meta.json")]
        npz_path = cache_dir / f"{cache_key}.npz"
        if not npz_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            mtime = meta_path.stat().st_mtime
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
                    },
                )
            )
        except Exception as exc:
            logger.warning("Skipping unreadable cached map meta %s: %s", meta_path, exc)
    entries.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in entries]


def _load_startup_cached_map() -> RoadGraph | None:
    """Auto-load Lisbon if cached, or the most recent cached map in ``cache/maps/``."""
    cached = _scan_cached_maps()
    if not cached:
        return None
    # Prefer cached Lisbon by default
    lisbon_entry = next((m for m in cached if "lisbon" in m["name"].lower()), None)
    target = lisbon_entry or cached[0]
    try:
        graph = RoadGraph.load(target["cache_key"], cache_dir=MAPS_CACHE_DIR)
        if graph is not None:
            logger.info(
                "Auto-loaded cached map: %s (%d edges, %.1f km)",
                graph.name,
                graph.num_edges,
                graph.total_road_km,
            )
        return graph
    except Exception as exc:
        logger.warning("Failed to auto-load cached map %s: %s", target["cache_key"], exc)
        return None


async def _ensure_active_graph() -> RoadGraph:
    """Return the active graph, lazily loading cached Lisbon (or fetching Lisbon 3.0 km)."""
    if state.active_graph is not None:
        return state.active_graph
    async with state.map_lock:
        if state.active_graph is not None:
            return state.active_graph
        graph = await asyncio.to_thread(_load_startup_cached_map)
        if graph is None:
            graph = await asyncio.to_thread(
                load_or_fetch_city_graph,
                "Lisbon",
                3.0,
                MAPS_CACHE_DIR,
            )
        state.active_graph = graph
        return graph


def _ensure_h264_mp4(video_path: Path) -> Path:
    """Ensure preview video is browser-playable H.264 MP4 when ffmpeg is available."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists():
        return video_path

    # Check if already H.264 using ffprobe if available
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        try:
            probe = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                timeout=8.0,
                check=False,
            )
            if probe.stdout.strip().lower() in ("h264", "avc1"):
                return video_path
        except Exception:
            pass

    h264_path = video_path.with_name(f"{video_path.stem}_h264.mp4")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(h264_path),
            ],
            capture_output=True,
            text=True,
            timeout=90.0,
            check=False,
        )
        if proc.returncode == 0 and h264_path.exists() and h264_path.stat().st_size > 0:
            h264_path.replace(video_path)
    except Exception as exc:
        logger.warning("ffmpeg H.264 transcode skipped for %s: %s", video_path, exc)
        if h264_path.exists():
            h264_path.unlink(missing_ok=True)
    return video_path


@asynccontextmanager
async def lifespan(_app: FastAPI):
    JOBS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if state.initial_city:
        try:
            graph = await asyncio.to_thread(
                load_or_fetch_city_graph,
                state.initial_city,
                state.initial_radius_km,
                MAPS_CACHE_DIR,
            )
            state.active_graph = graph
        except Exception as exc:
            logger.warning("Could not preload city '%s': %s; falling back to cache", state.initial_city, exc)
            state.active_graph = await asyncio.to_thread(_load_startup_cached_map)
    else:
        state.active_graph = await asyncio.to_thread(_load_startup_cached_map)
    yield


app = FastAPI(
    title="DRIFTGEIST",
    description="Global GPS-free video & trajectory geolocation via OpenStreetMap turn geometry",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------


class MapLoadRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    radius_km: float = Field(default=3.0, ge=0.5, le=15.0)
    force_refresh: bool = False


class StressTestRequest(BaseModel):
    scale_error: float = Field(default=1.15, ge=0.55, le=1.80)
    yaw_noise_deg: float = Field(default=4.0, ge=0.0, le=20.0)
    min_turns: int = Field(default=4, ge=2, le=8)
    prefer_roundabout: bool = False
    seed: int | None = None


# ---------------------------------------------------------------------------
# API Endpoints (strictly registered BEFORE mounting static files!)
# ---------------------------------------------------------------------------


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    chip_info = _get_chip_info()
    extract_fn, _ = _import_video_vo()
    return {
        "version": __version__,
        "chip": chip_info["chip"],
        "system": chip_info,
        "map_summary": state.active_graph.summary() if state.active_graph is not None else None,
        "cached_maps": _scan_cached_maps(),
        "preset_cities": PRESET_CITIES,
        "builtin_cities": sorted(
            {display for (_, _, display) in BUILTIN_CITIES.values()}
        ),
        "fov_presets": _serialize_fov_presets(),
        "video_vo_ready": extract_fn is not None,
    }


@app.post("/api/map/load")
async def api_map_load(req: MapLoadRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Map query cannot be empty.")

    async with state.map_lock:
        try:
            # Allow instant loading by direct cache_key if passed
            if query.startswith("osm_") and not req.force_refresh:
                loaded = await asyncio.to_thread(RoadGraph.load, query, MAPS_CACHE_DIR)
                if loaded is not None:
                    state.active_graph = loaded
                    summary = loaded.summary()
                    return {
                        **summary,
                        "map_summary": summary,
                        "cached_maps": _scan_cached_maps(),
                    }

            graph = await asyncio.to_thread(
                load_or_fetch_city_graph,
                query,
                float(req.radius_km),
                MAPS_CACHE_DIR,
                bool(req.force_refresh),
            )
            state.active_graph = graph
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Map load failed for query=%r", query)
            raise HTTPException(status_code=502, detail=f"Failed to load OSM map: {exc}") from exc

    summary = graph.summary()
    return {
        **summary,
        "map_summary": summary,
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

    # Realistic monocular drift: persistent scale bias + mild velocity jitter + gyro/VO yaw noise
    speed_jitter = rng.normal(0.0, 0.35, size=len(clean_speed))
    noisy_speed = np.where(
        clean_speed > 0.25,
        np.maximum(0.0, clean_speed * float(req.scale_error) + speed_jitter),
        0.0,
    )
    yaw_sigma_rad = math.radians(float(req.yaw_noise_deg))
    noisy_yaw = clean_yaw + rng.normal(0.0, yaw_sigma_rad, size=len(clean_yaw))

    match_result = match_trajectory_to_osm(
        graph=graph,
        timestamps=route["timestamps"],
        speed_m_s=noisy_speed,
        yaw_rate_rad_s=noisy_yaw,
        is_roundabout=route["is_roundabout"],
        is_tunnel=route["is_tunnel"],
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
        if matched_rank is None and (
            err["endpoint_error_m"] <= 95.0 or err["mean_route_error_m"] <= 45.0
        ):
            matched_rank = int(cand["rank"])

    top1_err = candidates[0]["endpoint_error_m"] if candidates else None
    top1_mean_err = candidates[0]["mean_route_error_m"] if candidates else None
    best_top3_err = (
        min(c["endpoint_error_m"] for c in candidates[:3]) if candidates else None
    )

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


def _run_locate_video_sync(
    graph: RoadGraph,
    input_path: Path,
    preview_path: Path | None,
    privacy_blur: bool,
    blur_ksize: int,
    fov_preset: str,
    max_duration_sec: float,
    job_dir: Path,
) -> tuple[dict[str, Any], Path]:
    extract_video_motion, _ = _import_video_vo()
    if extract_video_motion is None:
        raise RuntimeError(
            "Video visual odometry module (driftgeist.video_vo) is not available yet."
        )

    # Ensure blur kernel size is odd and >= 3
    ksize = max(3, int(blur_ksize))
    if ksize % 2 == 0:
        ksize += 1

    vo = extract_video_motion(
        video_path=str(input_path),
        fov_preset=fov_preset,
        privacy_blur=privacy_blur,
        blur_ksize=ksize,
        target_fps=8.0,
        max_duration_sec=float(np.clip(max_duration_sec, 10.0, 240.0)),
        output_preview_path=str(preview_path) if preview_path is not None else None,
    )

    # Determine the best browser-playable video file for this job
    served_path = input_path
    if preview_path is not None and preview_path.exists() and preview_path.stat().st_size > 0:
        served_path = _ensure_h264_mp4(preview_path)
    elif input_path.suffix.lower() != ".mp4":
        # Fallback: transcode non-mp4 upload if VO didn't write a preview
        fallback_preview = job_dir / "preview.mp4"
        shutil.copyfile(input_path, fallback_preview)
        served_path = _ensure_h264_mp4(fallback_preview)

    match_result = match_trajectory_to_osm(
        graph=graph,
        timestamps=vo["timestamps"],
        speed_m_s=vo["speed_m_s"],
        yaw_rate_rad_s=vo["yaw_rate_rad_s"],
        is_roundabout=vo.get("is_roundabout"),
        is_tunnel=vo.get("is_tunnel"),
        use_road_width_prior=True,
        top_k=5,
        seed=42,
    )

    return (
        {
            **match_result,
            "mode": "video",
            "vo_meta": vo.get("meta", {}),
            "privacy_blur": bool(privacy_blur),
            "blur_ksize": ksize if privacy_blur else 0,
            "fov_preset": fov_preset,
        },
        served_path,
    )


@app.post("/api/locate-video")
async def api_locate_video(
    video: UploadFile = File(...),
    privacy_blur: bool = Form(False),
    blur_ksize: int = Form(35),
    fov_preset: str = Form("auto"),
    max_duration_sec: float = Form(90.0),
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
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    needs_preview = bool(privacy_blur) or ext != ".mp4"
    preview_path = (job_dir / "preview.mp4") if needs_preview else None

    try:
        payload, served_path = await asyncio.to_thread(
            _run_locate_video_sync,
            graph,
            input_path,
            preview_path,
            bool(privacy_blur),
            int(blur_ksize),
            str(fov_preset),
            float(max_duration_sec),
            job_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Video geolocation failed for job=%s", job_id)
        raise HTTPException(status_code=500, detail=f"Video geolocation failed: {exc}") from exc

    job_meta = {
        "job_id": job_id,
        "original_filename": orig_name,
        "served_file": served_path.name,
        "privacy_blur": bool(privacy_blur),
    }
    (job_dir / "job.json").write_text(json.dumps(job_meta), encoding="utf-8")

    payload["job_id"] = job_id
    payload["video_url"] = f"/api/video/{job_id}"
    payload["filename"] = orig_name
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
        else:
            inputs = sorted(job_dir.glob("input.*"))
            if inputs:
                target = inputs[0]

    if target is None or not target.is_file():
        raise HTTPException(status_code=404, detail="Video asset not found.")

    ext = target.suffix.lower()
    media_type = {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
    }.get(ext, "application/octet-stream")

    return FileResponse(path=str(target), media_type=media_type, filename=target.name)


# ---------------------------------------------------------------------------
# Static Frontend Mount (MUST stay after all /api/* routes!)
# ---------------------------------------------------------------------------

if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
