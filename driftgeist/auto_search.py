"""Worldwide Auto-Map Discovery Engine for DRIFTGEIST v3.

Orchestrates zero-clue, planet-scale GPS-free video geolocation:
  1. Runs Neural Metric VO ONCE on the clean uploaded video.
  2. Runs Stage 0 StreetCLIP hierarchical visual geo-prior over 554 Geofabrik regions
     (fused with VO driving-side cue & optional user region hint).
  3. Streams download -> Rust compile -> 3-channel index -> exact Stage-3 match across
     top-ranked regions adapted to 3 storage tiers:
       * ``lean``     (<= 2 GB): 1 worker, streams & deletes non-matching shards immediately.
       * ``balanced`` (<= 8 GB): 2 workers (parallel prefetch/compile), 8 GB LRU cache.
       * ``wide``     (<= 32 GB): 3 workers (parallel prefetch/compile), 32 GB LRU cache.
  4. Emits real-time structured progress events suitable for Server-Sent Events (SSE)
     and stops immediately on a verified geometric lock (or cancel request).
"""

from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from driftgeist.geo_prior import STORAGE_TIERS, StreetClipGeoPrior
from driftgeist.geofabrik_catalog import (
    compile_geofabrik_region,
    get_catalog,
    get_storage_summary,
    prune_cache_lru,
)
from driftgeist.osm_graph import RoadGraph

logger = logging.getLogger("driftgeist.auto_search")


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / (1024.0 * 1024.0)
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total / (1024.0 * 1024.0)


def _evict_region_artifacts(region_id: str, shards_dir: Path, indices_dir: Path) -> float:
    """Remove a compiled shard and its cached hybrid retrieval indices; return freed MB."""
    freed = 0.0
    shard_dir = shards_dir / region_id
    if shard_dir.exists():
        freed += _dir_size_mb(shard_dir)
        shutil.rmtree(shard_dir, ignore_errors=True)
    if indices_dir.exists():
        for p in indices_dir.glob(f"*{region_id}*"):
            freed += _dir_size_mb(p)
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
    return round(freed, 2)


def is_verified_auto_lock(match_result: dict[str, Any]) -> bool:
    """Strict early-stop gate for worldwide auto-discovery (zero false locks!)."""
    status = str(match_result.get("status_v2") or "")
    cal = match_result.get("calibration") or {}
    p_null = float(cal.get("p_null", 1.0))
    top_conf = float(match_result.get("top_confidence_pct", 0.0))
    cands = match_result.get("candidates") or []
    top1 = cands[0] if cands else {}

    if status == "PINPOINT_LOCK" and p_null < 0.12 and top_conf >= 75.0:
        return True
    if (
        status == "ROAD_IDENTIFIED"
        and p_null < 0.05
        and top_conf >= 88.0
        and float(top1.get("bend_rms_deg", 99.0)) <= 3.8
        and float(top1.get("heading_mae_deg", 99.0)) <= 10.0
    ):
        return True
    return False


def _rank_match_quality(match_result: dict[str, Any]) -> tuple[int, float, float]:
    """Comparable key for picking the best region result when no hard lock was reached."""
    status = str(match_result.get("status_v2") or "OUT_OF_MAP")
    tier_rank = {
        "PINPOINT_LOCK": 5,
        "ROAD_IDENTIFIED": 4,
        "REGION_IDENTIFIED": 3,
        "MULTI_MODAL_SYMMETRY": 2,
        "SEARCHING": 1,
        "OUT_OF_MAP": 0,
    }.get(status, 0)
    cal = match_result.get("calibration") or {}
    p_null = float(cal.get("p_null", 1.0))
    conf = float(match_result.get("top_confidence_pct", 0.0))
    return (tier_rank, -p_null, conf)


class AutoSearchJob:
    """Thread-safe container for a single streaming Auto Discovery job."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self.events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.cancel_event = threading.Event()
        self.created_at = time.time()
        self.done = False

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        self.events.put(
            {
                "type": event_type,
                "job_id": self.job_id,
                "ts_ms": int(time.time() * 1000),
                **data,
            }
        )

    def finish(self) -> None:
        self.done = True
        self.events.put(None)

    def cancel(self) -> None:
        self.cancel_event.set()


class AutoSearchRegistry:
    """Tracks live Auto Discovery jobs for cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, AutoSearchJob] = {}

    def register(self, job_id: str) -> AutoSearchJob:
        job = AutoSearchJob(job_id)
        with self._lock:
            # Clean old finished jobs (> 30 min)
            now = time.time()
            stale = [jid for jid, j in self._jobs.items() if j.done and (now - j.created_at) > 1800]
            for jid in stale:
                self._jobs.pop(jid, None)
            self._jobs[job_id] = job
        return job

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return False
        job.cancel()
        return True


def run_auto_discovery_sync(
    job: AutoSearchJob,
    video_path: Path,
    preview_path: Path,
    orig_filename: str,
    storage_tier: str,
    fov_preset: str,
    max_duration_sec: float,
    inference_mode: str,
    speed_estimator: str,
    driving_side_clue: str,
    region_hint: str,
    maps_dir: Path,
    shards_dir: Path,
    indices_dir: Path,
    jobs_dir: Path,
    extract_vo_fn: Callable[..., dict[str, Any]],
    match_graph_fn: Callable[..., dict[str, Any]],
    ensure_h264_fn: Callable[[Path], Path],
    on_graph_selected: Callable[[RoadGraph], None] | None = None,
    delete_raw_after: bool = True,
) -> dict[str, Any] | None:
    """Execute full Worldwide Auto-Map Discovery and stream events to ``job``."""
    t_total0 = time.perf_counter()
    tier_key = str(storage_tier or "balanced").strip().lower()
    tier_cfg = STORAGE_TIERS.get(tier_key, STORAGE_TIERS["balanced"])
    shards_dir.mkdir(parents=True, exist_ok=True)
    indices_dir.mkdir(parents=True, exist_ok=True)

    job.emit(
        "started",
        {
            "filename": orig_filename,
            "storage_tier": tier_cfg["id"],
            "tier_config": tier_cfg,
            "video_url": f"/api/video/{job.job_id}",
        },
    )

    served_path = preview_path
    try:
        # ---- STAGE 0 + STAGE 1: Extract Neural Metric VO & Visual Geo-Prior BEFORE deleting raw ----
        if job.cancel_event.is_set():
            job.emit("cancelled", {"message": "Cancelled before VO extraction.", "regions_searched": 0})
            return None

        job.emit(
            "vo_progress",
            {
                "stage": "extracting_vo",
                "message": "Extracting motion telemetry with Hybrid Epipolar VO (v5)...",
            },
        )
        t_vo0 = time.perf_counter()
        max_dur_clamped = float(max(10.0, min(300.0, max_duration_sec)))
        visual_context: dict[str, Any] | None = None

        def _extract_vis_bg() -> dict[str, Any] | None:
            if str(inference_mode).strip().lower() == "live":
                return None
            try:
                from driftgeist.visual_rerank import extract_visual_context

                return extract_visual_context(video_path, max_duration_sec=max_dur_clamped)
            except Exception as exc:
                logger.debug("Auto-search visual rerank extraction skipped: %s", exc)
                return None

        with ThreadPoolExecutor(max_workers=1) as vis_pool:
            vis_fut = vis_pool.submit(_extract_vis_bg)
            vo = extract_vo_fn(
                video_path=str(video_path),
                fov_preset=fov_preset,
                target_fps=8.0,
                max_duration_sec=max_dur_clamped,
                output_preview_path=str(preview_path),
                inference_mode=inference_mode,
                speed_estimator=speed_estimator,
                return_extended=True,
            )
            vo_ms = round((time.perf_counter() - t_vo0) * 1000.0, 1)
            visual_context = vis_fut.result()

        if preview_path.exists() and preview_path.stat().st_size > 256:
            served_path = ensure_h264_fn(preview_path)
        else:
            shutil.copyfile(video_path, preview_path)
            served_path = ensure_h264_fn(preview_path)

        user_ds_clue = str(driving_side_clue or "").strip().upper()
        if user_ds_clue not in ("RHT", "LHT"):
            user_ds_clue = ""
        vo_ds_hint = str(vo.get("vo_v2", {}).get("driving_side_hint") or "").upper()
        if vo_ds_hint not in ("RHT", "LHT"):
            vo_ds_hint = ""
        ds_clue = user_ds_clue or vo_ds_hint

        vo_meta = vo.get("meta") or {}
        entropy = vo.get("entropy") or {}
        job.emit(
            "vo_done",
            {
                "duration_sec": float(vo_meta.get("duration_sec", 0.0)),
                "total_dist_m": float(entropy.get("total_dist_m", 0.0)),
                "maneuver_count": int(entropy.get("maneuver_count", 0)),
                "driving_side_hint": ds_clue or None,
                "vo_engine": str(vo_meta.get("speed_estimator", speed_estimator)),
                "elapsed_ms": vo_ms,
            },
        )

        if job.cancel_event.is_set():
            job.emit("cancelled", {"message": "Cancelled after VO extraction.", "regions_searched": 0})
            return None

        # Stage 0: StreetCLIP Worldwide Visual Geo-Prior (runs on clean video frames!)
        # Only enforce hard RHT/LHT filtering when explicitly requested by the user —
        # VO roundabout heuristics can fire on sharp U-turns/loops and must never veto StreetCLIP!
        job.emit(
            "geo_progress",
            {
                "stage": "ranking_world",
                "message": "Analyzing visual landmarks & road cues with StreetCLIP across 185+ countries...",
            },
        )
        geo_prior = StreetClipGeoPrior.get()
        ranking = geo_prior.rank_regions_for_video(
            video_path=video_path,
            storage_tier=tier_cfg["id"],
            driving_side_clue=user_ds_clue or None,
            region_hint=region_hint or None,
            shards_dir=shards_dir,
        )
    finally:
        if delete_raw_after and video_path.exists():
            video_path.unlink(missing_ok=True)

    ranked_regions: list[dict[str, Any]] = ranking.get("ranked_regions") or []
    job.emit(
        "geo_ranked",
        {
            "model_id": ranking.get("model_id"),
            "available": ranking.get("available"),
            "device": ranking.get("device"),
            "elapsed_ms": ranking.get("elapsed_ms"),
            "top_countries": ranking.get("top_countries") or [],
            "ranked_regions": ranked_regions,
        },
    )

    if not ranked_regions:
        job.emit("error", {"detail": "No searchable Geofabrik regions matched the video/clues."})
        return None

    # ---- STAGE 2+3: STREAMING SEARCH-AND-EVICT LOOP ----
    import re
    preexisting_shards = {
        p.name for p in shards_dir.iterdir() if p.is_dir() and (p / "manifest.json").exists()
    }
    prefetch_workers = max(0, int(tier_cfg["workers"]) - 1)

    def _safe_id(rid: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_-]+", "_", rid)

    def _prepare_region(reg: dict[str, Any]) -> tuple[Path | None, str | None]:
        rid = str(reg["region_id"])
        rname = str(reg["name"])
        shard_dir = shards_dir / _safe_id(rid)
        if (shard_dir / "manifest.json").exists():
            job.emit(
                "region_progress",
                {
                    "region_id": rid,
                    "name": rname,
                    "stage": "cached",
                    "pct": 100.0,
                    "detail": "Loaded instantly from local shard cache",
                },
            )
            return shard_dir, None

        if job.cancel_event.is_set():
            return None, "Cancelled"

        def _prog_cb(stage: str, pct: float, detail: str) -> None:
            job.emit(
                "region_progress",
                {
                    "region_id": rid,
                    "name": rname,
                    "stage": stage,
                    "pct": round(float(pct), 1),
                    "detail": detail,
                },
            )

        try:
            out_dir = compile_geofabrik_region(
                region_id=rid,
                shards_dir=shards_dir,
                max_pbf_mb=float(tier_cfg["max_pbf_mb"]),
                progress_cb=_prog_cb,
                cancel_event=job.cancel_event,
            )
            return Path(out_dir), None
        except Exception as exc:
            return None, str(exc)

    best_entry: dict[str, Any] | None = None
    best_graph: RoadGraph | None = None
    locked_entry: dict[str, Any] | None = None
    locked_graph: RoadGraph | None = None
    regions_searched = 0
    region_summaries: list[dict[str, Any]] = []

    pool = ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) if prefetch_workers > 0 else None
    futures: dict[int, Future[tuple[Path | None, str | None]]] = {}

    try:
        # Kick off initial prefetch queue for balanced / wide tiers
        if pool is not None:
            for pre_i in range(min(len(ranked_regions), prefetch_workers + 1)):
                futures[pre_i] = pool.submit(_prepare_region, ranked_regions[pre_i])

        for idx, reg in enumerate(ranked_regions):
            if job.cancel_event.is_set():
                job.emit("cancelled", {"message": "Auto-discovery cancelled by user.", "regions_searched": regions_searched})
                return None

            rid = str(reg["region_id"])
            safe_rid = _safe_id(rid)
            rname = str(reg["name"])
            was_preexisting = safe_rid in preexisting_shards

            job.emit(
                "region_queued",
                {
                    "region_id": rid,
                    "name": rname,
                    "country_name": reg.get("country_name", rname),
                    "prob_pct": reg.get("prob_pct", 0.0),
                    "cached": was_preexisting,
                    "index": idx + 1,
                    "total": len(ranked_regions),
                },
            )

            # Schedule next lookahead prefetch while we work on idx
            if pool is not None:
                lookahead = idx + prefetch_workers + 1
                if lookahead < len(ranked_regions) and lookahead not in futures:
                    futures[lookahead] = pool.submit(_prepare_region, ranked_regions[lookahead])

            t_reg0 = time.perf_counter()
            if idx in futures:
                shard_dir, prep_err = futures[idx].result()
            else:
                shard_dir, prep_err = _prepare_region(reg)

            if job.cancel_event.is_set():
                job.emit("cancelled", {"message": "Auto-discovery cancelled by user.", "regions_searched": regions_searched})
                return None

            if prep_err or shard_dir is None:
                job.emit(
                    "region_result",
                    {
                        "region_id": rid,
                        "name": rname,
                        "status_v2": "SKIPPED",
                        "top_confidence_pct": 0.0,
                        "p_null": 1.0,
                        "detail": prep_err or "Shard preparation failed",
                        "elapsed_ms": round((time.perf_counter() - t_reg0) * 1000.0, 1),
                        "is_lock": False,
                    },
                )
                continue

            # Load compiled RoadGraph & run 3-channel hybrid retrieval + Stage 3 MAP matching
            job.emit(
                "region_progress",
                {
                    "region_id": rid,
                    "name": rname,
                    "stage": "matching",
                    "pct": 85.0,
                    "detail": f"Indexing & matching road turn geometry across {rname}...",
                },
            )
            graph = RoadGraph.load_shard(shard_dir)
            r_ds = user_ds_clue or str(reg.get("driving_side") or "") or None
            match_res = match_graph_fn(
                graph=graph,
                timestamps=vo["timestamps"],
                speed_m_s=vo["speed_m_s"],
                yaw_rate_rad_s=vo["yaw_rate_rad_s"],
                is_roundabout=vo.get("is_roundabout"),
                is_tunnel=vo.get("is_tunnel"),
                use_road_width_prior=False,
                inference_mode=inference_mode,
                driving_side_hint=r_ds,
                top_k=5,
                seed=42,
                visual_context=visual_context,
            )
            alt_vo = vo.get("alt_optics_vo")
            if alt_vo and str(inference_mode).strip().lower() != "live" and not is_verified_auto_lock(match_res):
                alt_res = match_graph_fn(
                    graph=graph,
                    timestamps=alt_vo["timestamps"],
                    speed_m_s=alt_vo["speed_m_s"],
                    yaw_rate_rad_s=alt_vo["yaw_rate_rad_s"],
                    is_roundabout=alt_vo.get("is_roundabout"),
                    is_tunnel=alt_vo.get("is_tunnel"),
                    use_road_width_prior=False,
                    inference_mode=inference_mode,
                    driving_side_hint=r_ds,
                    top_k=5,
                    seed=42,
                    visual_context=visual_context,
                )
                if _rank_match_quality(alt_res) > _rank_match_quality(match_res):
                    match_res = alt_res
            regions_searched += 1
            reg_ms = round((time.perf_counter() - t_reg0) * 1000.0, 1)

            cands = match_res.get("candidates") or []
            top1 = cands[0] if cands else {}
            cal = match_res.get("calibration") or {}
            locked = is_verified_auto_lock(match_res)

            reg_summary = {
                "region_id": rid,
                "name": rname,
                "country_name": reg.get("country_name", rname),
                "visual_prob_pct": reg.get("prob_pct", 0.0),
                "status_v2": str(match_res.get("status_v2", "OUT_OF_MAP")),
                "top_confidence_pct": float(match_res.get("top_confidence_pct", 0.0)),
                "p_null": float(cal.get("p_null", 1.0)),
                "matched_dist_m": float(top1.get("matched_dist_m", 0.0)),
                "streets": list(top1.get("street_names") or [])[:5],
                "end_lat": top1.get("end_lat"),
                "end_lon": top1.get("end_lon"),
                "elapsed_ms": reg_ms,
                "is_lock": locked,
            }
            region_summaries.append(reg_summary)
            job.emit("region_result", reg_summary)

            if locked:
                locked_entry = {"region": reg, "match": match_res, "summary": reg_summary}
                locked_graph = graph
                # Cancel any remaining speculative prefetches immediately!
                job.cancel_event.set()
                break

            # Track best fallback region
            if best_entry is None or _rank_match_quality(match_res) > _rank_match_quality(best_entry["match"]):
                best_entry = {"region": reg, "match": match_res, "summary": reg_summary}
                best_graph = graph

            # Storage hygiene: Lean mode evicts freshly-downloaded misses immediately!
            if tier_cfg["evict_on_miss"] and not was_preexisting:
                freed_mb = _evict_region_artifacts(safe_rid, shards_dir, indices_dir)
                st_now = get_storage_summary(maps_dir, shards_dir, jobs_dir)
                job.emit(
                    "region_evicted",
                    {
                        "region_id": rid,
                        "name": rname,
                        "freed_mb": freed_mb,
                        "storage_used_mb": st_now["total_mb"],
                        "storage_budget_mb": tier_cfg["max_cache_mb"],
                    },
                )
            else:
                # Enforce tier LRU budget in balanced/wide modes
                st_now = get_storage_summary(maps_dir, shards_dir, jobs_dir)
                if st_now["total_mb"] > float(tier_cfg["max_cache_mb"]):
                    prune_res = prune_cache_lru(
                        maps_dir,
                        shards_dir,
                        jobs_dir,
                        max_total_mb=float(tier_cfg["max_cache_mb"]) * 0.90,
                        protected_keys={rid},
                    )
                    if prune_res.get("freed_mb", 0.0) > 0:
                        job.emit(
                            "region_evicted",
                            {
                                "region_id": "lru_cache",
                                "name": f"LRU Prune ({len(prune_res.get('removed', []))} items)",
                                "freed_mb": prune_res["freed_mb"],
                                "storage_used_mb": prune_res["after_mb"],
                                "storage_budget_mb": tier_cfg["max_cache_mb"],
                            },
                        )
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    chosen = locked_entry or best_entry
    chosen_graph = locked_graph or best_graph
    if chosen is None or chosen_graph is None:
        job.emit(
            "completed",
            {
                "final_status": "OUT_OF_MAP",
                "locked_region_id": None,
                "locked_region_name": None,
                "regions_searched": regions_searched,
                "total_elapsed_ms": round((time.perf_counter() - t_total0) * 1000.0, 1),
                "region_summaries": region_summaries,
                "result": None,
                "map_summary": None,
            },
        )
        return None

    if on_graph_selected is not None:
        try:
            on_graph_selected(chosen_graph)
        except Exception as exc:
            logger.warning("Failed to set active graph after auto-discovery: %s", exc)

    final_payload = {
        **chosen["match"],
        "mode": "auto_video",
        "job_id": job.job_id,
        "video_url": f"/api/video/{job.job_id}",
        "filename": orig_filename,
        "vo_meta": vo.get("meta", {}),
        "vo_v2": vo.get("vo_v2", {}),
        "entropy": vo.get("entropy", {}),
        "maneuvers": vo.get("maneuvers", []),
        "fov_preset": fov_preset,
        "auto_discovery": {
            "storage_tier": tier_cfg["id"],
            "locked": locked_entry is not None,
            "selected_region_id": chosen["region"]["region_id"],
            "selected_region_name": chosen["region"]["name"],
            "regions_searched": regions_searched,
            "total_elapsed_ms": round((time.perf_counter() - t_total0) * 1000.0, 1),
            "top_countries": ranking.get("top_countries") or [],
            "region_summaries": region_summaries,
        },
    }

    job.emit(
        "completed",
        {
            "final_status": final_payload.get("status_v2", "OUT_OF_MAP"),
            "locked_region_id": chosen["region"]["region_id"],
            "locked_region_name": chosen["region"]["name"],
            "regions_searched": regions_searched,
            "total_elapsed_ms": round((time.perf_counter() - t_total0) * 1000.0, 1),
            "region_summaries": region_summaries,
            "map_summary": chosen_graph.summary(),
            "result": final_payload,
        },
    )
    return {
        "payload": final_payload,
        "served_path": served_path,
        "graph": chosen_graph,
    }
