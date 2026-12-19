#!/usr/bin/env python3
"""DRIFT-BENCH ("The Truth Engine"): Automated 4-Way Blurred Speed Shootout,
4-Pass Oracle Failure Attribution, and Multi-Continent City/Country Accuracy Suite.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from driftgeist.matcher import (
    build_motion_steps,
    evaluate_route_match_error,
    match_trajectory_to_osm,
)
from driftgeist.osm_graph import (
    DEFAULT_CACHE_DIR,
    RoadGraph,
    latlon_to_enu,
    load_or_fetch_city_graph,
)
from driftgeist.server import _match_on_graph_smart
from driftgeist.video_vo import extract_video_motion

BENCH_DIR = ROOT / "benchmarks"
DATA_DIR = BENCH_DIR / "data"
RESULTS_DIR = BENCH_DIR / "results"
SHARDS_DIR = ROOT / "cache" / "shards"


def _compute_segment_distance_errors(
    gt_ts: np.ndarray,
    gt_spd: np.ndarray,
    est_ts: np.ndarray,
    est_spd: np.ndarray,
    window_sec: float = 10.0,
) -> dict[str, float]:
    """Compute scale-aligned 10s segment-distance errors (Median, P90) and P90/P10 intra-clip ratio."""
    t_end = min(float(gt_ts[-1]), float(est_ts[-1]))
    t_start = max(float(gt_ts[0]), float(est_ts[0]))
    if t_end - t_start < window_sec + 1.0:
        return {"median_err_pct": 999.0, "p90_err_pct": 999.0, "intra_p90_p10": 99.0, "global_scale": 1.0}

    gt_s = np.concatenate(([0.0], np.cumsum(0.5 * (gt_spd[:-1] + gt_spd[1:]) * np.diff(gt_ts))))
    est_s = np.concatenate(([0.0], np.cumsum(0.5 * (est_spd[:-1] + est_spd[1:]) * np.diff(est_ts))))

    ratios = []
    gt_d_list = []
    est_d_list = []
    t = t_start
    while t + window_sec <= t_end:
        dg = float(np.interp(t + window_sec, gt_ts, gt_s) - np.interp(t, gt_ts, gt_s))
        de = float(np.interp(t + window_sec, est_ts, est_s) - np.interp(t, est_ts, est_s))
        if dg >= 15.0 and de >= 2.0:  # ignore stopped windows
            ratios.append(de / dg)
            gt_d_list.append(dg)
            est_d_list.append(de)
        t += 2.0

    if len(ratios) < 3:
        return {"median_err_pct": 999.0, "p90_err_pct": 999.0, "intra_p90_p10": 99.0, "global_scale": 1.0}

    r_arr = np.array(ratios, dtype=np.float64)
    global_scale = float(np.median(r_arr))
    aligned_err = np.abs((r_arr / max(global_scale, 1e-6)) - 1.0) * 100.0
    p10 = float(np.percentile(r_arr, 10))
    p90 = float(np.percentile(r_arr, 90))
    return {
        "median_err_pct": round(float(np.median(aligned_err)), 2),
        "p90_err_pct": round(float(np.percentile(aligned_err, 90)), 2),
        "intra_p90_p10": round(p90 / max(p10, 1e-4), 3),
        "global_scale": round(global_scale, 3),
        "n_windows": len(ratios),
    }


def _compute_yaw_metrics(
    gt_ts: np.ndarray,
    gt_yaw_rate: np.ndarray,
    est_ts: np.ndarray,
    est_yaw_rate: np.ndarray,
) -> dict[str, float]:
    """Compare integrated heading error over clip & 10s turn-angle MAE."""
    t_end = min(float(gt_ts[-1]), float(est_ts[-1]))
    grid = np.linspace(0.0, t_end, max(20, int(t_end * 5)))
    gt_h = np.concatenate(([0.0], np.cumsum(0.5 * (gt_yaw_rate[:-1] + gt_yaw_rate[1:]) * np.diff(gt_ts))))
    est_h = np.concatenate(([0.0], np.cumsum(0.5 * (est_yaw_rate[:-1] + est_yaw_rate[1:]) * np.diff(est_ts))))
    g_i = np.interp(grid, gt_ts, gt_h)
    e_i = np.interp(grid, est_ts, est_h)

    # 5s delta heading MAE (drift-free local turn accuracy!)
    step = 25  # 5 s @ 5 Hz
    if len(grid) > step + 2:
        d_gt = g_i[step:] - g_i[:-step]
        d_est = e_i[step:] - e_i[:-step]
        turn_mae_deg = float(math.degrees(np.mean(np.abs(d_est - d_gt))))
    else:
        turn_mae_deg = float(math.degrees(np.mean(np.abs(e_i - g_i))))

    final_drift_deg = float(math.degrees(abs(e_i[-1] - g_i[-1])))
    drift_deg_per_min = final_drift_deg / max(t_end / 60.0, 0.1)
    return {
        "turn_5s_mae_deg": round(turn_mae_deg, 2),
        "final_drift_deg": round(final_drift_deg, 2),
        "drift_deg_per_min": round(drift_deg_per_min, 2),
    }


def run_4way_blurred_shootout(max_clips: int = 4) -> dict[str, Any]:
    """Run the Master Plan's 4-Way Blurred Speed Shootout on REAL GT driving videos."""
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Benchmark manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips") or manifest.get("samples") or []
    real_gt_clips = [c for c in clips if c.get("has_gt") and (c.get("video_file") or c.get("video_path"))][:max_clips]

    report: dict[str, Any] = {"clips": [], "summary": {}}
    agg: dict[str, list[dict[str, float]]] = {
        "ground_plane_clean": [],
        "ground_plane_blur35": [],
        "depth_blur35": [],
        "fused_blur35": [],
    }

    for clip in real_gt_clips:
        v_rel = clip.get("video_file") or clip.get("video_path")
        vpath = Path(v_rel)
        if not vpath.is_absolute():
            vpath = (DATA_DIR / vpath) if (DATA_DIR / vpath).exists() else (ROOT / vpath)
        g_rel = clip.get("gt_file") or clip.get("gt_path")
        gt_path = Path(g_rel)
        if not gt_path.is_absolute():
            gt_path = (DATA_DIR / gt_path) if (DATA_DIR / gt_path).exists() else (ROOT / gt_path)
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_ts = np.asarray(gt["timestamps"], dtype=np.float64)
        gt_ts = gt_ts - gt_ts[0]
        gt_spd = np.asarray(gt["speed_m_s"], dtype=np.float64)
        gt_yaw = np.asarray(gt["yaw_rate_rad_s"], dtype=np.float64)
        hfov = float(gt.get("hfov_deg") or clip.get("hfov_deg_approx") or 82.0)

        clip_res: dict[str, Any] = {"drive_id": clip.get("drive_id", vpath.stem), "hfov_deg": round(hfov, 1), "modes": {}}
        configs = [
            ("ground_plane_clean", False, "ground_plane"),
            ("ground_plane_blur35", True, "ground_plane"),
            ("depth_blur35", True, "depth"),
            ("fused_blur35", True, "fused"),
        ]
        for label, blur, est in configs:
            vo = extract_video_motion(
                vpath,
                hfov_deg=hfov,
                privacy_blur=blur,
                blur_ksize=35,
                target_fps=8.0,
                max_duration_sec=180.0,
                inference_mode="offline",
                speed_estimator=est,
                return_extended=True,
            )
            d_err = _compute_segment_distance_errors(gt_ts, gt_spd, vo["timestamps"], vo["speed_m_s"])
            y_err = _compute_yaw_metrics(gt_ts, gt_yaw, vo["timestamps"], vo["yaw_rate_rad_s"])
            entry = {
                **d_err,
                **y_err,
                "process_ms": vo["meta"]["process_ms"],
                "depth_used": vo["vo_v2"]["depth_used"],
            }
            clip_res["modes"][label] = entry
            agg[label].append(entry)
            print(
                f"  [{clip_res['drive_id']}] {label:22s} | med10s={d_err['median_err_pct']:5.1f}% "
                f"p90={d_err['p90_err_pct']:5.1f}% p90/p10={d_err['intra_p90_p10']:.2f}x "
                f"scale={d_err['global_scale']:.2f} | yaw5s={y_err['turn_5s_mae_deg']:4.1f}deg "
                f"({vo['meta']['process_ms']/1000:.1f}s)",
                flush=True,
            )
        report["clips"].append(clip_res)

    for label, rows in agg.items():
        if not rows:
            continue
        report["summary"][label] = {
            "mean_median_10s_err_pct": round(float(np.mean([r["median_err_pct"] for r in rows])), 2),
            "mean_p90_10s_err_pct": round(float(np.mean([r["p90_err_pct"] for r in rows])), 2),
            "mean_intra_p90_p10": round(float(np.mean([r["intra_p90_p10"] for r in rows])), 3),
            "mean_yaw_5s_mae_deg": round(float(np.mean([r["turn_5s_mae_deg"] for r in rows])), 2),
            "mean_process_s": round(float(np.mean([r["process_ms"] for r in rows])) / 1000.0, 2),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "shootout_4way.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_real_video_oracle_benchmark(
    speed_estimator: str = "ground_plane",
    use_regional_shard: bool = True,
) -> dict[str, Any]:
    """Run 4-Pass Oracle Attribution on REAL GT videos (Clean + 35x35 Blurred + Out-of-Map Negatives!)."""
    manifest_path = DATA_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest.get("clips") or manifest.get("samples") or []
    real_gt_clips = [c for c in clips if c.get("has_gt") and (c.get("video_file") or c.get("video_path"))]

    results: list[dict[str, Any]] = []
    # Load regional shards if available
    karlsruhe_shard = None
    if use_regional_shard and (SHARDS_DIR / "karlsruhe-regbez" / "manifest.json").exists():
        karlsruhe_shard = RoadGraph.load_shard(SHARDS_DIR / "karlsruhe-regbez")
    lux_shard = (
        RoadGraph.load_shard(SHARDS_DIR / "luxembourg")
        if (SHARDS_DIR / "luxembourg" / "manifest.json").exists()
        else None
    )

    for clip in real_gt_clips:
        v_rel = clip.get("video_file") or clip.get("video_path")
        vpath = Path(v_rel)
        if not vpath.is_absolute():
            vpath = (DATA_DIR / vpath) if (DATA_DIR / vpath).exists() else (ROOT / vpath)
        g_rel = clip.get("gt_file") or clip.get("gt_path")
        gt_path = Path(g_rel)
        if not gt_path.is_absolute():
            gt_path = (DATA_DIR / gt_path) if (DATA_DIR / gt_path).exists() else (ROOT / gt_path)
        gt = json.loads(gt_path.read_text(encoding="utf-8"))

        drive_id = clip.get("drive_id", vpath.stem)
        gt_ts = np.asarray(gt["timestamps"], dtype=np.float64)
        gt_ts = gt_ts - gt_ts[0]
        gt_lat = np.asarray(gt["lat"], dtype=np.float64)
        gt_lon = np.asarray(gt["lon"], dtype=np.float64)
        gt_spd = np.asarray(gt["speed_m_s"], dtype=np.float64)
        gt_yaw = np.asarray(gt["yaw_rate_rad_s"], dtype=np.float64)
        hfov = float(gt.get("hfov_deg") or clip.get("hfov_deg_approx") or 82.0)

        mid_lat = float(np.mean(gt_lat))
        mid_lon = float(np.mean(gt_lon))

        # Fetch/load local 5 km city graph centered near the drive (slight random offset so not dead-centered!)
        city_g = load_or_fetch_city_graph(f"{mid_lat + 0.004:.4f}, {mid_lon - 0.005:.4f}", radius_km=4.5, cache_dir=DEFAULT_CACHE_DIR)
        gt_x, gt_y = latlon_to_enu(gt_lat, gt_lon, city_g.origin_lat, city_g.origin_lon)

        print(f"\n=== REAL GT DRIVE: {drive_id} ({gt_ts[-1]:.1f}s, {clip.get('total_dist_m', 0):.0f}m) ===", flush=True)

        # Extract CLEAN and BLUR_35 VO once
        vo_clean = extract_video_motion(
            vpath, hfov_deg=hfov, privacy_blur=False, target_fps=8.0,
            max_duration_sec=180.0, inference_mode="offline", speed_estimator=speed_estimator, return_extended=True
        )
        vo_blur = extract_video_motion(
            vpath, hfov_deg=hfov, privacy_blur=True, blur_ksize=35, target_fps=8.0,
            max_duration_sec=180.0, inference_mode="offline", speed_estimator=speed_estimator, return_extended=True
        )

        # Interpolate GT signals onto VO timestamps for Passes 2 & 3
        gt_spd_on_vo = np.interp(vo_blur["timestamps"], gt_ts, gt_spd)
        gt_yaw_on_vo = np.interp(vo_blur["timestamps"], gt_ts, gt_yaw)

        passes = [
            ("P1_GT_YAW_GT_DIST", gt_ts, gt_spd, gt_yaw, False),
            ("P2_GT_YAW_BLUR_DIST", vo_blur["timestamps"], vo_blur["speed_m_s"], gt_yaw_on_vo, False),
            ("P3_BLUR_YAW_GT_DIST", vo_blur["timestamps"], gt_spd_on_vo, vo_blur["yaw_rate_rad_s"], False),
            ("P4_FULL_CLEAN", vo_clean["timestamps"], vo_clean["speed_m_s"], vo_clean["yaw_rate_rad_s"], False),
            ("P5_FULL_BLUR35", vo_blur["timestamps"], vo_blur["speed_m_s"], vo_blur["yaw_rate_rad_s"], False),
        ]

        drive_entry: dict[str, Any] = {
            "drive_id": drive_id,
            "region": clip.get("region"),
            "duration_sec": round(float(gt_ts[-1]), 1),
            "city_edges": city_g.num_edges,
            "passes": {},
        }

        for pname, p_ts, p_spd, p_yaw, use_rw in passes:
            res = match_trajectory_to_osm(
                city_g, p_ts, p_spd, p_yaw,
                use_road_width_prior=use_rw,
                inference_mode="offline",
                top_k=5,
                seed=42,
            )
            cands = res.get("candidates") or []
            top1_eval = evaluate_route_match_error(city_g, gt_x, gt_y, cands[0]) if cands else None
            best_rank = None
            best_err = 9999.0
            for c in cands:
                ev = evaluate_route_match_error(city_g, gt_x, gt_y, c)
                if ev["mean_route_error_m"] < best_err:
                    best_err = ev["mean_route_error_m"]
                if best_rank is None and (ev["strict_pass"] or (ev["endpoint_error_m"] <= 40.0 and ev["directed_overlap_pct"] >= 80.0)):
                    best_rank = int(c["rank"])
            drive_entry["passes"][pname] = {
                "status_v2": res["status_v2"],
                "top_conf": res["top_confidence_pct"],
                "best_rank": best_rank,
                "top1_end_err_m": top1_eval["endpoint_error_m"] if top1_eval else None,
                "top1_sym_err_m": top1_eval["symmetric_route_error_m"] if top1_eval else None,
                "top1_overlap_pct": top1_eval["directed_overlap_pct"] if top1_eval else 0.0,
                "top1_strict_pass": top1_eval["strict_pass"] if top1_eval else False,
                "best_top5_sym_err_m": round(best_err, 1),
                "total_ms": res["total_ms"],
            }
            print(
                f"  {pname:20s} | status={res['status_v2']:18s} rank={str(best_rank):4s} "
                f"top1_end={str(drive_entry['passes'][pname]['top1_end_err_m']):7s}m "
                f"sym={str(drive_entry['passes'][pname]['top1_sym_err_m']):6s}m "
                f"ov={drive_entry['passes'][pname]['top1_overlap_pct']:5.1f}% ({res['total_ms']:.0f}ms)",
                flush=True,
            )

        # Also test FULL REGIONAL SHARD (Karlsruhe-Regbez 477k edges!) on Karlsruhe drives (CLEAN + BLUR35)!
        if karlsruhe_shard is not None and "karlsruhe" in str(clip.get("region", "")).lower():
            gt_xs, gt_ys = latlon_to_enu(gt_lat, gt_lon, karlsruhe_shard.origin_lat, karlsruhe_shard.origin_lon)
            for r_label, vo_r in (("regional_shard_clean", vo_clean), ("regional_shard_blur35", vo_blur)):
                res_reg = _match_on_graph_smart(
                    karlsruhe_shard,
                    vo_r["timestamps"],
                    vo_r["speed_m_s"],
                    vo_r["yaw_rate_rad_s"],
                    use_road_width_prior=False,
                    inference_mode="offline",
                    top_k=5,
                    seed=42,
                )
                cands_r = res_reg.get("candidates") or []
                ev_r = evaluate_route_match_error(karlsruhe_shard, gt_xs, gt_ys, cands_r[0]) if cands_r else None
                best_rank_r = None
                for c in cands_r:
                    evc = evaluate_route_match_error(karlsruhe_shard, gt_xs, gt_ys, c)
                    if best_rank_r is None and (evc["strict_pass"] or (evc["endpoint_error_m"] <= 45.0 and evc["directed_overlap_pct"] >= 80.0)):
                        best_rank_r = int(c["rank"])
                drive_entry[r_label] = {
                    "shard": karlsruhe_shard.name,
                    "shard_edges": karlsruhe_shard.num_edges,
                    "status_v2": res_reg["status_v2"],
                    "best_rank": best_rank_r,
                    "top1_end_err_m": ev_r["endpoint_error_m"] if ev_r else None,
                    "top1_sym_err_m": ev_r["symmetric_route_error_m"] if ev_r else None,
                    "top1_overlap_pct": ev_r["directed_overlap_pct"] if ev_r else 0.0,
                    "retrieval_meta": res_reg.get("retrieval_meta"),
                    "pf_ms": res_reg.get("pf_ms"),
                }
                print(
                    f"  {r_label.upper():22s} ({karlsruhe_shard.num_edges} edges) | "
                    f"status={res_reg['status_v2']:18s} rank={str(best_rank_r):4s} "
                    f"end={drive_entry[r_label]['top1_end_err_m']}m "
                    f"sym={drive_entry[r_label]['top1_sym_err_m']}m "
                    f"ov={drive_entry[r_label]['top1_overlap_pct']}% "
                    f"({res_reg.get('pf_ms')}ms)",
                    flush=True,
                )

        # Negative Out-of-Map test: run this drive against Luxembourg shard (wrong country!) -> MUST NOT PINPOINT_LOCK!
        if lux_shard is not None and "luxembourg" not in str(clip.get("region", "")).lower():
            res_neg = _match_on_graph_smart(
                lux_shard,
                vo_blur["timestamps"],
                vo_blur["speed_m_s"],
                vo_blur["yaw_rate_rad_s"],
                use_road_width_prior=False,
                inference_mode="offline",
                top_k=3,
                seed=42,
            )
            drive_entry["negative_wrong_country"] = {
                "wrong_map": lux_shard.name,
                "status_v2": res_neg["status_v2"],
                "false_pinpoint_lock": res_neg["status_v2"] == "PINPOINT_LOCK",
                "top_conf": res_neg["top_confidence_pct"],
                "p_null": res_neg["calibration"]["p_null"],
            }
            print(
                f"  OUT-OF-MAP NEGATIVE (on {lux_shard.name}) | status={res_neg['status_v2']} "
                f"false_lock={res_neg['status_v2']=='PINPOINT_LOCK'} p_null={res_neg['calibration']['p_null']}",
                flush=True,
            )

        results.append(drive_entry)

    out = {"speed_estimator": speed_estimator, "drives": results}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "oracle_real_video.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_multi_continent_blind_suite(n_routes_per_region: int = 8) -> dict[str, Any]:
    """Stress-test accuracy, False Lock Rate, and latency across multiple continents & country shards."""
    targets: list[tuple[str, RoadGraph]] = []
    for city in ("Lisbon", "Tokyo", "London", "San Francisco"):
        try:
            g = load_or_fetch_city_graph(city, radius_km=3.5, cache_dir=DEFAULT_CACHE_DIR)
            targets.append((f"city:{city}", g))
        except Exception as exc:
            print(f"Skipping {city}: {exc}")

    for sname in ("luxembourg", "karlsruhe-regbez", "portugal"):
        sdir = SHARDS_DIR / sname
        if (sdir / "manifest.json").exists():
            targets.append((f"shard:{sname}", RoadGraph.load_shard(sdir)))

    summary: dict[str, Any] = {}
    for label, g in targets:
        top1_strict = 0
        top1_good = 0
        top5_good = 0
        declared_locks = 0
        false_locks = 0
        latencies = []
        print(f"\n--- BLIND SUITE: {label} ({g.num_edges} edges, {g.total_road_km} km) ---", flush=True)
        for i in range(n_routes_per_region):
            seed = 1000 + i * 37
            try:
                route = g.sample_realistic_route(min_length_m=680.0, max_length_m=1150.0, min_turns=4, seed=seed)
            except Exception:
                continue
            rng = np.random.default_rng(seed + 77)
            sc_bias = float(rng.uniform(0.84, 1.22))
            noisy_spd = np.where(route["speed_m_s"] > 0.25, np.maximum(0.0, route["speed_m_s"] * sc_bias + rng.normal(0, 0.35, len(route["speed_m_s"]))), 0.0)
            noisy_yaw = route["yaw_rate_rad_s"] + rng.normal(0, math.radians(3.5), len(route["yaw_rate_rad_s"]))

            res = _match_on_graph_smart(
                g, route["timestamps"], noisy_spd, noisy_yaw,
                is_roundabout=route["is_roundabout"], is_tunnel=route["is_tunnel"],
                use_road_width_prior=False, inference_mode="offline", top_k=5, seed=seed,
            )
            latencies.append(float(res.get("pf_ms", res.get("total_ms", 0.0))))
            cands = res.get("candidates") or []
            evals = [evaluate_route_match_error(g, route["gt_x"], route["gt_y"], c) for c in cands]
            t1_strict = bool(evals and evals[0]["strict_pass"])
            t1_good = bool(evals and (evals[0]["strict_pass"] or (evals[0]["endpoint_error_m"] <= 35.0 and evals[0]["directed_overlap_pct"] >= 85.0)))
            t5_good = any(ev["strict_pass"] or (ev["endpoint_error_m"] <= 35.0 and ev["directed_overlap_pct"] >= 85.0) for ev in evals)
            if t1_strict:
                top1_strict += 1
            if t1_good:
                top1_good += 1
            if t5_good:
                top5_good += 1
            if res["status_v2"] == "PINPOINT_LOCK":
                declared_locks += 1
                if not t1_good:
                    false_locks += 1

        n_done = len(latencies) or 1
        rec = {
            "edges": g.num_edges,
            "road_km": g.total_road_km,
            "n_routes": len(latencies),
            "top1_strict_pct": round(100.0 * top1_strict / n_done, 1),
            "top1_pct": round(100.0 * top1_good / n_done, 1),
            "top5_pct": round(100.0 * top5_good / n_done, 1),
            "declared_locks": declared_locks,
            "false_locks": false_locks,
            "false_lock_rate_pct": round(100.0 * false_locks / max(declared_locks, 1), 2),
            "mean_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        }
        summary[label] = rec
        print(f"  => {json.dumps(rec)}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "multi_continent_blind.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="DRIFT-BENCH evaluation & shootout suite.")
    parser.add_argument("--shootout", action="store_true", help="Run 4-way blurred speed shootout on real GT videos.")
    parser.add_argument("--oracle", action="store_true", help="Run 4-pass Oracle failure attribution on real GT videos.")
    parser.add_argument("--blind", action="store_true", help="Run multi-continent city & country shard blind suite.")
    parser.add_argument("--speed-estimator", default="ground_plane", choices=["ground_plane", "depth", "fused"])
    parser.add_argument("--n-routes", type=int, default=8)
    args = parser.parse_args()

    if not (args.shootout or args.oracle or args.blind):
        args.shootout = args.oracle = args.blind = True

    if args.shootout:
        print("\n========== 4-WAY BLURRED SPEED SHOOTOUT ==========", flush=True)
        run_4way_blurred_shootout()
    if args.oracle:
        print("\n========== REAL VIDEO 4-PASS ORACLE ATTRIBUTION ==========", flush=True)
        run_real_video_oracle_benchmark(speed_estimator=args.speed_estimator)
    if args.blind:
        print("\n========== MULTI-CONTINENT CITY & COUNTRY BLIND SUITE ==========", flush=True)
        run_multi_continent_blind_suite(n_routes_per_region=args.n_routes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
