"""Fail-closed privacy and server API tests for DRIFTGEIST v2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from driftgeist import server
from driftgeist.osm_graph import build_road_graph_from_overpass_json
from tests.test_osm_and_matcher import _make_synthetic_overpass_city
from tests.test_video_vo import _render_pinhole_pan_video


def test_clean_video_preview_and_raw_upload_cleanup(tmp_path: Path, monkeypatch) -> None:
    """v3 Clean Video Pipeline: raw upload is cleaned up after transcode; clean preview served."""
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(server, "JOBS_CACHE_DIR", jobs_dir)

    g = build_road_graph_from_overpass_json(
        _make_synthetic_overpass_city(),
        "Synth",
        "synth_srv",
        38.7223,
        -9.1393,
        (38.71, -9.15, 38.74, -9.12),
        1.5,
    )
    server.state.active_graph = g

    # 1. Missing preview.mp4 returns 404
    jdir = jobs_dir / "cleanjob0001"
    jdir.mkdir()
    (jdir / "job.json").write_text(
        json.dumps({"job_id": "cleanjob0001", "served_file": "preview.mp4"}),
        encoding="utf-8",
    )
    client = TestClient(server.app)
    r = client.get("/api/video/cleanjob0001")
    assert r.status_code == 404

    # 2. Existing clean preview.mp4 is served cleanly
    (jdir / "preview.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42CLEANPREVIEW")
    r2 = client.get("/api/video/cleanjob0001")
    assert r2.status_code == 200
    assert b"CLEANPREVIEW" in r2.content

    # 3. _run_locate_video_sync deletes temporary input.* upload after preview creation
    vid = _render_pinhole_pan_video(tmp_path / "pan.mp4", math.pi / 2.0, duration_sec=4.0, fps=12.0)
    jdir2 = jobs_dir / "realjob0002"
    jdir2.mkdir()
    in_copy = jdir2 / "input.mp4"
    in_copy.write_bytes(vid.read_bytes())

    def _fake_vo(*args, **kwargs):
        import numpy as np
        out_p = kwargs.get("output_preview_path")
        if out_p:
            Path(out_p).write_bytes(vid.read_bytes())
        return {
            "timestamps": np.linspace(0.0, 15.0, 60),
            "speed_m_s": np.full(60, 10.0),
            "yaw_rate_rad_s": np.zeros(60),
            "is_roundabout": np.zeros(60, dtype=np.uint8),
            "is_tunnel": np.zeros(60, dtype=np.uint8),
            "is_stopped": np.zeros(60, dtype=np.uint8),
            "meta": {"duration_sec": 15.0, "n_frames": 60, "hfov_deg": 82.0},
            "vo_v2": {"driving_side_hint": "RHT"},
            "entropy": {},
            "maneuvers": [],
        }

    monkeypatch.setattr(server, "extract_video_motion", _fake_vo)
    payload, served = server._run_locate_video_sync(
        graph=g,
        input_path=in_copy,
        preview_path=jdir2 / "preview.mp4",
        fov_preset="auto",
        max_duration_sec=30.0,
        inference_mode="offline",
        speed_estimator="neural",
        driving_side_clue="auto",
        job_dir=jdir2,
        delete_raw_after=True,
    )
    assert not in_copy.exists(), "Raw upload input.mp4 was NOT deleted after clean preview creation!"
    assert served.exists() and served.name == "preview.mp4"
    assert payload["mode"] == "video"


def test_api_status_and_clue_resolver() -> None:
    client = TestClient(server.app)
    st = client.get("/api/status")
    assert st.status_code == 200
    body = st.json()
    assert "storage" in body and "inference_modes" in body and "speed_estimators" in body
    assert "neural" in body["speed_estimators"]
    assert "storage_tiers" in body and len(body["storage_tiers"]) == 3
    assert body["max_radius_km"] is None

    # Uncapped manual radius (> 25 km accepted cleanly!)
    clues = client.get("/api/clues/search", params={"q": "portugal", "radius_km": 60.0})
    assert clues.status_code == 200
    cbody = clues.json()
    assert any(r["id"] == "portugal" for r in cbody["region_options"])


def test_auto_locate_sse_streaming_endpoint(tmp_path: Path, monkeypatch) -> None:
    """POST /api/auto-locate streams real-time SSE events across VO, StreetCLIP ranking, and matching."""
    jobs_dir = tmp_path / "jobs"
    shards_dir = tmp_path / "shards"
    idx_dir = tmp_path / "indices"
    jobs_dir.mkdir(); shards_dir.mkdir(); idx_dir.mkdir()
    monkeypatch.setattr(server, "JOBS_CACHE_DIR", jobs_dir)
    monkeypatch.setattr(server, "SHARDS_CACHE_DIR", shards_dir)
    monkeypatch.setattr(server, "INDEX_CACHE_DIR", idx_dir)

    g = build_road_graph_from_overpass_json(
        _make_synthetic_overpass_city(), "Portugal", "portugal", 38.7223, -9.1393,
        (38.71, -9.15, 38.74, -9.12), 1.5,
    )
    # Create a tiny synthetic cached shard directory so auto-search skips network
    pt_dir = shards_dir / "portugal"
    pt_dir.mkdir()
    (pt_dir / "manifest.json").write_text("{}", encoding="utf-8")

    import numpy as np
    from driftgeist import auto_search

    monkeypatch.setattr(auto_search.RoadGraph, "load_shard", staticmethod(lambda _p: g))
    monkeypatch.setattr(
        auto_search.StreetClipGeoPrior,
        "rank_regions_for_video",
        lambda self, **kw: {
            "model_id": "geolocal/StreetCLIP",
            "available": True,
            "device": "cuda",
            "elapsed_ms": 12.0,
            "top_countries": [{"id": "portugal", "name": "Portugal", "prob_pct": 88.0, "driving_side": "RHT", "cached": True}],
            "ranked_regions": [{"region_id": "portugal", "name": "Portugal", "country_id": "portugal", "country_name": "Portugal", "prob_pct": 88.0, "driving_side": "RHT", "cached": True}],
        },
    )
    monkeypatch.setattr(
        server,
        "extract_video_motion",
        lambda **kw: {
            "timestamps": np.linspace(0.0, 15.0, 60),
            "speed_m_s": np.full(60, 10.0),
            "yaw_rate_rad_s": np.zeros(60),
            "is_roundabout": np.zeros(60, dtype=np.uint8),
            "is_tunnel": np.zeros(60, dtype=np.uint8),
            "is_stopped": np.zeros(60, dtype=np.uint8),
            "meta": {"duration_sec": 15.0, "n_frames": 60, "hfov_deg": 82.0},
            "vo_v2": {"driving_side_hint": "RHT"},
            "entropy": {"total_dist_m": 150.0, "maneuver_count": 3},
            "maneuvers": [],
        },
    )
    monkeypatch.setattr(
        server,
        "_match_on_graph_smart",
        lambda **kw: {
            "status_v2": "PINPOINT_LOCK",
            "lock_status": "LOCKED",
            "top_confidence_pct": 99.1,
            "calibration": {"p_null": 0.005, "p_25": 0.99, "p_100": 0.99, "p_1000": 0.99, "n_eff_modes": 1.0},
            "candidates": [{"rank": 1, "confidence_pct": 99.1, "bend_rms_deg": 2.4, "heading_mae_deg": 4.0, "matched_dist_m": 150.0, "street_names": ["Avenida da Liberdade"], "end_lat": 38.72, "end_lon": -9.14}],
        },
    )

    vid = _render_pinhole_pan_video(tmp_path / "auto_test.mp4", math.pi / 2.0, duration_sec=3.0, fps=10.0)
    client = TestClient(server.app)
    with vid.open("rb") as fh:
        resp = client.post(
            "/api/auto-locate",
            files={"video": ("auto_test.mp4", fh, "video/mp4")},
            data={"storage_tier": "lean", "inference_mode": "offline"},
        )
    assert resp.status_code == 200
    events = [
        json.loads(line[6:])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]
    types = [e["type"] for e in events]
    assert "started" in types
    assert "vo_done" in types
    assert "geo_ranked" in types
    assert "region_result" in types
    assert "completed" in types
    comp = next(e for e in events if e["type"] == "completed")
    assert comp["final_status"] == "PINPOINT_LOCK"
    assert comp["locked_region_id"] == "portugal"


def test_run_sample_auto_loads_matching_map(tmp_path: Path, monkeypatch) -> None:
    """Clicking Run on a Reference Clip auto-loads a covering map when active map is elsewhere."""
    data_dir = tmp_path / "bench"
    data_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    vid = _render_pinhole_pan_video(data_dir / "clip.mp4", math.pi / 2.0, duration_sec=3.0, fps=10.0)
    (data_dir / "gt.json").write_text(
        json.dumps({"lat": [49.00, 49.005], "lon": [8.40, 8.405]}),
        encoding="utf-8",
    )
    manifest = data_dir / "manifest.json"
    manifest.write_text(
        json.dumps({
            "clips": [{
                "drive_id": "synth_karlsruhe",
                "region": "Karlsruhe, Germany",
                "driving_side": "RHT",
                "has_gt": True,
                "video_file": vid.name,
                "gt_file": "gt.json",
                "hfov_deg": 82.0,
            }]
        }),
        encoding="utf-8",
    )

    g_lisbon = build_road_graph_from_overpass_json(
        _make_synthetic_overpass_city(), "Lisbon", "lisbon_synth", 38.7223, -9.1393,
        (38.71, -9.15, 38.74, -9.12), 1.5,
    )
    g_karlsruhe = build_road_graph_from_overpass_json(
        _make_synthetic_overpass_city(), "Karlsruhe", "ka_synth", 49.0025, 8.4025,
        (48.96, 8.35, 49.05, 8.46), 4.5,
    )

    loaded_queries: list[str] = []

    def _fake_load(query: str, radius_km: float = 3.5, cache_dir: Path = tmp_path, force_refresh: bool = False):
        loaded_queries.append(query)
        return g_karlsruhe

    def _fake_vo(*args, **kwargs):
        ts = [i * 0.25 for i in range(60)]
        import numpy as np
        return {
            "timestamps": np.asarray(ts, dtype=np.float64),
            "speed_m_s": np.full(60, 10.0, dtype=np.float64),
            "yaw_rate_rad_s": np.zeros(60, dtype=np.float64),
            "is_roundabout": np.zeros(60, dtype=np.uint8),
            "is_tunnel": np.zeros(60, dtype=np.uint8),
            "is_stopped": np.zeros(60, dtype=np.uint8),
            "meta": {"duration_sec": 15.0, "n_frames": 60, "hfov_deg": 82.0},
            "vo_v2": {"driving_side_hint": "RHT"},
            "entropy": {},
            "maneuvers": [],
        }

    monkeypatch.setattr(server, "BENCHMARKS_MANIFEST", manifest)
    monkeypatch.setattr(server, "JOBS_CACHE_DIR", jobs_dir)
    monkeypatch.setattr(server, "load_or_fetch_city_graph", _fake_load)
    monkeypatch.setattr(server, "extract_video_motion", _fake_vo)
    server.state.active_graph = g_lisbon
    server.state.active_index = None

    client = TestClient(server.app)
    r = client.post(
        "/api/benchmarks/run-sample",
        json={"drive_id": "synth_karlsruhe", "auto_load_map": True},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["auto_loaded_map"] is True
    assert len(loaded_queries) == 1
    assert server.state.active_graph is g_karlsruhe
    assert body["gt_in_active_map"] is True
    # Running again while already covered must NOT re-fetch!
    r2 = client.post(
        "/api/benchmarks/run-sample",
        json={"drive_id": "synth_karlsruhe", "auto_load_map": True},
    )
    assert r2.status_code == 200
    assert r2.json()["auto_loaded_map"] is False
    assert len(loaded_queries) == 1
