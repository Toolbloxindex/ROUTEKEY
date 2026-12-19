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


def test_privacy_fail_closed_and_raw_upload_deleted(tmp_path: Path, monkeypatch) -> None:
    """Bug #5 Regression: privacy_blur=True MUST fail closed (never serve raw) and delete raw upload."""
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

    # 1. Simulate a job dir where preview.mp4 is missing and input.mp4 exists with privacy_blur=True
    jdir = jobs_dir / "leaktest0001"
    jdir.mkdir()
    (jdir / "input.mp4").write_bytes(b"RAW_UNBLURRED_SECRET")
    (jdir / "job.json").write_text(
        json.dumps({"job_id": "leaktest0001", "served_file": "input.mp4", "privacy_blur": True}),
        encoding="utf-8",
    )
    client = TestClient(server.app)
    r = client.get("/api/video/leaktest0001")
    assert r.status_code in (404, 500), f"Privacy fail-open! Served raw input with status {r.status_code}"
    assert b"RAW_UNBLURRED_SECRET" not in r.content

    # 2. Missing preview.mp4 when served_file points to preview.mp4 must NEVER fall back to input.mp4
    (jdir / "job.json").write_text(
        json.dumps({"job_id": "leaktest0001", "served_file": "preview.mp4", "privacy_blur": True}),
        encoding="utf-8",
    )
    r2 = client.get("/api/video/leaktest0001")
    assert r2.status_code == 404
    assert b"RAW_UNBLURRED_SECRET" not in r2.content

    # 3. Real _run_locate_video_sync with privacy_blur=True MUST delete input.* and fail closed if preview missing
    vid = _render_pinhole_pan_video(tmp_path / "pan.mp4", math.pi / 2.0, duration_sec=4.0, fps=12.0)
    jdir2 = jobs_dir / "realjob0002"
    jdir2.mkdir()
    in_copy = jdir2 / "input.mp4"
    in_copy.write_bytes(vid.read_bytes())

    # Monkeypatch extract_video_motion to simulate preview encoder failure
    orig_extract = server.extract_video_motion

    def _broken_preview(*args, **kwargs):
        out = orig_extract(*args, **{**kwargs, "output_preview_path": None})
        return out

    monkeypatch.setattr(server, "extract_video_motion", _broken_preview)
    with pytest.raises(RuntimeError, match="Fail-closed privacy guard"):
        server._run_locate_video_sync(
            graph=g,
            input_path=in_copy,
            preview_path=jdir2 / "preview.mp4",
            privacy_blur=True,
            blur_ksize=35,
            fov_preset="auto",
            max_duration_sec=30.0,
            inference_mode="offline",
            speed_estimator="ground_plane",
            driving_side_clue="auto",
            job_dir=jdir2,
            delete_raw_after=True,
        )
    assert not in_copy.exists(), "Raw upload input.mp4 was NOT deleted after fail-closed error!"


def test_api_status_and_clue_resolver() -> None:
    client = TestClient(server.app)
    st = client.get("/api/status")
    assert st.status_code == 200
    body = st.json()
    assert "storage" in body and "inference_modes" in body and "speed_estimators" in body

    clues = client.get("/api/clues/search", params={"q": "portugal"})
    assert clues.status_code == 200
    cbody = clues.json()
    assert any(r["id"] == "portugal" for r in cbody["region_options"])
