"""Unit tests for Stage 3.5 visual_rerank (strict watermark rejection & safe candidate reranking)."""

from __future__ import annotations

import numpy as np

from driftgeist.osm_graph import RoadGraph
from driftgeist.visual_rerank import _is_valid_scene_ocr_token, score_candidate_visual_match


def test_ocr_filter_rejects_hud_watermarks_gps_and_generic_signs():
    # Dashcam watermarks, GPS coordinates, speeds, timestamps, and brands MUST be rejected
    for bad in (
        "NEXTBASE",
        "N53.18171 W2.46521",
        "N53.18797",
        "W2.45484",
        "46MPH",
        "100 km/h",
        "13:10:06",
        "20/12/2024",
        "VIOFO A119",
        "GARMIN",
        "30",
        "50",
        "STOP",
        "EXIT",
        "AHEAD",
        "ONLY",
    ):
        ok, _, _ = _is_valid_scene_ocr_token(bad, 0.99)
        assert not ok, f"Should have rejected HUD/generic token: {bad!r}"

    # Genuine street names, highway route codes, and CJK place signs MUST pass
    ok1, norm1, ref1 = _is_valid_scene_ocr_token("Junipero Serra", 0.92)
    assert ok1 and norm1 == "junipero serra" and not ref1

    ok2, norm2, ref2 = _is_valid_scene_ocr_token("B 10", 0.95)
    assert ok2 and norm2 == "b10" and ref2

    ok3, norm3, ref3 = _is_valid_scene_ocr_token("有明", 0.98)
    assert ok3 and norm3 == "有明" and not ref3

    ok4, norm4, ref4 = _is_valid_scene_ocr_token("STEWART", 0.99)
    assert ok4 and norm4 == "stewart" and not ref4

    # Low-confidence tokens must be rejected
    ok_low, _, _ = _is_valid_scene_ocr_token("Junipero Serra", 0.55)
    assert not ok_low


def _make_tiny_graph() -> RoadGraph:
    """Minimal 3-edge RoadGraph with distinct OSM highway classes & street names."""
    return RoadGraph(
        name="TinyTest",
        cache_key="tiny_test",
        origin_lat=37.72,
        origin_lon=-122.47,
        bbox=(37.71, -122.48, 37.73, -122.46),
        radius_km=1.0,
        node_x=np.array([0.0, 100.0, 200.0, 300.0], dtype=np.float32),
        node_y=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        node_out_offsets=np.array([0, 1, 2, 3, 3], dtype=np.int32),
        node_out_edges=np.array([0, 1, 2], dtype=np.int32),
        edge_u=np.array([0, 1, 2], dtype=np.int32),
        edge_v=np.array([1, 2, 3], dtype=np.int32),
        edge_rev=np.array([-1, -1, -1], dtype=np.int32),
        edge_length=np.array([100.0, 100.0, 100.0], dtype=np.float32),
        edge_start_heading=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        edge_end_heading=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        edge_is_roundabout=np.array([0, 0, 0], dtype=np.uint8),
        edge_is_tunnel=np.array([0, 0, 0], dtype=np.uint8),
        edge_is_bridge=np.array([0, 0, 0], dtype=np.uint8),
        edge_oneway=np.array([1, 1, 0], dtype=np.uint8),
        edge_pt_offsets=np.array([0, 2, 4, 6], dtype=np.int32),
        pts_x=np.array([0.0, 100.0, 100.0, 200.0, 200.0, 300.0], dtype=np.float32),
        pts_y=np.zeros(6, dtype=np.float32),
        pts_s=np.array([0.0, 100.0, 0.0, 100.0, 0.0, 100.0], dtype=np.float32),
        pts_heading=np.zeros(6, dtype=np.float32),
        edge_names=["Junipero Serra Boulevard", "A 5", "Quiet Oak Lane"],
        edge_highways=["trunk", "motorway", "residential"],
    )


def test_visual_rerank_scores_road_class_and_ocr_bounded():
    g = _make_tiny_graph()
    vc = {
        "road_class_probs": {"highway": 0.55, "arterial": 0.25, "residential": 0.10, "rural": 0.10},
        "ocr_tokens": [
            {"raw": "Junipero Serra", "norm": "junipero serra", "is_ref": False, "confidence": 0.92},
            {"raw": "A 5", "norm": "a5", "is_ref": True, "confidence": 0.95},
        ],
    }

    b_hw, info_hw = score_candidate_visual_match(g, [0, 1], vc)
    b_res, info_res = score_candidate_visual_match(g, [2], vc)

    assert info_hw["road_bonus"] > 0.0
    assert info_res["road_bonus"] < 0.0
    assert -1.5 <= info_hw["road_bonus"] <= 1.5
    assert -1.5 <= info_res["road_bonus"] <= 1.5
    assert info_hw["ocr_bonus"] > 5.0
    assert len(info_hw["matched_ocr_streets"]) == 2
    assert info_res["ocr_bonus"] == 0.0
    assert b_hw > b_res + 6.0
