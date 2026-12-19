"""Unit tests for DRIFTGEIST zero-CU monocular video motion extractor."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from driftgeist.video_vo import FOV_PRESETS, extract_video_motion


def _make_textured_panorama(pano_w: int = 2400, pano_h: int = 600, seed: int = 42) -> np.ndarray:
    """Create a rich, horizontally seamless multi-scale cylindrical panorama (BGR uint8)."""
    rng = np.random.default_rng(seed)
    pano = np.zeros((pano_h, pano_w, 3), dtype=np.float32)
    pad = 128
    for sigma, amp in ((36.0, 68.0), (14.0, 52.0), (5.0, 34.0), (1.5, 18.0)):
        noise = rng.normal(0.0, 1.0, (pano_h, pano_w, 3)).astype(np.float32)
        tiled = np.concatenate([noise[:, -pad:], noise, noise[:, :pad]], axis=1)
        k = (int(sigma * 4) | 1)
        blurred = cv2.GaussianBlur(tiled, (k, k), sigma)[:, pad:-pad]
        blurred = blurred / (float(np.std(blurred)) + 1e-6) * amp
        pano += blurred
    return np.clip(pano + 128.0, 0.0, 255.0).astype(np.uint8)


def _render_pinhole_pan_video(
    out_path: Path,
    total_yaw_rad: float,
    duration_sec: float = 5.0,
    fps: float = 16.0,
    width: int = 640,
    height: int = 360,
    hfov_deg: float = 82.0,
    seed: int = 42,
) -> Path:
    """Render a synthetic pinhole-camera pure-yaw pan video across a 360-deg panorama.

    Coordinate convention:
      ``total_yaw_rad > 0`` = camera turns LEFT (CCW in ENU), so static background
      features sweep RIGHT across the image (``u_flow > 0``).
    """
    pano = _make_textured_panorama(seed=seed)
    pano_h, pano_w = pano.shape[:2]

    fx = (0.5 * width) / math.tan(math.radians(hfov_deg * 0.5))
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    xs = (np.arange(width, dtype=np.float32) - cx) / fx
    ys = (np.arange(height, dtype=np.float32) - cy) / fx
    xn, yn = np.meshgrid(xs, ys)
    base_phi = np.arctan(xn)
    elev = np.arctan(yn / np.sqrt(1.0 + xn * xn))
    map_y = np.clip((0.5 + elev / math.radians(70.0)) * (pano_h - 1), 0.0, pano_h - 1).astype(np.float32)

    n_frames = int(round(duration_sec * fps)) + 1
    yaws = np.linspace(0.0, total_yaw_rad, n_frames)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to open VideoWriter at {out_path}"
    try:
        for yaw in yaws:
            # Static feature at world azimuth phi projects to atan(xn) = phi + yaw
            # => world azimuth sampled by ray xn is phi = atan(xn) - yaw
            phi = base_phi - float(yaw)
            map_x = (((phi / (2.0 * math.pi)) % 1.0) * (pano_w - 1)).astype(np.float32)
            frame = cv2.remap(pano, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def _make_tile_texture(size: int = 512, seed: int = 10) -> np.ndarray:
    """Create a seamless 2D multi-scale RGB texture for 3D street synthesis."""
    rng = np.random.default_rng(seed)
    tex = np.zeros((size, size, 3), dtype=np.float32)
    for sigma, amp in ((14.0, 48.0), (5.0, 36.0), (1.8, 22.0)):
        n = rng.normal(0.0, 1.0, (size, size, 3)).astype(np.float32)
        tiled = np.tile(n, (3, 3, 1))
        k = (int(sigma * 4) | 1)
        b = cv2.GaussianBlur(tiled, (k, k), sigma)[size : 2 * size, size : 2 * size]
        tex += b / (float(np.std(b)) + 1e-6) * amp
    return np.clip(tex + 128.0, 0.0, 255.0).astype(np.uint8)


def _render_3d_street_video(
    out_path: Path,
    z_positions: np.ndarray,
    sky_brightness: np.ndarray | None = None,
    wall_scale: np.ndarray | None = None,
    fps: float = 16.0,
    width: int = 480,
    height: int = 270,
    hfov_deg: float = 82.0,
    add_passing_box: bool = False,
) -> Path:
    """Render a synthetic 3D urban street drive (textured road + side walls + sky)."""
    road_tex = _make_tile_texture(512, seed=11)
    wall_tex = _make_tile_texture(512, seed=29)

    fx = (0.5 * width) / math.tan(math.radians(hfov_deg * 0.5))
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    xs = (np.arange(width, dtype=np.float32) - cx) / fx
    ys = (np.arange(height, dtype=np.float32) - cy) / fx
    xn, yn = np.meshgrid(xs, ys)

    h_cam = 1.35
    half_w = 7.5
    z_ground = np.where(yn > 1e-4, h_cam / np.maximum(yn, 1e-4), 1e9)
    z_wall = np.where(np.abs(xn) > 1e-4, half_w / np.maximum(np.abs(xn), 1e-4), 1e9)
    y_wall = yn * z_wall
    hit_wall = (z_wall < z_ground) & (z_wall < 120.0) & (y_wall > -10.0)
    hit_road = (~hit_wall) & (z_ground < 120.0)
    x_road = xn * z_ground
    u_road = ((x_road * 24.0) % 512.0).astype(np.float32)
    v_wall = (((y_wall + 12.0) * 20.0) % 512.0).astype(np.float32)

    n_frames = len(z_positions)
    if sky_brightness is None:
        sky_brightness = np.full(n_frames, 210.0, dtype=np.float64)
    if wall_scale is None:
        wall_scale = np.ones(n_frames, dtype=np.float64)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            z_cam = float(z_positions[i])
            sky_val = int(np.clip(sky_brightness[i], 0, 255))
            frame = np.full((height, width, 3), sky_val, dtype=np.uint8)

            v_road = (((z_cam + z_ground) * 24.0) % 512.0).astype(np.float32)
            u_wall = (((z_cam + z_wall) * 20.0) % 512.0).astype(np.float32)

            road_img = cv2.remap(road_tex, u_road, v_road, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            wall_img = cv2.remap(wall_tex, u_wall, v_wall, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

            ws = float(wall_scale[i])
            if ws < 0.999:
                road_img = np.clip(road_img.astype(np.float32) * ws, 0, 255).astype(np.uint8)
                wall_img = np.clip(wall_img.astype(np.float32) * ws, 0, 255).astype(np.uint8)

            frame[hit_road] = road_img[hit_road]
            frame[hit_wall] = wall_img[hit_wall]

            if add_passing_box:
                # Draw a high-contrast distracting object racing across the left side
                bx0 = int((i * 29) % max(1, width - 90))
                cv2.rectangle(frame, (bx0, int(0.32 * height)), (bx0 + 85, int(0.66 * height)), (30, 220, 240), -1)
                cv2.rectangle(frame, (bx0 + 15, int(0.38 * height)), (bx0 + 70, int(0.60 * height)), (20, 20, 20), -1)

            writer.write(frame)
    finally:
        writer.release()
    return out_path


def test_fov_presets_contract() -> None:
    assert FOV_PRESETS == {
        "auto": 82.0,
        "standard": 74.0,
        "wide_dashcam": 102.0,
        "ultrawide": 122.0,
    }


def test_pure_left_turn_positive_90_deg(tmp_path: Path) -> None:
    """Test 1: Pure Left Turn (+90 deg pan) -> integrated yaw > 0 within +/-12% of +pi/2."""
    video = _render_pinhole_pan_video(
        tmp_path / "left_90.mp4",
        total_yaw_rad=+math.pi / 2.0,
        duration_sec=5.0,
        fps=16.0,
        hfov_deg=82.0,
        seed=101,
    )
    res = extract_video_motion(video, hfov_deg=82.0, target_fps=8.0)

    total_yaw = float(np.trapezoid(res["yaw_rate_rad_s"], res["timestamps"]))
    assert total_yaw > 0.0, f"Left turn must produce POSITIVE yaw, got {total_yaw:.4f}"
    assert math.isclose(total_yaw, math.pi / 2.0, rel_tol=0.12), (
        f"Integrated left-turn yaw {math.degrees(total_yaw):.2f} deg outside +/-12% of +90 deg"
    )
    # 90 deg is below the 105 deg roundabout threshold
    assert res["meta"]["roundabout_detected"] is False
    assert res["meta"]["roundabout_spin"] is None


def test_pure_right_turn_negative_90_deg(tmp_path: Path) -> None:
    """Test 2: Pure Right Turn (-90 deg pan) -> integrated yaw < 0 within +/-12% of -pi/2."""
    video = _render_pinhole_pan_video(
        tmp_path / "right_90.mp4",
        total_yaw_rad=-math.pi / 2.0,
        duration_sec=5.0,
        fps=16.0,
        hfov_deg=82.0,
        seed=202,
    )
    res = extract_video_motion(video, hfov_deg=82.0, target_fps=8.0)

    total_yaw = float(np.trapezoid(res["yaw_rate_rad_s"], res["timestamps"]))
    assert total_yaw < 0.0, f"Right turn must produce NEGATIVE yaw, got {total_yaw:.4f}"
    assert math.isclose(total_yaw, -math.pi / 2.0, rel_tol=0.12), (
        f"Integrated right-turn yaw {math.degrees(total_yaw):.2f} deg outside +/-12% of -90 deg"
    )


def test_heavy_privacy_blur_stress_90_deg(tmp_path: Path) -> None:
    """Test 3: Heavy Privacy-Blur Stress Test (blur_ksize=35) -> still within +/-18% of +pi/2."""
    video = _render_pinhole_pan_video(
        tmp_path / "left_90_blur.mp4",
        total_yaw_rad=+math.pi / 2.0,
        duration_sec=5.0,
        fps=16.0,
        hfov_deg=82.0,
        seed=303,
    )
    preview_path = tmp_path / "blurred_preview.mp4"
    res = extract_video_motion(
        video,
        hfov_deg=82.0,
        privacy_blur=True,
        blur_ksize=35,
        target_fps=8.0,
        output_preview_path=preview_path,
    )

    total_yaw = float(np.trapezoid(res["yaw_rate_rad_s"], res["timestamps"]))
    assert total_yaw > 0.0
    assert math.isclose(total_yaw, math.pi / 2.0, rel_tol=0.18), (
        f"Blurred left-turn yaw {math.degrees(total_yaw):.2f} deg outside +/-18% of +90 deg"
    )
    assert res["meta"]["privacy_blur"] is True
    assert res["meta"]["blur_ksize"] == 35
    assert res["meta"]["preview_path"] == str(preview_path)
    assert preview_path.exists() and preview_path.stat().st_size > 1000

    # Verify the exported preview video is actually heavily blurred compared to source
    cap_src = cv2.VideoCapture(str(video))
    ok_s, f_src = cap_src.read()
    cap_src.release()
    cap_prv = cv2.VideoCapture(str(preview_path))
    ok_p, f_prv = cap_prv.read()
    cap_prv.release()
    assert ok_s and ok_p
    f_src_small = cv2.resize(f_src, (f_prv.shape[1], f_prv.shape[0]), interpolation=cv2.INTER_AREA)
    lap_src = float(cv2.Laplacian(cv2.cvtColor(f_src_small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_prv = float(cv2.Laplacian(cv2.cvtColor(f_prv, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap_prv < 0.15 * lap_src, (
        f"Preview does not appear heavily blurred: src_lap={lap_src:.1f}, prv_lap={lap_prv:.1f}"
    )


def test_stop_detection_moving_static_moving(tmp_path: Path) -> None:
    """Test 4: Stop Detection (moving -> 3 s static -> moving) catches stationary interval & speed ~0."""
    fps = 16.0
    dt = 1.0 / fps
    # 2.5 s moving at 10 m/s -> 3.0 s static -> 2.5 s moving at 10 m/s (total 8.0 s)
    t_move1 = 2.5
    t_stop = 3.0
    t_move2 = 2.5
    n1 = int(round(t_move1 * fps))
    n2 = int(round(t_stop * fps))
    n3 = int(round(t_move2 * fps))

    z1 = np.arange(n1, dtype=np.float64) * (10.0 * dt)
    z2 = np.full(n2, z1[-1], dtype=np.float64)
    z3 = z1[-1] + np.arange(1, n3 + 1, dtype=np.float64) * (10.0 * dt)
    z_all = np.concatenate([z1, z2, z3])

    video = _render_3d_street_video(tmp_path / "stop_test.mp4", z_positions=z_all, fps=fps)
    res = extract_video_motion(video, hfov_deg=82.0, target_fps=8.0)

    ts = res["timestamps"]
    spd = res["speed_m_s"]
    yaw = res["yaw_rate_rad_s"]
    stopped = res["is_stopped"]

    # Interior of stationary window [3.0 s .. 5.0 s] must be flagged stopped with speed == 0
    mid_stop = (ts >= 3.0) & (ts <= 5.0)
    assert np.sum(mid_stop) >= 10
    assert float(np.mean(stopped[mid_stop])) >= 0.90
    assert float(np.max(spd[stopped == 1])) == 0.0
    assert float(np.max(np.abs(yaw[stopped == 1]))) == 0.0
    assert float(np.mean(spd[mid_stop])) < 0.2

    # Moving intervals [0.5 s .. 2.0 s] and [6.0 s .. 7.5 s] must be moving at realistic urban speed
    mid_move1 = (ts >= 0.5) & (ts <= 2.0)
    mid_move2 = (ts >= 6.0) & (ts <= 7.5)
    assert float(np.mean(stopped[mid_move1])) == 0.0
    assert float(np.mean(stopped[mid_move2])) == 0.0
    assert 6.0 <= float(np.mean(spd[mid_move1])) <= 16.0
    assert 6.0 <= float(np.mean(spd[mid_move2])) <= 16.0
    assert res["meta"]["stopped_pct"] > 20.0


def test_tunnel_luminance_collapse(tmp_path: Path) -> None:
    """Test 5: Tunnel Luminance (bright sky -> 4 s dark tunnel -> bright sky) sets tunnel_detected."""
    fps = 16.0
    dt = 1.0 / fps
    # 2.5 s bright -> 4.0 s dark tunnel -> 2.5 s bright (9.0 s total)
    n_total = int(round(9.0 * fps))
    t_arr = np.arange(n_total, dtype=np.float64) * dt
    z_all = t_arr * 10.0

    in_tun = (t_arr >= 2.5) & (t_arr <= 6.5)
    sky = np.where(in_tun, 22.0, 215.0)
    wall_scale = np.where(in_tun, 0.25, 1.0)

    video = _render_3d_street_video(
        tmp_path / "tunnel_test.mp4",
        z_positions=z_all,
        sky_brightness=sky,
        wall_scale=wall_scale,
        fps=fps,
    )
    res = extract_video_motion(video, hfov_deg=82.0, target_fps=8.0)

    assert res["meta"]["tunnel_detected"] is True
    ts = res["timestamps"]
    tun_flags = res["is_tunnel"]
    assert tun_flags.dtype == np.uint8
    # Interior of tunnel [3.0 s .. 6.0 s] flagged as tunnel
    assert float(np.mean(tun_flags[(ts >= 3.0) & (ts <= 6.0)])) >= 0.90
    # Outside tunnel [0.0 s .. 2.0 s] and [7.0 s .. 8.8 s] not flagged
    assert float(np.mean(tun_flags[ts <= 2.0])) == 0.0
    assert float(np.mean(tun_flags[ts >= 7.0])) == 0.0


def test_roundabout_detection_ccw_and_cw(tmp_path: Path) -> None:
    """Sustained >105 deg steady turning detects roundabout and reports CCW/CW spin."""
    v_ccw = _render_pinhole_pan_video(
        tmp_path / "rb_ccw.mp4",
        total_yaw_rad=+math.radians(170.0),
        duration_sec=5.5,
        fps=16.0,
        hfov_deg=82.0,
        seed=404,
    )
    res_ccw = extract_video_motion(v_ccw, hfov_deg=82.0, target_fps=8.0)
    assert res_ccw["meta"]["roundabout_detected"] is True
    assert res_ccw["meta"]["roundabout_spin"] == "CCW"
    assert int(np.sum(res_ccw["is_roundabout"])) > 10

    v_cw = _render_pinhole_pan_video(
        tmp_path / "rb_cw.mp4",
        total_yaw_rad=-math.radians(170.0),
        duration_sec=5.5,
        fps=16.0,
        hfov_deg=82.0,
        seed=505,
    )
    res_cw = extract_video_motion(v_cw, hfov_deg=82.0, target_fps=8.0)
    assert res_cw["meta"]["roundabout_detected"] is True
    assert res_cw["meta"]["roundabout_spin"] == "CW"


def test_outlier_robustness_and_return_schema(tmp_path: Path) -> None:
    """Huber IRLS resists moving foreground outliers and returns exact public schema."""
    fps = 16.0
    dt = 1.0 / fps
    z_all = np.arange(int(round(4.0 * fps)), dtype=np.float64) * (10.0 * dt)
    video = _render_3d_street_video(
        tmp_path / "outlier_drive.mp4",
        z_positions=z_all,
        fps=fps,
        add_passing_box=True,
    )
    res = extract_video_motion(video, fov_preset="auto", target_fps=8.0)

    # Verify exact return dict schema & dtypes
    expected_keys = {
        "timestamps",
        "speed_m_s",
        "yaw_rate_rad_s",
        "is_roundabout",
        "is_tunnel",
        "is_stopped",
        "meta",
    }
    assert set(res.keys()) == expected_keys
    n = res["meta"]["n_frames"]
    assert n >= 20
    for k in ("timestamps", "speed_m_s", "yaw_rate_rad_s"):
        assert isinstance(res[k], np.ndarray) and res[k].dtype == np.float64 and len(res[k]) == n
    for k in ("is_roundabout", "is_tunnel", "is_stopped"):
        assert isinstance(res[k], np.ndarray) and res[k].dtype == np.uint8 and len(res[k]) == n

    expected_meta_keys = {
        "duration_sec",
        "n_frames",
        "sample_fps",
        "hfov_deg",
        "privacy_blur",
        "blur_ksize",
        "process_ms",
        "width",
        "height",
        "roundabout_detected",
        "roundabout_spin",
        "tunnel_detected",
        "stopped_pct",
        "preview_path",
    }
    assert set(res["meta"].keys()) == expected_meta_keys
    assert res["timestamps"][0] == 0.0
    assert np.all(np.diff(res["timestamps"]) > 0.0)
    # Straight driving despite racing distracting foreground box -> yaw stays near 0, speed urban
    assert abs(float(np.mean(res["yaw_rate_rad_s"]))) < 0.08
    assert 6.0 <= float(np.mean(res["speed_m_s"])) <= 16.0


def test_missing_video_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_video_motion(tmp_path / "does_not_exist.mp4")
