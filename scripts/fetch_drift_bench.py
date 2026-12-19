#!/usr/bin/env python3
"""
Fetch a compact (< 600 MB), legally public, multi-continent real-world driving
benchmark suite with exact ground-truth routes and velocities for DRIFTGEIST.

Output directory: /root/driftgeist/benchmarks/data/
Manifest:         /root/driftgeist/benchmarks/data/manifest.json

Sources (all legally public, zero auth / zero CAPTCHA):
  1. KITTI Raw (Karlsruhe, Germany — Europe, RHT, CC BY-NC-SA 3.0)
     - 4 multi-minute drives via RemoteZip HTTP Range requests (image_02 + oxts only)
     - Exact 10 Hz OxTS GPS + IMU GT & calibrated P_rect_02 horizontal FOV
  2. comma2k19 (San Francisco & Daly City, CA, USA — North America, RHT, MIT)
     - 2 continuous 2-minute urban/suburban drives via RemoteZip on Chunk_1.zip
     - Exact 20 Hz ECEF GPS + IMU GT & calibrated EON camera horizontal FOV
  3. UK-Road-DashCam (Cheshire, United Kingdom — Europe, LHT, MIT)
     - 2 continuous 3-minute UK left-hand-traffic drives from HuggingFace
     - Exact 10 Hz embedded NMEA ($GPRMC + $GPGGA) GPS telemetry from MP4 track
  4. Tokyo CC-BY Dashcam (Tokyo, Japan — Asia, LHT, Creative Commons Attribution)
     - 1 clean 2-minute daytime clip via yt-dlp (skipped automatically if blocked)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from remotezip import RemoteZip
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
YTDLP_BIN = shutil.which("yt-dlp") or str(REPO_ROOT / ".venv" / "bin" / "yt-dlp")

KITTI_BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
KITTI_DRIVES = [
    {
        "date": "2011_09_30",
        "drive_id": "2011_09_30_drive_0027",
        "description": "Karlsruhe residential/urban loop with rich turns",
    },
    {
        "date": "2011_10_03",
        "drive_id": "2011_10_03_drive_0042",
        "description": "Karlsruhe fast arterial + urban turns",
    },
    {
        "date": "2011_09_30",
        "drive_id": "2011_09_30_drive_0033",
        "description": "Karlsruhe suburban/urban curves + intersections",
    },
    {
        "date": "2011_09_30",
        "drive_id": "2011_09_30_drive_0034",
        "description": "Karlsruhe residential neighborhood turns",
    },
]

COMMA2K19_CHUNK1_URL = (
    "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_1.zip"
)
# Official comma2k19 EON camera intrinsics (commaai/comma2k19 utils/camera.py)
COMMA2K19_W = 1164
COMMA2K19_H = 874
COMMA2K19_FOCAL = 910.0
COMMA2K19_HFOV_DEG = 2.0 * math.degrees(math.atan(COMMA2K19_W / (2.0 * COMMA2K19_FOCAL)))

COMMA2K19_DRIVES = [
    {
        "drive_id": "comma2k19_sf_2018_07_29_s3_4",
        "route": "Chunk_1/b0c9d2329ad1606b|2018-07-29--11-17-20",
        "segments": [3, 4],
        "region": "San Francisco, CA, USA",
        "description": "San Francisco daytime urban/suburban turns (2 continuous 1-min segments)",
    },
    {
        "drive_id": "comma2k19_dc_2018_08_17_s12_13",
        "route": "Chunk_1/b0c9d2329ad1606b|2018-08-17--14-17-47",
        "segments": [12, 13],
        "region": "Daly City, CA, USA",
        "description": "Daly City daytime suburban streets & turns (2 continuous 1-min segments)",
    },
]

UK_DASHCAM_BASE = "https://huggingface.co/datasets/aap9002/UK-Road-DashCam/resolve/main"
UK_DASHCAM_DRIVES = [
    {
        "drive_id": "uk_cheshire_125301_002",
        "filename": "241220_125301_002_FH.MP4",
        "region": "Cheshire, United Kingdom",
        "description": "UK LHT noon urban/suburban drive near Crewe/Nantwich with roundabouts & turns",
    },
    {
        "drive_id": "uk_cheshire_130801_007",
        "filename": "241220_130801_007_FH.MP4",
        "region": "Cheshire, United Kingdom",
        "description": "UK LHT afternoon roads & roundabouts near Winsford/Middlewich",
    },
]

TOKYO_CC_CLIPS = [
    {
        "drive_id": "tokyo_cc_shuto_day",
        "url": "https://www.youtube.com/watch?v=nfS7HDv1EH8",
        "start_sec": 120,
        "duration_sec": 120,
        "region": "Tokyo, Japan",
        "country": "japan",
        "continent": "Asia",
        "driving_side": "LHT",
        "license": "CC-BY (YouTube Creative Commons Attribution)",
        "description": "Tokyo daytime Metropolitan Expressway / Rainbow Bridge LHT drive (CC-BY, no GPS GT; out-of-map & LHT VO test)",
    }
]


# ---------------------------------------------------------------------------
# Geometry, kinematics, and turn-counting helpers
# ---------------------------------------------------------------------------

def wrap_pi(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def haversine_steps_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Segment distances in meters between consecutive WGS84 lat/lon points."""
    r_earth = 6371008.8
    lat1 = np.radians(lat[:-1])
    lat2 = np.radians(lat[1:])
    dlat = lat2 - lat1
    dlon = np.radians(lon[1:] - lon[:-1])
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon * 0.5) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def ecef_to_lla(ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert (N, 3) WGS84 ECEF meters to (lat_deg, lon_deg, alt_m)."""
    a = 6378137.0
    e2 = 6.69437999014e-3
    x, y, z = ecef[:, 0], ecef[:, 1], ecef[:, 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - e2))
    for _ in range(6):
        n_val = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + e2 * n_val * np.sin(lat), p)
    n_val = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - n_val
    return np.degrees(lat), np.degrees(lon), alt


def ecef_to_enu_matrix(lat_deg: float, lon_deg: float) -> np.ndarray:
    """3x3 rotation matrix from ECEF to local ENU (East, North, Up)."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    slat, clat = math.sin(lat), math.cos(lat)
    slon, clon = math.sin(lon), math.cos(lon)
    return np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=np.float64,
    )


def count_turns_and_yaw_stats(
    timestamps: np.ndarray,
    yaw_rad: np.ndarray,
    speed_m_s: np.ndarray,
    min_turn_deg: float = 30.0,
) -> dict[str, Any]:
    """
    Count discrete driving maneuvers (|delta_yaw| >= min_turn_deg) along a trajectory.
    Smoothed lightly (~1.0s) so sensor noise does not create spurious turns.
    """
    n = len(timestamps)
    if n < 10:
        return {"turn_count": 0, "total_abs_yaw_deg": 0.0, "net_yaw_deg": 0.0, "turns_deg": []}

    dt_med = float(np.median(np.diff(timestamps)))
    win = max(5, int(round(1.0 / max(dt_med, 1e-3))))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)

    yaw_u = np.unwrap(yaw_rad)
    yaw_smooth = savgol_filter(yaw_u, win, polyorder=2) if win >= 5 else yaw_u
    dyaw_dt = np.gradient(yaw_smooth, timestamps)

    moving = speed_m_s > 1.0
    dyaw_step = np.diff(yaw_smooth)
    total_abs_yaw_deg = float(np.degrees(np.sum(np.abs(dyaw_step[moving[:-1]]))))
    net_yaw_deg = float(np.degrees(yaw_smooth[-1] - yaw_smooth[0]))

    # Segment contiguous turning intervals where |dyaw/dt| > 0.08 rad/s (~4.6 deg/s)
    # and vehicle is moving, allowing brief < 1.2s pauses/inflections of same sign.
    turns_deg: list[float] = []
    in_turn = False
    turn_sign = 0
    turn_start_yaw = 0.0
    last_active_t = 0.0
    last_active_yaw = 0.0

    for i in range(n):
        rate = float(dyaw_dt[i])
        t_i = float(timestamps[i])
        y_i = float(yaw_smooth[i])
        is_turning = bool(moving[i] and abs(rate) >= 0.08)
        sgn = 1 if rate > 0 else -1

        if not in_turn:
            if is_turning:
                in_turn = True
                turn_sign = sgn
                turn_start_yaw = y_i
                last_active_t = t_i
                last_active_yaw = y_i
        else:
            if is_turning and sgn == turn_sign:
                last_active_t = t_i
                last_active_yaw = y_i
            elif (is_turning and sgn != turn_sign) or (t_i - last_active_t >= 1.2):
                delta = math.degrees(last_active_yaw - turn_start_yaw)
                if abs(delta) >= min_turn_deg:
                    turns_deg.append(round(delta, 1))
                if is_turning and sgn != turn_sign:
                    in_turn = True
                    turn_sign = sgn
                    turn_start_yaw = y_i
                    last_active_t = t_i
                    last_active_yaw = y_i
                else:
                    in_turn = False

    if in_turn:
        delta = math.degrees(last_active_yaw - turn_start_yaw)
        if abs(delta) >= min_turn_deg:
            turns_deg.append(round(delta, 1))

    return {
        "turn_count": len(turns_deg),
        "total_abs_yaw_deg": round(total_abs_yaw_deg, 1),
        "net_yaw_deg": round(net_yaw_deg, 1),
        "turns_deg": turns_deg,
    }


def probe_video_info(mp4_path: Path) -> dict[str, Any]:
    """Return exact width, height, nb_frames, duration, fps, size_bytes via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,nb_read_packets:format=duration",
        "-of",
        "json",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    st = info["streams"][0]
    fmt = info["format"]
    num, den = (int(x) for x in st["r_frame_rate"].split("/"))
    fps = num / den if den else 0.0
    nb_frames = int(st.get("nb_frames") or st.get("nb_read_packets") or 0)
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "nb_frames": nb_frames,
        "duration_sec": float(fmt["duration"]),
        "fps": fps,
        "file_size_bytes": mp4_path.stat().st_size,
        "file_size_mb": round(mp4_path.stat().st_size / (1024 * 1024), 2),
    }


def round_list(arr: np.ndarray, ndigits: int) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


# ---------------------------------------------------------------------------
# Fast contiguous HTTP Range extractor for RemoteZip members
# ---------------------------------------------------------------------------

class _RangeStreamReader:
    """Buffered streaming reader over an HTTP Range response."""

    def __init__(self, url: str, start: int, end: int, chunk_size: int = 1 << 20):
        self.resp = requests.get(
            url,
            headers={"Range": f"bytes={start}-{end}"},
            stream=True,
            timeout=120,
        )
        self.resp.raise_for_status()
        self.it = self.resp.iter_content(chunk_size=chunk_size)
        self.buf = bytearray()
        self.pos = start

    def read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            try:
                chunk = next(self.it)
            except StopIteration:
                raise EOFError(f"Unexpected EOF at byte {self.pos}, needed {n}, have {len(self.buf)}")
            if chunk:
                self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        self.pos += n
        return out

    def skip_to(self, target_offset: int) -> None:
        delta = target_offset - self.pos
        if delta < 0:
            raise ValueError(f"Cannot seek backwards from {self.pos} to {target_offset}")
        if delta > 0:
            self.read_exact(delta)

    def close(self) -> None:
        self.resp.close()


def extract_zip_members_fast(
    url: str,
    rz: RemoteZip,
    infos: list[Any],
    dest_dir: Path | None = None,
) -> dict[str, bytes] | None:
    """
    Extract selected ZipInfo members. Uses a single contiguous HTTP Range stream
    whenever the members are packed contiguously (saving ~1,000+ HTTP round-trips),
    falling back to RemoteZip.read() otherwise.

    If dest_dir is provided, writes each member by basename into dest_dir and returns None.
    Otherwise returns {member.filename: bytes}.
    """
    infos_sorted = sorted(infos, key=lambda x: x.header_offset)
    if not infos_sorted:
        return {} if dest_dir is None else None

    first_off = infos_sorted[0].header_offset
    last = infos_sorted[-1]
    # Add generous slack for the last member's local file header
    last_end = last.header_offset + last.compress_size + 512
    total_comp = sum(i.compress_size for i in infos_sorted)
    span = last_end - first_off

    contiguous = span <= total_comp + len(infos_sorted) * 512 + 65536
    out_map: dict[str, bytes] | None = {} if dest_dir is None else None

    if contiguous:
        reader = _RangeStreamReader(url, first_off, last_end)
        try:
            for info in infos_sorted:
                reader.skip_to(info.header_offset)
                lhdr = reader.read_exact(30)
                sig, _, _, comp_type, _, _, _, _, _, fn_len, ex_len = struct.unpack("<IHHHHHIIIHH", lhdr)
                if sig != 0x04034B50:
                    raise ValueError(f"Bad ZIP local header signature {sig:#x} for {info.filename}")
                reader.read_exact(fn_len + ex_len)
                comp_data = reader.read_exact(info.compress_size)
                if comp_type == 0:
                    data = comp_data
                elif comp_type == 8:
                    data = zlib.decompress(comp_data, -zlib.MAX_WBITS)
                else:
                    raise ValueError(f"Unsupported ZIP compression method {comp_type}")
                if dest_dir is not None:
                    (dest_dir / Path(info.filename).name).write_bytes(data)
                else:
                    assert out_map is not None
                    out_map[info.filename] = data
        finally:
            reader.close()
        return out_map

    # Fallback: individual RemoteZip reads
    for info in infos_sorted:
        data = rz.read(info.filename)
        if dest_dir is not None:
            (dest_dir / Path(info.filename).name).write_bytes(data)
        else:
            assert out_map is not None
            out_map[info.filename] = data
    return out_map


# ---------------------------------------------------------------------------
# 1. KITTI Raw Fetcher (Karlsruhe, Germany — Europe, RHT)
# ---------------------------------------------------------------------------

def parse_kitti_timestamps(lines: list[str]) -> np.ndarray:
    secs: list[float] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        dt_part, frac = s.split(".")
        dt = datetime.strptime(dt_part, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        secs.append(dt.timestamp() + float("0." + frac))
    arr = np.asarray(secs, dtype=np.float64)
    return arr - arr[0]


def fetch_kitti_calib(date: str) -> dict[str, float]:
    url = f"{KITTI_BASE}/{date}_calib.zip"
    with RemoteZip(url) as z:
        txt = z.read(f"{date}/calib_cam_to_cam.txt").decode("utf-8")
    s_rect: list[float] | None = None
    p_rect: list[float] | None = None
    for line in txt.splitlines():
        if line.startswith("S_rect_02:"):
            s_rect = [float(x) for x in line.split()[1:]]
        elif line.startswith("P_rect_02:"):
            p_rect = [float(x) for x in line.split()[1:]]
    if s_rect is None or p_rect is None:
        raise RuntimeError(f"Missing S_rect_02 / P_rect_02 in {url}")
    w, h = s_rect[0], s_rect[1]
    fx = p_rect[0]
    hfov_deg = 2.0 * math.degrees(math.atan(w / (2.0 * fx)))
    return {"width": w, "height": h, "fx": fx, "hfov_deg": hfov_deg}


def fetch_kitti_drive(spec: dict[str, str], calib_cache: dict[str, dict[str, float]], force: bool) -> dict[str, Any]:
    date = spec["date"]
    drive_id = spec["drive_id"]
    mp4_path = DATA_DIR / f"{drive_id}.mp4"
    gt_path = DATA_DIR / f"{drive_id}_gt.json"

    if not force and mp4_path.exists() and gt_path.exists():
        print(f"[KITTI] Skipping {drive_id} (already exists)")
        gt = json.loads(gt_path.read_text())
        vid_info = probe_video_info(mp4_path)
        return _build_manifest_entry(gt, mp4_path, gt_path, vid_info)

    if date not in calib_cache:
        print(f"[KITTI] Fetching calibration {date}_calib.zip ...")
        calib_cache[date] = fetch_kitti_calib(date)
    calib = calib_cache[date]

    zip_url = f"{KITTI_BASE}/{drive_id}/{drive_id}_sync.zip"
    prefix = f"{date}/{drive_id}_sync"
    print(f"[KITTI] Opening RemoteZip for {drive_id} ...")

    with RemoteZip(zip_url) as rz:
        all_infos = rz.infolist()
        img_infos = [
            i for i in all_infos
            if i.filename.startswith(f"{prefix}/image_02/data/") and i.filename.endswith(".png")
        ]
        oxts_infos = [
            i for i in all_infos
            if i.filename.startswith(f"{prefix}/oxts/data/") and i.filename.endswith(".txt")
        ]
        if len(img_infos) != len(oxts_infos) or len(img_infos) == 0:
            raise RuntimeError(f"Mismatched KITTI frame counts: img={len(img_infos)}, oxts={len(oxts_infos)}")

        ts_img = parse_kitti_timestamps(rz.read(f"{prefix}/image_02/timestamps.txt").decode().splitlines())
        ts_oxts = parse_kitti_timestamps(rz.read(f"{prefix}/oxts/timestamps.txt").decode().splitlines())
        n_frames = len(ts_img)
        duration_sec = float(ts_img[-1])
        fps = (n_frames - 1) / duration_sec

        # Extract all OxTS packets in a single Range GET (~0.6-0.9 MB)
        print(f"  Extracting {len(oxts_infos)} OxTS files ...")
        oxts_bytes = extract_zip_members_fast(zip_url, rz, oxts_infos, dest_dir=None)
        assert oxts_bytes is not None
        rows = np.array(
            [[float(x) for x in oxts_bytes[k].decode().strip().split()] for k in sorted(oxts_bytes.keys())],
            dtype=np.float64,
        )

        # Stream image_02 PNGs into temp dir, encode compact mp4, and delete PNGs immediately
        with tempfile.TemporaryDirectory(prefix=f"kitti_{drive_id}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            img_mb = sum(i.compress_size for i in img_infos) / 1e6
            print(f"  Streaming {len(img_infos)} image_02 PNGs ({img_mb:.1f} MB) -> temp dir ...")
            extract_zip_members_fast(zip_url, rz, img_infos, dest_dir=tmp_dir)

            # Verify first PNG resolution matches calibration width
            first_png = sorted(tmp_dir.glob("*.png"))[0]
            im0 = cv2.imread(str(first_png))
            if im0 is None:
                raise RuntimeError(f"Failed to read extracted PNG {first_png}")
            actual_h, actual_w = im0.shape[:2]
            hfov_deg = 2.0 * math.degrees(math.atan(actual_w / (2.0 * calib["fx"])))

            print(f"  Encoding {mp4_path.name} (640px H.264 CRF 20 @ {fps:.3f} fps) ...")
            tmp_mp4 = DATA_DIR / f".{drive_id}.tmp.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                f"{fps:.6f}",
                "-i",
                str(tmp_dir / "%010d.png"),
                "-vf",
                "scale=640:-2",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(tmp_mp4),
            ]
            subprocess.run(cmd, check=True)
            tmp_mp4.replace(mp4_path)
            # Exiting TemporaryDirectory immediately deletes all raw PNGs!

    vid_info = probe_video_info(mp4_path)
    if vid_info["nb_frames"] != n_frames:
        raise RuntimeError(f"Frame count mismatch for {drive_id}: mp4={vid_info['nb_frames']} vs gt={n_frames}")

    # Parse KITTI OxTS fields (30 columns per KITTI raw dataformat.txt)
    lat = rows[:, 0]
    lon = rows[:, 1]
    alt = rows[:, 2]
    roll = rows[:, 3]
    pitch = rows[:, 4]
    yaw = rows[:, 5]          # CCW from East (0 = East, +pi/2 = North — ENU!)
    vn = rows[:, 6]
    ve = rows[:, 7]
    vf = rows[:, 8]
    wz = rows[:, 19]          # Upward angular velocity (+wz = CCW = LEFT turn!)

    speed_ne = np.hypot(vn, ve)
    total_dist_m = float(np.sum(haversine_steps_m(lat, lon)))

    # Strict OxTS coordinate sign & consistency verification
    dyaw_dt = np.diff(np.unwrap(yaw)) / np.diff(ts_oxts)
    wz_mid = 0.5 * (wz[:-1] + wz[1:])
    corr_yaw_wz = float(np.corrcoef(dyaw_dt, wz_mid)[0, 1])
    mae_yaw_wz = float(np.mean(np.abs(dyaw_dt - wz_mid)))
    moving = speed_ne > 2.0
    if moving.sum() > 10:
        v_enu = np.arctan2(vn[moving], ve[moving])
        yaw_vel_err_deg = float(np.degrees(np.median(np.abs(wrap_pi(yaw[moving] - v_enu)))))
        spd_diff = float(np.mean(np.abs(speed_ne[moving] - np.abs(vf[moving]))))
    else:
        yaw_vel_err_deg = 0.0
        spd_diff = 0.0

    verified = (corr_yaw_wz > 0.98) and (mae_yaw_wz < 0.05) and (yaw_vel_err_deg < 5.0)
    if not verified:
        raise RuntimeError(
            f"KITTI OxTS verification failed for {drive_id}: "
            f"corr={corr_yaw_wz:.4f}, mae={mae_yaw_wz:.4f}, yaw_vel_err={yaw_vel_err_deg:.2f} deg"
        )

    turn_stats = count_turns_and_yaw_stats(ts_img, yaw, speed_ne)
    bbox = [
        round(float(np.min(lat)), 6),
        round(float(np.min(lon)), 6),
        round(float(np.max(lat)), 6),
        round(float(np.max(lon)), 6),
    ]

    gt = {
        "drive_id": drive_id,
        "region": "Karlsruhe, Germany",
        "country": "germany",
        "continent": "Europe",
        "driving_side": "RHT",
        "source": "KITTI Raw",
        "license": "CC BY-NC-SA 3.0",
        "description": spec["description"],
        "has_gt": True,
        "gt_sensors": ["oxts_gps_imu_10hz"],
        "hfov_deg": round(hfov_deg, 3),
        "fps": round(fps, 4),
        "duration_sec": round(duration_sec, 3),
        "total_dist_m": round(total_dist_m, 2),
        "bbox": bbox,  # [south, west, north, east]
        "start_latlon": [round(float(lat[0]), 7), round(float(lon[0]), 7)],
        "end_latlon": [round(float(lat[-1]), 7), round(float(lon[-1]), 7)],
        "timestamps": round_list(ts_img, 4),
        "lat": round_list(lat, 7),
        "lon": round_list(lon, 7),
        "alt": round_list(alt, 3),
        "speed_m_s": round_list(speed_ne, 4),
        "speed_vf_m_s": round_list(vf, 4),
        "yaw_rad": round_list(yaw, 5),
        "yaw_rate_rad_s": round_list(wz, 5),
        "pitch_rad": round_list(pitch, 5),
        "roll_rad": round_list(roll, 5),
        "gt_verification": {
            "corr_dyaw_dt_vs_wz": round(corr_yaw_wz, 5),
            "mae_dyaw_dt_vs_wz_rad_s": round(mae_yaw_wz, 5),
            "median_yaw_vs_vel_deg": round(yaw_vel_err_deg, 3),
            "mean_speed_vnve_vs_vf_m_s": round(spd_diff, 4),
            "max_img_oxts_ts_diff_s": round(float(np.max(np.abs(ts_img - ts_oxts))), 4),
            "verified": verified,
            **turn_stats,
        },
    }
    gt_path.write_text(json.dumps(gt, separators=(",", ":")))
    print(
        f"  [OK] {drive_id}: {duration_sec:.1f}s, {total_dist_m:.0f}m, "
        f"{turn_stats['turn_count']} turns ({turn_stats['total_abs_yaw_deg']:.0f} deg abs), "
        f"mp4={vid_info['file_size_mb']} MB, corr(dyaw/dt,wz)={corr_yaw_wz:.5f}"
    )
    return _build_manifest_entry(gt, mp4_path, gt_path, vid_info)


# ---------------------------------------------------------------------------
# 2. comma2k19 Fetcher (California, USA — North America, RHT, MIT)
# ---------------------------------------------------------------------------

def fetch_comma2k19_drive(spec: dict[str, Any], force: bool) -> dict[str, Any]:
    drive_id = spec["drive_id"]
    mp4_path = DATA_DIR / f"{drive_id}.mp4"
    gt_path = DATA_DIR / f"{drive_id}_gt.json"

    if not force and mp4_path.exists() and gt_path.exists():
        print(f"[comma2k19] Skipping {drive_id} (already exists)")
        gt = json.loads(gt_path.read_text())
        vid_info = probe_video_info(mp4_path)
        return _build_manifest_entry(gt, mp4_path, gt_path, vid_info)

    route = spec["route"]
    segments: list[int] = spec["segments"]
    print(f"[comma2k19] Opening RemoteZip for {drive_id} ({route} segs {segments}) ...")

    pos_list, ori_list, vel_list, t_list = [], [], [], []
    gyro_t_list, gyro_v_list = [], []

    with RemoteZip(COMMA2K19_CHUNK1_URL) as rz:
        with tempfile.TemporaryDirectory(prefix=f"comma_{drive_id}_") as tmp_str:
            tmp_dir = Path(tmp_str)
            combined_hevc = tmp_dir / "combined.hevc"
            with combined_hevc.open("wb") as f_out:
                for seg in segments:
                    s_pfx = f"{route}/{seg}"
                    print(f"  Reading segment {s_pfx} (video.hevc + global_pose + IMU) ...")
                    pos_list.append(np.load(io.BytesIO(rz.read(f"{s_pfx}/global_pose/frame_positions"))))
                    ori_list.append(np.load(io.BytesIO(rz.read(f"{s_pfx}/global_pose/frame_orientations"))))
                    vel_list.append(np.load(io.BytesIO(rz.read(f"{s_pfx}/global_pose/frame_velocities"))))
                    t_list.append(np.load(io.BytesIO(rz.read(f"{s_pfx}/global_pose/frame_times"))))
                    gyro_t_list.append(np.load(io.BytesIO(rz.read(f"{s_pfx}/processed_log/IMU/gyro/t"))))
                    gyro_v_list.append(np.load(io.BytesIO(rz.read(f"{s_pfx}/processed_log/IMU/gyro/value"))))
                    f_out.write(rz.read(f"{s_pfx}/video.hevc"))

            # Verify segment continuity (exact 20 Hz step = 0.05s)
            for a, b in zip(t_list, t_list[1:]):
                gap = float(b[0] - a[-1])
                if not (0.02 <= gap <= 0.10):
                    raise RuntimeError(f"Non-continuous comma2k19 segment gap: {gap:.4f}s")

            t_raw = np.concatenate(t_list)
            ts = t_raw - t_raw[0]
            n_frames = len(ts)
            duration_sec = float(ts[-1])
            fps = (n_frames - 1) / duration_sec

            print(f"  Encoding {mp4_path.name} (640px H.264 CRF 20 @ {fps:.3f} fps) ...")
            tmp_mp4 = DATA_DIR / f".{drive_id}.tmp.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                f"{fps:.6f}",
                "-f",
                "hevc",
                "-i",
                str(combined_hevc),
                "-vf",
                "scale=640:-2",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(tmp_mp4),
            ]
            subprocess.run(cmd, check=True)
            tmp_mp4.replace(mp4_path)

    vid_info = probe_video_info(mp4_path)
    if vid_info["nb_frames"] != n_frames:
        raise RuntimeError(f"Frame count mismatch for {drive_id}: mp4={vid_info['nb_frames']} vs gt={n_frames}")

    pos = np.concatenate(pos_list, axis=0)
    ori = np.concatenate(ori_list, axis=0)  # scalar-first [w, x, y, z], device(FRD) -> ECEF
    vel = np.concatenate(vel_list, axis=0)
    gyro_t = np.concatenate(gyro_t_list, axis=0)
    gyro_v = np.concatenate(gyro_v_list, axis=0)
    # Sort & deduplicate gyro timestamps across segment boundary
    g_order = np.argsort(gyro_t)
    gyro_t = gyro_t[g_order]
    gyro_v = gyro_v[g_order]

    lat, lon, alt = ecef_to_lla(pos)
    r_ecef_to_enu = ecef_to_enu_matrix(float(lat[0]), float(lon[0]))
    v_enu = (r_ecef_to_enu @ vel.T).T
    ve = v_enu[:, 0]
    vn = v_enu[:, 1]
    speed_ne = np.hypot(ve, vn)

    # Convert device orientation (X=fwd, Y=right, Z=down) -> ENU
    q_xyzw = np.column_stack([ori[:, 1], ori[:, 2], ori[:, 3], ori[:, 0]])
    r_dev_to_ecef = Rotation.from_quat(q_xyzw).as_matrix()
    r_dev_to_enu = np.einsum("ij,njk->nik", r_ecef_to_enu, r_dev_to_ecef)
    fwd_enu = r_dev_to_enu[:, :, 0]
    right_enu = r_dev_to_enu[:, :, 1]
    down_enu = r_dev_to_enu[:, :, 2]

    yaw = np.arctan2(fwd_enu[:, 1], fwd_enu[:, 0])  # ENU: 0=East, +pi/2=North
    pitch = np.arcsin(np.clip(fwd_enu[:, 2], -1.0, 1.0))
    roll = np.arctan2(-right_enu[:, 2], -down_enu[:, 2])
    vf = np.sum(v_enu * fwd_enu, axis=1)

    # Device +Z points DOWN, so upward angular velocity wz = -gyro_z (+wz = CCW = LEFT turn!)
    wz = -np.interp(t_raw, gyro_t, gyro_v[:, 2])

    total_dist_m = float(np.sum(haversine_steps_m(lat, lon)))

    # Verification: d(unwrap(yaw))/dt vs wz & yaw vs velocity heading
    dyaw_dt = np.diff(np.unwrap(yaw)) / np.diff(ts)
    wz_mid = 0.5 * (wz[:-1] + wz[1:])
    corr_yaw_wz = float(np.corrcoef(dyaw_dt, wz_mid)[0, 1])
    mae_yaw_wz = float(np.mean(np.abs(dyaw_dt - wz_mid)))
    moving = speed_ne > 2.0
    if moving.sum() > 20:
        v_hdg = np.arctan2(vn[moving], ve[moving])
        yaw_vel_err_deg = float(np.degrees(np.median(np.abs(wrap_pi(yaw[moving] - v_hdg)))))
        spd_diff = float(np.mean(np.abs(speed_ne[moving] - np.abs(vf[moving]))))
    else:
        yaw_vel_err_deg = 0.0
        spd_diff = 0.0

    verified = (corr_yaw_wz > 0.98) and (mae_yaw_wz < 0.05) and (yaw_vel_err_deg < 5.0)
    if not verified:
        raise RuntimeError(
            f"comma2k19 verification failed for {drive_id}: "
            f"corr={corr_yaw_wz:.4f}, mae={mae_yaw_wz:.4f}, yaw_vel_err={yaw_vel_err_deg:.2f} deg"
        )

    turn_stats = count_turns_and_yaw_stats(ts, yaw, speed_ne)
    bbox = [
        round(float(np.min(lat)), 6),
        round(float(np.min(lon)), 6),
        round(float(np.max(lat)), 6),
        round(float(np.max(lon)), 6),
    ]

    gt = {
        "drive_id": drive_id,
        "region": spec["region"],
        "country": "usa",
        "continent": "North America",
        "driving_side": "RHT",
        "source": "comma2k19",
        "license": "MIT",
        "description": spec["description"],
        "has_gt": True,
        "gt_sensors": ["gps_imu_20hz"],
        "hfov_deg": round(COMMA2K19_HFOV_DEG, 3),
        "fps": round(fps, 4),
        "duration_sec": round(duration_sec, 3),
        "total_dist_m": round(total_dist_m, 2),
        "bbox": bbox,
        "start_latlon": [round(float(lat[0]), 7), round(float(lon[0]), 7)],
        "end_latlon": [round(float(lat[-1]), 7), round(float(lon[-1]), 7)],
        "timestamps": round_list(ts, 4),
        "lat": round_list(lat, 7),
        "lon": round_list(lon, 7),
        "alt": round_list(alt, 3),
        "speed_m_s": round_list(speed_ne, 4),
        "speed_vf_m_s": round_list(vf, 4),
        "yaw_rad": round_list(yaw, 5),
        "yaw_rate_rad_s": round_list(wz, 5),
        "pitch_rad": round_list(pitch, 5),
        "roll_rad": round_list(roll, 5),
        "gt_verification": {
            "corr_dyaw_dt_vs_wz": round(corr_yaw_wz, 5),
            "mae_dyaw_dt_vs_wz_rad_s": round(mae_yaw_wz, 5),
            "median_yaw_vs_vel_deg": round(yaw_vel_err_deg, 3),
            "mean_speed_vnve_vs_vf_m_s": round(spd_diff, 4),
            "verified": verified,
            **turn_stats,
        },
    }
    gt_path.write_text(json.dumps(gt, separators=(",", ":")))
    print(
        f"  [OK] {drive_id}: {duration_sec:.1f}s, {total_dist_m:.0f}m, "
        f"{turn_stats['turn_count']} turns ({turn_stats['total_abs_yaw_deg']:.0f} deg abs), "
        f"mp4={vid_info['file_size_mb']} MB, corr(dyaw/dt,wz)={corr_yaw_wz:.5f}"
    )
    return _build_manifest_entry(gt, mp4_path, gt_path, vid_info)


# ---------------------------------------------------------------------------
# 3. UK-Road-DashCam Fetcher (Cheshire, UK — Europe, LHT, MIT, 10 Hz NMEA GPS)
# ---------------------------------------------------------------------------

_RMC_RE = re.compile(
    r"\$GPRMC,([^,\r\n]+),([AV]),(\d+\.\d+),([NS]),(\d+\.\d+),([EW]),([^,]*),([^,]*),"
)
_GGA_RE = re.compile(
    r"\$GPGGA,([^,\r\n]+),(\d+\.\d+),([NS]),(\d+\.\d+),([EW]),(\d),(\d+),([^,]*),([^,]*),M,"
)


def _nmea_to_deg(val: str, hemi: str, is_lon: bool) -> float:
    deg_digits = 3 if is_lon else 2
    d = int(val[:deg_digits]) + float(val[deg_digits:]) / 60.0
    if hemi in ("S", "W"):
        d = -d
    return d


def parse_uk_mp4_nmea_track(mp4_path: Path) -> dict[str, np.ndarray]:
    """Extract exact 10 Hz NMEA ($GPRMC + $GPGGA) packets synced to video pts_time."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "s:0",
        "-show_packets",
        "-show_data",
        str(mp4_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

    pts_list: list[float] = []
    lat_list: list[float] = []
    lon_list: list[float] = []
    alt_list: list[float] = []
    spd_list: list[float] = []
    cog_list: list[float] = []

    cur_pts: float | None = None
    hex_chunks: list[str] = []

    def flush_packet() -> None:
        nonlocal cur_pts, hex_chunks
        if cur_pts is None or not hex_chunks:
            cur_pts = None
            hex_chunks = []
            return
        raw_bytes = bytes.fromhex("".join(hex_chunks))
        text = raw_bytes.decode("latin1", errors="ignore")
        m_rmc = _RMC_RE.search(text)
        if m_rmc and m_rmc.group(2) == "A":
            lat = _nmea_to_deg(m_rmc.group(3), m_rmc.group(4), is_lon=False)
            lon = _nmea_to_deg(m_rmc.group(5), m_rmc.group(6), is_lon=True)
            spd_kn = float(m_rmc.group(7)) if m_rmc.group(7) else 0.0
            cog_deg = float(m_rmc.group(8)) if m_rmc.group(8) else float("nan")
            m_gga = _GGA_RE.search(text)
            alt_m = float(m_gga.group(9)) if (m_gga and m_gga.group(9)) else 0.0

            pts_list.append(cur_pts)
            lat_list.append(lat)
            lon_list.append(lon)
            alt_list.append(alt_m)
            spd_list.append(spd_kn * 0.514444444)
            cog_list.append(cog_deg)
        cur_pts = None
        hex_chunks = []

    for line in proc.stdout.splitlines():
        if line == "[PACKET]":
            flush_packet()
        elif line == "[/PACKET]":
            flush_packet()
        elif line.startswith("pts_time="):
            try:
                cur_pts = float(line.split("=", 1)[1])
            except ValueError:
                cur_pts = None
        elif len(line) > 50 and line[8] == ":":
            hex_chunks.append(line[10:49].replace(" ", ""))
    flush_packet()

    if len(pts_list) < 100:
        raise RuntimeError(f"Too few valid NMEA GPS packets ({len(pts_list)}) in {mp4_path}")

    pts = np.asarray(pts_list, dtype=np.float64)
    # Enforce strictly increasing timestamps
    keep = np.concatenate([[True], np.diff(pts) > 1e-4])
    return {
        "timestamps": pts[keep],
        "lat": np.asarray(lat_list, dtype=np.float64)[keep],
        "lon": np.asarray(lon_list, dtype=np.float64)[keep],
        "alt": np.asarray(alt_list, dtype=np.float64)[keep],
        "speed_m_s": np.asarray(spd_list, dtype=np.float64)[keep],
        "cog_deg": np.asarray(cog_list, dtype=np.float64)[keep],
    }


def fetch_uk_dashcam_drive(spec: dict[str, str], force: bool) -> dict[str, Any]:
    drive_id = spec["drive_id"]
    mp4_path = DATA_DIR / f"{drive_id}.mp4"
    gt_path = DATA_DIR / f"{drive_id}_gt.json"

    if not force and mp4_path.exists() and gt_path.exists():
        print(f"[UK-LHT] Skipping {drive_id} (already exists)")
        gt = json.loads(gt_path.read_text())
        vid_info = probe_video_info(mp4_path)
        return _build_manifest_entry(gt, mp4_path, gt_path, vid_info)

    url = f"{UK_DASHCAM_BASE}/{spec['filename']}"
    print(f"[UK-LHT] Downloading raw 4K MP4 {spec['filename']} to temp dir (deleted immediately after transcode) ...")

    with tempfile.TemporaryDirectory(prefix=f"uk_{drive_id}_") as tmp_str:
        raw_mp4 = Path(tmp_str) / spec["filename"]
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with raw_mp4.open("wb") as f:
                for chunk in r.iter_content(chunk_size=4 << 20):
                    if chunk:
                        f.write(chunk)

        print(f"  Parsing embedded 10 Hz NMEA GPS stream ...")
        gps = parse_uk_mp4_nmea_track(raw_mp4)

        print(f"  Transcoding {mp4_path.name} (640px H.264 CRF 20, stripping audio/binary track) ...")
        tmp_mp4 = DATA_DIR / f".{drive_id}.tmp.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(raw_mp4),
            "-map",
            "0:v:0",
            "-vf",
            "scale=640:-2",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            "-sn",
            str(tmp_mp4),
        ]
        subprocess.run(cmd, check=True)
        tmp_mp4.replace(mp4_path)
        # raw_mp4 (~1.1 GB) is deleted immediately upon leaving TemporaryDirectory!

    vid_info = probe_video_info(mp4_path)
    ts = gps["timestamps"]
    lat = gps["lat"]
    lon = gps["lon"]
    alt = gps["alt"]
    speed = gps["speed_m_s"]
    cog_deg = gps["cog_deg"]

    # Convert NMEA course-over-ground (CW from North) -> ENU yaw (CCW from East, [-pi, pi])
    # Fill stationary/NaN course values by holding last valid moving heading
    yaw = wrap_pi(np.pi * 0.5 - np.radians(cog_deg))
    valid_hdg = np.isfinite(yaw) & (speed > 0.8)
    if np.any(valid_hdg):
        first_valid = int(np.argmax(valid_hdg))
        yaw[:first_valid] = yaw[first_valid]
        for i in range(first_valid + 1, len(yaw)):
            if not valid_hdg[i]:
                yaw[i] = yaw[i - 1]
    else:
        raise RuntimeError(f"No valid moving GPS headings in {drive_id}")

    # Compute smooth ENU yaw_rate_rad_s (+CCW = LEFT turn) from 10 Hz unwrapped yaw
    yaw_u = np.unwrap(yaw)
    yaw_smooth = savgol_filter(yaw_u, window_length=11, polyorder=2)
    yaw_rate = np.gradient(yaw_smooth, ts)

    # Verify ENU yaw matches GPS displacement atan2(dN, dE) and speed matches ds/dt
    step_m = haversine_steps_m(lat, lon)
    total_dist_m = float(np.sum(step_m))
    dt = np.diff(ts)
    spd_from_pos = step_m / np.maximum(dt, 1e-3)
    d_east = np.diff(lon) * np.cos(np.radians(0.5 * (lat[:-1] + lat[1:]))) * 111320.0
    d_north = np.diff(lat) * 110540.0
    disp_hdg = np.arctan2(d_north, d_east)
    moving_step = (speed[:-1] > 2.5) & (step_m > 0.25)
    yaw_disp_err_deg = float(np.degrees(np.median(np.abs(wrap_pi(yaw[:-1][moving_step] - disp_hdg[moving_step])))))
    spd_mae = float(np.mean(np.abs(speed[:-1][moving_step] - spd_from_pos[moving_step])))

    dyaw_dt_raw = np.diff(yaw_u) / dt
    wz_mid = 0.5 * (yaw_rate[:-1] + yaw_rate[1:])
    corr_yaw_wz = float(np.corrcoef(dyaw_dt_raw, wz_mid)[0, 1])

    verified = (yaw_disp_err_deg < 6.0) and (spd_mae < 1.5)
    if not verified:
        raise RuntimeError(
            f"UK NMEA GPS verification failed for {drive_id}: "
            f"yaw_disp_err={yaw_disp_err_deg:.2f} deg, spd_mae={spd_mae:.2f} m/s"
        )

    turn_stats = count_turns_and_yaw_stats(ts, yaw, speed)
    bbox = [
        round(float(np.min(lat)), 6),
        round(float(np.min(lon)), 6),
        round(float(np.max(lat)), 6),
        round(float(np.max(lon)), 6),
    ]

    gt = {
        "drive_id": drive_id,
        "region": spec["region"],
        "country": "united_kingdom",
        "continent": "Europe",
        "driving_side": "LHT",
        "source": "UK-Road-DashCam (aap9002/UK-Road-DashCam)",
        "license": "MIT",
        "description": spec["description"],
        "has_gt": True,
        "gt_sensors": ["gps_10hz_nmea"],
        "hfov_deg": None,
        "hfov_deg_approx": 115.0,
        "fps": round(vid_info["fps"], 4),
        "gt_rate_hz": round((len(ts) - 1) / (ts[-1] - ts[0]), 3),
        "duration_sec": round(vid_info["duration_sec"], 3),
        "total_dist_m": round(total_dist_m, 2),
        "bbox": bbox,
        "start_latlon": [round(float(lat[0]), 7), round(float(lon[0]), 7)],
        "end_latlon": [round(float(lat[-1]), 7), round(float(lon[-1]), 7)],
        "timestamps": round_list(ts, 4),
        "lat": round_list(lat, 7),
        "lon": round_list(lon, 7),
        "alt": round_list(alt, 2),
        "speed_m_s": round_list(speed, 4),
        "speed_vf_m_s": round_list(speed, 4),
        "yaw_rad": round_list(yaw, 5),
        "yaw_rate_rad_s": round_list(yaw_rate, 5),
        "pitch_rad": None,
        "roll_rad": None,
        "gt_verification": {
            "corr_dyaw_dt_vs_wz": round(corr_yaw_wz, 5),
            "median_yaw_vs_gps_disp_deg": round(yaw_disp_err_deg, 3),
            "mean_speed_rmc_vs_gps_disp_m_s": round(spd_mae, 4),
            "n_gps_samples": int(len(ts)),
            "gps_time_span_sec": round(float(ts[-1] - ts[0]), 3),
            "verified": verified,
            **turn_stats,
        },
    }
    gt_path.write_text(json.dumps(gt, separators=(",", ":")))
    print(
        f"  [OK] {drive_id}: {vid_info['duration_sec']:.1f}s, {total_dist_m:.0f}m, "
        f"{turn_stats['turn_count']} turns ({turn_stats['total_abs_yaw_deg']:.0f} deg abs), "
        f"mp4={vid_info['file_size_mb']} MB, yaw_vs_disp={yaw_disp_err_deg:.2f} deg, spd_mae={spd_mae:.2f} m/s"
    )
    return _build_manifest_entry(gt, mp4_path, gt_path, vid_info)


# ---------------------------------------------------------------------------
# 4. Optional Creative Commons Dashcam via yt-dlp (NEVER bypasses bot gates)
# ---------------------------------------------------------------------------

def fetch_cc_dashcam_clip(spec: dict[str, Any], force: bool) -> dict[str, Any] | None:
    drive_id = spec["drive_id"]
    mp4_path = DATA_DIR / f"{drive_id}.mp4"

    if not force and mp4_path.exists():
        print(f"[CC-Video] Skipping {drive_id} (already exists)")
        vid_info = probe_video_info(mp4_path)
        return _build_non_gt_manifest_entry(spec, mp4_path, vid_info)

    if not Path(YTDLP_BIN).exists():
        print(f"[CC-Video] yt-dlp not found at {YTDLP_BIN}; skipping {drive_id}")
        return None

    print(f"[CC-Video] Checking clean unauthenticated access for {drive_id} ({spec['url']}) ...")
    # Verify license is Creative Commons and stream URL resolves cleanly with NO auth/bypass
    p_meta = subprocess.run(
        [YTDLP_BIN, "--simulate", "--no-warnings", "--print", "%(license)s", spec["url"]],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p_meta.returncode != 0 or "Sign in to confirm" in p_meta.stderr or "bot" in p_meta.stderr.lower():
        print(f"  [SKIP] YouTube blocked or unavailable without auth; skipping cleanly (no bypass).")
        return None
    lic = p_meta.stdout.strip()
    if "Creative Commons" not in lic:
        print(f"  [SKIP] Video license is '{lic}', not Creative Commons; skipping.")
        return None

    p_url = subprocess.run(
        [
            YTDLP_BIN,
            "--no-warnings",
            "-f",
            "bestvideo[height<=720][ext=mp4]/best[height<=720][ext=mp4]/best[height<=720]",
            "--get-url",
            spec["url"],
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p_url.returncode != 0 or not p_url.stdout.strip():
        print(f"  [SKIP] Could not resolve direct stream URL cleanly; skipping.")
        return None

    stream_url = p_url.stdout.strip().splitlines()[0]
    print(f"  Streaming {spec['duration_sec']}s daytime slice -> {mp4_path.name} (640px H.264 CRF 20) ...")
    tmp_mp4 = DATA_DIR / f".{drive_id}.tmp.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        str(spec["start_sec"]),
        "-t",
        str(spec["duration_sec"]),
        "-i",
        stream_url,
        "-vf",
        "scale=640:-2",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(tmp_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not tmp_mp4.exists() or tmp_mp4.stat().st_size < 100_000:
        if tmp_mp4.exists():
            tmp_mp4.unlink()
        print(f"  [SKIP] Clean stream slice failed ({res.stderr.strip()[:160]}); skipping.")
        return None
    tmp_mp4.replace(mp4_path)

    vid_info = probe_video_info(mp4_path)
    print(f"  [OK] {drive_id}: {vid_info['duration_sec']:.1f}s, mp4={vid_info['file_size_mb']} MB (CC-BY, no GT)")
    return _build_non_gt_manifest_entry(spec, mp4_path, vid_info)


# ---------------------------------------------------------------------------
# Manifest builders
# ---------------------------------------------------------------------------

def _build_manifest_entry(
    gt: dict[str, Any], mp4_path: Path, gt_path: Path, vid_info: dict[str, Any]
) -> dict[str, Any]:
    gt_size = gt_path.stat().st_size
    ver = gt.get("gt_verification", {})
    return {
        "drive_id": gt["drive_id"],
        "video_file": mp4_path.name,
        "gt_file": gt_path.name,
        "has_gt": True,
        "gt_sensors": gt.get("gt_sensors", []),
        "source": gt["source"],
        "license": gt["license"],
        "region": gt["region"],
        "country": gt["country"],
        "continent": gt["continent"],
        "driving_side": gt["driving_side"],
        "description": gt.get("description", ""),
        "hfov_deg": gt.get("hfov_deg"),
        "hfov_deg_approx": gt.get("hfov_deg_approx"),
        "resolution": [vid_info["width"], vid_info["height"]],
        "fps": round(vid_info["fps"], 3),
        "nb_frames": vid_info["nb_frames"],
        "duration_sec": round(gt["duration_sec"], 2),
        "total_dist_m": round(gt["total_dist_m"], 1),
        "turn_count": ver.get("turn_count", 0),
        "total_abs_yaw_deg": ver.get("total_abs_yaw_deg", 0.0),
        "net_yaw_deg": ver.get("net_yaw_deg", 0.0),
        "bbox": gt["bbox"],
        "start_latlon": gt["start_latlon"],
        "end_latlon": gt["end_latlon"],
        "gt_verified": bool(ver.get("verified", False)),
        "gt_verification": ver,
        "video_size_bytes": vid_info["file_size_bytes"],
        "gt_size_bytes": gt_size,
        "total_size_mb": round((vid_info["file_size_bytes"] + gt_size) / (1024 * 1024), 2),
    }


def _build_non_gt_manifest_entry(
    spec: dict[str, Any], mp4_path: Path, vid_info: dict[str, Any]
) -> dict[str, Any]:
    return {
        "drive_id": spec["drive_id"],
        "video_file": mp4_path.name,
        "gt_file": None,
        "has_gt": False,
        "gt_sensors": [],
        "source": "YouTube Creative Commons",
        "source_url": spec["url"],
        "license": spec["license"],
        "region": spec["region"],
        "country": spec["country"],
        "continent": spec["continent"],
        "driving_side": spec["driving_side"],
        "description": spec["description"],
        "hfov_deg": None,
        "hfov_deg_approx": 100.0,
        "resolution": [vid_info["width"], vid_info["height"]],
        "fps": round(vid_info["fps"], 3),
        "nb_frames": vid_info["nb_frames"],
        "duration_sec": round(vid_info["duration_sec"], 2),
        "total_dist_m": None,
        "turn_count": None,
        "total_abs_yaw_deg": None,
        "net_yaw_deg": None,
        "bbox": None,
        "start_latlon": None,
        "end_latlon": None,
        "gt_verified": False,
        "gt_verification": None,
        "video_size_bytes": vid_info["file_size_bytes"],
        "gt_size_bytes": 0,
        "total_size_mb": vid_info["file_size_mb"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch DRIFT-BENCH real-world driving dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing clips.")
    parser.add_argument("--skip-yt", action="store_true", help="Skip optional YouTube CC-BY clips.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    # 1. KITTI Raw (Karlsruhe, Germany — Europe, RHT)
    calib_cache: dict[str, dict[str, float]] = {}
    for spec in KITTI_DRIVES:
        entries.append(fetch_kitti_drive(spec, calib_cache, force=args.force))

    # 2. comma2k19 (San Francisco & Daly City, CA, USA — North America, RHT)
    for spec in COMMA2K19_DRIVES:
        entries.append(fetch_comma2k19_drive(spec, force=args.force))

    # 3. UK-Road-DashCam (Cheshire, UK — Europe, LHT)
    for spec in UK_DASHCAM_DRIVES:
        entries.append(fetch_uk_dashcam_drive(spec, force=args.force))

    # 4. Tokyo CC-BY Dashcam (Tokyo, Japan — Asia, LHT)
    if not args.skip_yt:
        for spec in TOKYO_CC_CLIPS:
            entry = fetch_cc_dashcam_clip(spec, force=args.force)
            if entry is not None:
                entries.append(entry)

    total_bytes = sum(e["video_size_bytes"] + e["gt_size_bytes"] for e in entries)
    total_mb = round(total_bytes / (1024 * 1024), 2)
    gt_entries = [e for e in entries if e["has_gt"]]

    manifest = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_dir": str(DATA_DIR),
        "summary": {
            "total_clips": len(entries),
            "gt_clips": len(gt_entries),
            "non_gt_clips": len(entries) - len(gt_entries),
            "continents": sorted({e["continent"] for e in entries}),
            "countries": sorted({e["country"] for e in entries}),
            "driving_sides": sorted({e["driving_side"] for e in entries}),
            "total_duration_sec": round(sum(e["duration_sec"] for e in entries), 1),
            "total_gt_dist_m": round(sum(e["total_dist_m"] or 0.0 for e in gt_entries), 1),
            "total_size_mb": total_mb,
            "within_600mb_budget": total_mb < 600.0,
        },
        "clips": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")

    print("\n================ DRIFT-BENCH MANIFEST SUMMARY ================")
    print(f"Clips: {len(entries)} total ({len(gt_entries)} with verified GPS/IMU GT)")
    print(f"Continents: {', '.join(manifest['summary']['continents'])}")
    print(f"Countries:  {', '.join(manifest['summary']['countries'])}")
    print(f"Sides:      {', '.join(manifest['summary']['driving_sides'])}")
    print(f"Duration:   {manifest['summary']['total_duration_sec']:.1f} s")
    print(f"GT Dist:    {manifest['summary']['total_gt_dist_m']:.0f} m")
    print(f"Disk Size:  {total_mb:.2f} MB (budget < 600 MB: {manifest['summary']['within_600mb_budget']})")
    print(f"Manifest:   {MANIFEST_PATH}")
    print("==============================================================")
    if total_mb >= 600.0:
        print("ERROR: Disk usage exceeded 600 MB budget!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
