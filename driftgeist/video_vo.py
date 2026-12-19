"""Zero-CU monocular video motion extractor for DRIFTGEIST.

Extracts continuous vehicle motion ``(timestamps, speed_m_s, yaw_rate_rad_s)``
plus semantic road-structure cues (``is_roundabout``, ``is_tunnel``, ``is_stopped``)
from raw or heavily privacy-blurred dashcam / smartphone video using dense DIS
optical flow and Huber-IRLS pinhole motion decomposition.

Sign & Coordinate Convention (ENU / right-handed image coordinates):
  * Image coordinates: ``x`` increases right, ``y`` increases down.
  * Turning LEFT (CCW in ENU): static background pixels sweep RIGHT (``u > 0``)
    -> ``yaw_rate_rad_s > 0``.
  * Turning RIGHT (CW in ENU): static background pixels sweep LEFT (``u < 0``)
    -> ``yaw_rate_rad_s < 0``.
  * Moving FORWARD: radial outward expansion from focus of expansion near frame
    center (``u`` negative on left, positive on right; ``v > 0`` on lower road)
    -> ``speed_m_s >= 0``.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

FOV_PRESETS: dict[str, float] = {
    "auto": 82.0,
    "standard": 74.0,       # typical smartphone / narrow dashcam
    "wide_dashcam": 102.0,  # typical 100-110 deg dashcam
    "ultrawide": 122.0,     # GoPro / action cam
}

ANALYSIS_WIDTH = 480
FLOW_STRIDE = 8
IRLS_ITERS = 3


def _resolve_hfov_deg(fov_preset: str, hfov_deg: float | None) -> float:
    """Resolve effective horizontal FOV in degrees."""
    if hfov_deg is not None:
        return float(np.clip(float(hfov_deg), 25.0, 165.0))
    key = str(fov_preset or "auto").strip().lower()
    return float(FOV_PRESETS.get(key, FOV_PRESETS["auto"]))


def _resolve_blur_ksize(privacy_blur: bool, blur_ksize: int, width: int, height: int) -> int:
    """Return odd Gaussian kernel size >= 25 when privacy_blur is enabled, else 0."""
    if not privacy_blur:
        return 0
    k = max(25, int(blur_ksize))
    if k % 2 == 0:
        k += 1
    max_dim = max(3, min(width, height) - 1)
    if max_dim % 2 == 0:
        max_dim -= 1
    if k > max_dim and max_dim >= 3:
        k = max_dim
    return k


def _compute_analysis_size(orig_w: int, orig_h: int) -> tuple[int, int]:
    """Downscale width to ANALYSIS_WIDTH (preserving aspect ratio) with even dims."""
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid video dimensions: {orig_w}x{orig_h}")
    if orig_w > ANALYSIS_WIDTH:
        scale = ANALYSIS_WIDTH / float(orig_w)
        w = ANALYSIS_WIDTH
        h = int(round(orig_h * scale))
    else:
        w = int(orig_w)
        h = int(orig_h)
    # Ensure even dimensions >= 2 for yuv420p H.264 compatibility
    w = max(2, w - (w % 2))
    h = max(2, h - (h % 2))
    return w, h


class _PreviewWriter:
    """Streams processed BGR frames to a browser-playable H.264 MP4 via ffmpeg."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1.0, float(fps))
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self._failed = False
        self.used_ffmpeg = False

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{self.width}x{self.height}",
                "-r", f"{self.fps:.4f}",
                "-i", "-",
                "-an",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "25",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(self.output_path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self.used_ffmpeg = True
                return
            except OSError:
                self._proc = None

        # Graceful fallback if ffmpeg is unavailable
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))
        if writer.isOpened():
            self._cv_writer = writer
        else:
            self._failed = True

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._failed:
            return
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
            except BrokenPipeError:
                self._failed = True
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> str | None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                _, _ = self._proc.communicate(timeout=30.0)
                if self._proc.returncode != 0:
                    self._failed = True
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
                self._failed = True
            finally:
                self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

        if not self._failed and self.output_path.exists() and self.output_path.stat().st_size > 0:
            return str(self.output_path)
        return None


def _transcode_fallback_to_mp4(
    video_path: Path,
    temp_dir: Path,
    target_fps: float,
    max_duration_sec: float,
) -> Path:
    """Fallback transcoder via ffmpeg when cv2.VideoCapture cannot decode a codec."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"OpenCV could not open '{video_path}' and ffmpeg is not installed for fallback decoding."
        )
    out_mp4 = temp_dir / "transcoded_fallback.mp4"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-i", str(video_path),
        "-t", f"{max(1.0, float(max_duration_sec)):.3f}",
        "-vf", f"fps={max(1.0, float(target_fps)):.4f},scale='min({ANALYSIS_WIDTH},iw)':-2",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120.0, check=False)
    if proc.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        err = (proc.stderr or "").strip()
        raise RuntimeError(f"Failed to decode '{video_path}' with OpenCV and ffmpeg fallback: {err}")
    return out_mp4


def _decode_sampled_frames(
    video_path: Path,
    target_fps: float,
    max_duration_sec: float,
    privacy_blur: bool,
    blur_ksize: int,
    output_preview_path: Path | None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, int, int, int, str | None]:
    """Decode, downscale, optionally privacy-blur, and sample video frames.

    Returns:
        (gray_frames, timestamps, upper_luma, width, height, eff_blur_ksize, preview_path_str)
    """
    target_fps = max(1.0, float(target_fps))
    max_duration_sec = max(1.0, float(max_duration_sec))

    def _try_decode(src: Path) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, int, int, int, str | None] | None:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            cap.release()
            return None

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(src_fps) or src_fps <= 0.1 or src_fps > 500.0:
            src_fps = 30.0
        total_frames_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        dt_target = 1.0 / target_fps
        eff_out_fps = min(target_fps, src_fps)

        gray_frames: list[np.ndarray] = []
        timestamps: list[float] = []
        upper_luma: list[float] = []

        width = 0
        height = 0
        eff_ksize = 0
        preview_writer: _PreviewWriter | None = None
        preview_written_path: str | None = None

        frame_idx = 0
        t0_pos: float | None = None
        last_valid_pos = -1.0
        next_sample_t = 0.0
        half_src_dt = 0.5 / src_fps

        try:
            while True:
                if not cap.grab():
                    break

                # Estimate frame timestamp cleanly, preferring valid monotonic POS_MSEC
                t_nom = frame_idx / src_fps
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if math.isfinite(pos_ms) and pos_ms >= 0.0:
                    pos_s = pos_ms * 1e-3
                    if frame_idx == 0:
                        t0_pos = pos_s
                        t_curr = 0.0
                        last_valid_pos = 0.0
                    elif t0_pos is not None:
                        rel_pos = pos_s - t0_pos
                        if rel_pos > last_valid_pos + 1e-4 and (rel_pos - last_valid_pos) < 2.0:
                            t_curr = rel_pos
                            last_valid_pos = rel_pos
                        else:
                            t_curr = t_nom
                    else:
                        t_curr = t_nom
                else:
                    t_curr = t_nom

                if t_curr > max_duration_sec + 1e-6:
                    break

                is_last_frame = total_frames_prop > 0 and frame_idx == total_frames_prop - 1
                should_sample = (
                    frame_idx == 0
                    or (t_curr + half_src_dt >= next_sample_t)
                    or (is_last_frame and (len(timestamps) == 0 or (t_curr - timestamps[-1]) >= 0.3 * dt_target))
                )

                if should_sample:
                    ok, frame = cap.retrieve()
                    if not ok or frame is None or frame.size == 0:
                        frame_idx += 1
                        continue

                    if width == 0:
                        orig_h, orig_w = frame.shape[:2]
                        width, height = _compute_analysis_size(orig_w, orig_h)
                        eff_ksize = _resolve_blur_ksize(privacy_blur, blur_ksize, width, height)
                        if output_preview_path is not None:
                            preview_writer = _PreviewWriter(output_preview_path, width, height, eff_out_fps)

                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

                    if privacy_blur and eff_ksize >= 3:
                        frame = cv2.GaussianBlur(frame, (eff_ksize, eff_ksize), 0)

                    if preview_writer is not None:
                        preview_writer.write(frame)

                    if frame.ndim == 3:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    else:
                        gray = frame

                    # Enforce strictly increasing timestamps starting at 0.0
                    if timestamps and t_curr <= timestamps[-1] + 1e-5:
                        t_curr = timestamps[-1] + (1.0 / src_fps)

                    gray_frames.append(gray)
                    timestamps.append(float(t_curr))
                    upper_luma.append(float(np.mean(gray[: max(1, height // 2), :])))

                    if frame_idx == 0:
                        next_sample_t = dt_target
                    else:
                        while next_sample_t <= t_curr + half_src_dt:
                            next_sample_t += dt_target

                frame_idx += 1
        finally:
            cap.release()
            if preview_writer is not None:
                preview_written_path = preview_writer.close()

        if len(gray_frames) < 2:
            return None

        ts_arr = np.asarray(timestamps, dtype=np.float64)
        ts_arr = ts_arr - ts_arr[0]
        luma_arr = np.asarray(upper_luma, dtype=np.float64)
        return gray_frames, ts_arr, luma_arr, width, height, eff_ksize, preview_written_path

    decoded = _try_decode(video_path)
    if decoded is not None:
        return decoded

    # Fallback: transcode exotic codec via ffmpeg into a clean temporary MP4
    with tempfile.TemporaryDirectory(prefix="driftgeist_vo_") as tmp_dir:
        fallback_mp4 = _transcode_fallback_to_mp4(
            video_path=video_path,
            temp_dir=Path(tmp_dir),
            target_fps=target_fps,
            max_duration_sec=max_duration_sec,
        )
        decoded = _try_decode(fallback_mp4)
        if decoded is None:
            raise ValueError(f"Video '{video_path}' has fewer than 2 readable frames.")
        return decoded


def _solve_horizontal_huber_irls(
    u_samples: np.ndarray,
    a0: np.ndarray,
    a1: np.ndarray,
    fx: float,
    n_iters: int = IRLS_ITERS,
) -> tuple[float, float]:
    """Solve ``u / fx = (1 + xn^2) * dtheta + exp_rate * xn`` via Huber IRLS."""
    b = u_samples / fx
    w = np.ones_like(b)
    dtheta = 0.0
    exp_rate = 0.0

    for it in range(n_iters + 1):
        wa0 = w * a0
        wa1 = w * a1
        s00 = float(np.dot(wa0, a0)) + 1e-9
        s01 = float(np.dot(wa0, a1))
        s11 = float(np.dot(wa1, a1)) + 1e-9
        r0 = float(np.dot(wa0, b))
        r1 = float(np.dot(wa1, b))
        det = s00 * s11 - s01 * s01
        if abs(det) < 1e-12:
            return 0.0, 0.0
        dtheta = (s11 * r0 - s01 * r1) / det
        exp_rate = (s00 * r1 - s01 * r0) / det

        if it < n_iters:
            abs_res = np.abs(b - (a0 * dtheta + a1 * exp_rate))
            sigma = max(1.4826 * float(np.median(abs_res)), 0.004)
            delta = 1.345 * sigma
            w = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-12))

    return dtheta, exp_rate


def _solve_vertical_road_huber_irls(
    v_road: np.ndarray,
    xn_road: np.ndarray,
    yn_road: np.ndarray,
    dtheta: float,
    fy: float,
    n_iters: int = IRLS_ITERS,
) -> float:
    """Solve ``(v - fy*xn*yn*dtheta) / fy = exp_y * yn`` on road strip via Huber IRLS."""
    v_corr = v_road - (fy * xn_road * yn_road * dtheta)
    by = v_corr / fy
    w = np.ones_like(by)
    exp_y = 0.0

    for it in range(n_iters + 1):
        wy = w * yn_road
        denom = float(np.dot(wy, yn_road)) + 1e-9
        exp_y = float(np.dot(wy, by)) / denom

        if it < n_iters:
            abs_res = np.abs(by - exp_y * yn_road)
            sigma = max(1.4826 * float(np.median(abs_res)), 0.004)
            delta = 1.345 * sigma
            w = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-12))

    return exp_y


def _pairs_to_frames(pair_vals: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Map N-1 interval rates to N frame timestamps while preserving trapezoidal integral."""
    n_pairs = len(pair_vals)
    n_frames = n_pairs + 1
    out = np.empty(n_frames, dtype=np.float64)
    out[0] = pair_vals[0]
    out[-1] = pair_vals[-1]
    if n_frames > 2:
        # Exact time-centered average so trapezoidal integration matches sum(pair * dt)
        w_prev = dt[:-1]
        w_next = dt[1:]
        denom = np.maximum(w_prev + w_next, 1e-9)
        out[1:-1] = (pair_vals[:-1] * w_prev + pair_vals[1:] * w_next) / denom
    return out


def _bridge_short_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Fill False gaps of length <= max_gap_frames bounded by True on both sides."""
    out = mask.copy()
    n = len(out)
    if n < 3 or max_gap_frames <= 0:
        return out
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_frames:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _detect_stopped(
    raw_speed_frame: np.ndarray,
    raw_yaw_frame: np.ndarray,
    flow_p40_frame: np.ndarray,
    sample_fps: float,
) -> np.ndarray:
    """Detect stationary vehicle intervals where both translation and yaw vanish."""
    n = len(raw_speed_frame)
    cand = (
        (raw_speed_frame < 0.65)
        & (np.abs(raw_yaw_frame) < 0.045)
        & (flow_p40_frame < 0.025)
    )
    max_gap = max(1, int(round(0.20 * sample_fps)))
    cand = _bridge_short_gaps(cand, max_gap)

    min_run = max(2, int(round(0.35 * sample_fps)))
    is_stopped = np.zeros(n, dtype=np.uint8)
    i = 0
    while i < n:
        if cand[i]:
            j = i
            while j < n and cand[j]:
                j += 1
            if (j - i) >= min_run:
                is_stopped[i:j] = 1
            i = j
        else:
            i += 1
    return is_stopped


def _detect_tunnel(
    timestamps: np.ndarray,
    upper_luma: np.ndarray,
    sample_fps: float,
) -> tuple[np.ndarray, bool]:
    """Detect tunnels where upper-half luminance collapses >55% below baseline for >=2.5 s."""
    n = len(timestamps)
    is_tunnel = np.zeros(n, dtype=np.uint8)
    if n < 3:
        return is_tunnel, False

    # Edge-preserving 3-tap median removes single-frame glare / overhead lamp spikes
    luma_filt = median_filter(upper_luma, size=3, mode="nearest") if n >= 5 else upper_luma.copy()
    baseline = float(np.percentile(luma_filt, 85))
    if baseline < 30.0:
        return is_tunnel, False

    dark_mask = luma_filt < (0.45 * baseline)
    max_gap = max(1, int(round(0.35 * sample_fps)))
    dark_mask = _bridge_short_gaps(dark_mask, max_gap)

    dt_med = float(np.median(np.diff(timestamps)))
    i = 0
    while i < n:
        if dark_mask[i]:
            j = i
            while j < n and dark_mask[j]:
                j += 1
            dur = float(timestamps[j - 1] - timestamps[i]) + 0.5 * dt_med
            if dur >= 2.5:
                is_tunnel[i:j] = 1
            i = j
        else:
            i += 1

    return is_tunnel, bool(np.any(is_tunnel > 0))


def _detect_roundabout(
    timestamps: np.ndarray,
    speed_m_s: np.ndarray,
    yaw_rate_rad_s: np.ndarray,
    is_stopped: np.ndarray,
    sample_fps: float,
) -> tuple[np.ndarray, bool, str | None]:
    """Detect sustained continuous same-sign turning >105 deg with steady curvature."""
    n = len(timestamps)
    is_roundabout = np.zeros(n, dtype=np.uint8)
    if n < 6:
        return is_roundabout, False, None

    sigma_seg = max(0.8, 0.35 * sample_fps)
    yaw_seg = gaussian_filter1d(yaw_rate_rad_s, sigma=sigma_seg, mode="nearest")
    yaw_seg = np.where(is_stopped == 1, 0.0, yaw_seg)

    min_angle_rad = math.radians(105.0)
    min_dur_sec = 1.8
    yaw_thresh = 0.09  # rad/s (~5.2 deg/s)
    max_gap = max(1, int(round(0.35 * sample_fps)))

    best_abs_angle = 0.0
    best_spin: str | None = None

    for sign in (1.0, -1.0):
        active = (yaw_seg * sign) >= yaw_thresh
        # Bridge brief dips only if turning did not reverse sign
        bridged = _bridge_short_gaps(active, max_gap)
        bridged = bridged & ((yaw_seg * sign) >= -0.02) & (is_stopped == 0)

        i = 0
        while i < n:
            if bridged[i]:
                j = i
                while j < n and bridged[j]:
                    j += 1
                if j - i >= 4:
                    dur = float(timestamps[j - 1] - timestamps[i])
                    if dur >= min_dur_sec:
                        dt_seg = np.diff(timestamps[i:j])
                        w_seg = yaw_rate_rad_s[i:j]
                        net_angle = float(np.sum(0.5 * (w_seg[:-1] + w_seg[1:]) * dt_seg))

                        if (net_angle * sign) > min_angle_rad:
                            # Evaluate steadiness on interior core (excluding ramp-in/out)
                            seg_len = j - i
                            trim = int(0.15 * seg_len) if seg_len >= 8 else 0
                            c0, c1 = i + trim, j - trim
                            w_core = np.abs(yaw_rate_rad_s[c0:c1])
                            mean_w = float(np.mean(w_core))
                            cv_w = float(np.std(w_core) / max(mean_w, 1e-6))

                            steady = (mean_w >= 0.12) and (cv_w <= 0.75)
                            spd_core = speed_m_s[c0:c1]
                            if steady and float(np.median(spd_core)) >= 1.5:
                                kappa = w_core / np.maximum(spd_core, 1.5)
                                mean_k = float(np.mean(kappa))
                                cv_k = float(np.std(kappa) / max(mean_k, 1e-6))
                                steady = (0.006 <= mean_k <= 0.30) and (cv_k <= 0.85)

                            if steady:
                                is_roundabout[i:j] = 1
                                if abs(net_angle) > best_abs_angle:
                                    best_abs_angle = abs(net_angle)
                                    best_spin = "CCW" if net_angle > 0.0 else "CW"
                i = j
            else:
                i += 1

    detected = bool(np.any(is_roundabout > 0))
    return is_roundabout, detected, best_spin


def extract_video_motion(
    video_path: str | Path,
    fov_preset: str = "auto",
    hfov_deg: float | None = None,
    privacy_blur: bool = False,
    blur_ksize: int = 35,
    target_fps: float = 8.0,
    max_duration_sec: float = 120.0,
    output_preview_path: str | Path | None = None,
) -> dict[str, Any]:
    """Extract monocular visual odometry motion signals from a driving video.

    Args:
        video_path: Path to input video file.
        fov_preset: Camera horizontal FOV preset key from ``FOV_PRESETS``.
        hfov_deg: Optional explicit horizontal FOV in degrees (overrides ``fov_preset``).
        privacy_blur: If True, applies heavy Gaussian blur to every frame BEFORE optical flow
            and before preview export so plates/signs/faces are unreadable.
        blur_ksize: Gaussian kernel size (forced odd and >= 25 when ``privacy_blur=True``).
        target_fps: Analysis sampling frequency in Hz (default 8.0).
        max_duration_sec: Maximum clip duration to process in seconds (default 120.0).
        output_preview_path: Optional path to export a browser-playable H.264 MP4 showing
            the exact analysis frames (blurred if ``privacy_blur=True``).

    Returns:
        Dictionary containing ``timestamps``, ``speed_m_s``, ``yaw_rate_rad_s``,
        ``is_roundabout``, ``is_tunnel``, ``is_stopped``, and ``meta``.
    """
    t_start = time.perf_counter()

    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    eff_hfov = _resolve_hfov_deg(fov_preset, hfov_deg)
    preview_out = Path(output_preview_path) if output_preview_path is not None else None

    (
        gray_frames,
        timestamps,
        upper_luma,
        width,
        height,
        eff_blur_ksize,
        written_preview_path,
    ) = _decode_sampled_frames(
        video_path=vpath,
        target_fps=target_fps,
        max_duration_sec=max_duration_sec,
        privacy_blur=privacy_blur,
        blur_ksize=blur_ksize,
        output_preview_path=preview_out,
    )

    n_frames = len(gray_frames)
    dt = np.clip(np.diff(timestamps), 1e-4, 2.0)
    sample_fps = float(1.0 / max(float(np.median(dt)), 1e-4))

    # Pinhole camera intrinsics
    fx = (0.5 * width) / math.tan(math.radians(eff_hfov * 0.5))
    fy = fx
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)

    # Precompute sampling grids (excluding top 15% sky and bottom 24% hood/dashboard)
    stride = max(4, min(FLOW_STRIDE, width // 40))
    y_top = max(0, int(round(0.15 * height)))
    y_bot = min(height, int(round(0.76 * height)))
    x_left = max(0, int(round(0.03 * width)))
    x_right = min(width, int(round(0.97 * width)))
    if y_bot <= y_top + stride:
        y_top, y_bot = 0, height
    if x_right <= x_left + stride:
        x_left, x_right = 0, width

    gy, gx = np.mgrid[y_top:y_bot:stride, x_left:x_right:stride]
    xn_grid = (gx.ravel().astype(np.float64) - cx) / fx
    a0 = 1.0 + xn_grid * xn_grid
    a1 = xn_grid
    x_eff = float(np.dot(np.abs(xn_grid) ** 3, np.ones_like(xn_grid))) / (
        float(np.dot(xn_grid, xn_grid)) + 1e-9
    )

    # Lower-middle road strip grid for vertical expansion exp_y: y in [0.52 H, 0.76 H]
    yr_top = max(0, int(round(0.52 * height)))
    yr_bot = min(height, int(round(0.76 * height)))
    xr_left = max(0, int(round(0.05 * width)))
    xr_right = min(width, int(round(0.95 * width)))
    if yr_bot <= yr_top + stride:
        yr_top, yr_bot = height // 2, height
    gy_r, gx_r = np.mgrid[yr_top:yr_bot:stride, xr_left:xr_right:stride]
    xn_road = (gx_r.ravel().astype(np.float64) - cx) / fx
    yn_road = (gy_r.ravel().astype(np.float64) - cy) / fy
    y_eff = float(np.dot(yn_road * yn_road, yn_road)) / (
        float(np.dot(yn_road, yn_road)) + 1e-9
    )

    # FOV-normalized speed proxy gains (calibrated to typical ~8-14 m/s urban driving)
    gain_x = 7.2 / max(x_eff, 0.25)
    gain_y = 1.25 / max(y_eff, 0.08)

    # Crop vertical band passed to DIS slightly wider than analysis ROI ([0.12 H, 0.80 H])
    # to cut ~32% wasted sky/hood pixels while avoiding variational border effects
    crop_y0 = max(0, min(y_top, int(round(0.12 * height))))
    crop_y1 = min(height, max(y_bot, yr_bot, int(round(0.80 * height))))
    if crop_y1 - crop_y0 < 32:
        crop_y0, crop_y1 = 0, height

    gy_c = gy - crop_y0
    gy_rc = gy_r - crop_y0

    # Camera intrinsics matrix K for depth-independent 2D epipolar yaw recovery
    K_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Strided correspondence grid for RANSAC Essential Matrix (~350-500 points -> <1 ms/frame)
    e_stride = max(12, min(16, width // 30))
    gy_e, gx_e = np.mgrid[y_top:y_bot:e_stride, x_left:x_right:e_stride]
    gy_ec = gy_e - crop_y0
    pts1_e = np.column_stack((gx_e.ravel(), gy_e.ravel())).astype(np.float64)
    xn_e = (gx_e.ravel().astype(np.float64) - cx) / fx
    low_e_mask = gy_e.ravel() >= int(round(0.48 * height))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    n_pairs = n_frames - 1
    yaw_rate_pair = np.zeros(n_pairs, dtype=np.float64)
    speed_pair = np.zeros(n_pairs, dtype=np.float64)
    trans_flow_pair = np.zeros(n_pairs, dtype=np.float64)
    flow_p40_pair = np.zeros(n_pairs, dtype=np.float64)

    flow_buf: np.ndarray | None = None
    prev_crop = gray_frames[0][crop_y0:crop_y1, :]
    for i in range(n_pairs):
        curr_crop = gray_frames[i + 1][crop_y0:crop_y1, :]
        flow_buf = dis.calc(prev_crop, curr_crop, flow_buf)
        prev_crop = curr_crop

        u_roi = flow_buf[gy_c, gx, 0].ravel().astype(np.float64)
        v_roi = flow_buf[gy_c, gx, 1].ravel().astype(np.float64)
        v_road = flow_buf[gy_rc, gx_r, 1].ravel().astype(np.float64)

        # Baseline pinhole Huber-IRLS (exact for pure rotation / zero-parallax pans)
        dtheta_huber, exp_rate = _solve_horizontal_huber_irls(u_roi, a0, a1, fx)
        exp_y = _solve_vertical_road_huber_irls(v_road, xn_road, yn_road, dtheta_huber, fy)

        # Depth-independent 2D Epipolar Essential Matrix yaw recovery (immune to
        # asymmetric building walls like tall wall on left + open park on right!)
        u_e = flow_buf[gy_ec, gx_e, 0].ravel().astype(np.float64)
        v_e = flow_buf[gy_ec, gx_e, 1].ravel().astype(np.float64)
        pts2_e = pts1_e + np.column_stack((u_e, v_e))
        in_bounds = (
            (pts2_e[:, 0] >= 0.0)
            & (pts2_e[:, 0] < width)
            & (pts2_e[:, 1] >= 0.0)
            & (pts2_e[:, 1] < height)
        )

        # Estimate pure translational parallax after subtracting Huber rotation
        u_res_e = u_e - fx * (1.0 + xn_e * xn_e) * dtheta_huber
        low_valid = low_e_mask & in_bounds
        trans_px = (
            float(np.percentile(np.hypot(u_res_e[low_valid], v_e[low_valid]), 75))
            if np.any(low_valid)
            else 0.0
        )

        dtheta = dtheta_huber
        if trans_px >= 0.45 and int(np.sum(in_bounds)) >= 16:
            E, mask_e = cv2.findEssentialMat(
                pts1_e[in_bounds],
                pts2_e[in_bounds],
                K_mat,
                method=cv2.RANSAC,
                prob=0.99,
                threshold=0.9,
            )
            if E is not None and E.shape == (3, 3) and mask_e is not None:
                inlier_ratio = float(np.mean(mask_e.ravel() > 0))
                if inlier_ratio >= 0.35:
                    n_pose, R_mat, t_vec, _ = cv2.recoverPose(
                        E, pts1_e[in_bounds], pts2_e[in_bounds], K_mat, mask=mask_e
                    )
                    if n_pose >= 12:
                        dyaw_e = math.atan2(float(R_mat[0, 2]), float(R_mat[2, 2]))
                        # Guard against occasional degenerate Essential-matrix sign flip
                        if abs(dyaw_e) < 0.45 and abs(dyaw_e - dtheta_huber) < 0.25:
                            dtheta = dyaw_e

        dt_i = float(dt[i])
        yaw_rate_pair[i] = float(np.clip(dtheta / dt_i, -2.5, 2.5))

        # Recompute rotation-compensated lower-road translation flow using final dtheta
        u_trans_final = u_e - fx * (1.0 + xn_e * xn_e) * dtheta
        trans_px_final = (
            float(np.percentile(np.hypot(u_trans_final[low_valid], v_e[low_valid]), 75))
            if np.any(low_valid)
            else 0.0
        )
        trans_flow_pair[i] = trans_px_final / (fx * dt_i)

        exp_x_s = max(0.0, exp_rate / dt_i)
        exp_y_s = max(0.0, exp_y / dt_i)
        v_x = gain_x * exp_x_s
        v_y = gain_y * exp_y_s
        speed_pair[i] = float(np.clip(0.50 * v_x + 0.50 * v_y, 0.0, 40.0))

        # 40th percentile normalized optical flow magnitude (robust against cross-traffic)
        mag_norm_s = np.hypot(u_roi, v_roi) / (fx * dt_i)
        flow_p40_pair[i] = float(np.percentile(mag_norm_s, 40))

    # Calibrate real-world smooth-asphalt speed proxy cleanly:
    # When forward translation flow is active but flat asphalt underestimates raw expansion
    # speed (< 5.5 m/s median), blend with normalized lower-road translation speed so typical
    # driving sits near ~10.5 m/s (right inside our matcher's 0.60x..1.78x scale grid!)
    active_trans = trans_flow_pair > 0.015
    if np.sum(active_trans) >= max(4, int(0.15 * n_pairs)):
        med_exp_spd = float(np.median(speed_pair[active_trans]))
        med_tf = float(np.median(trans_flow_pair[active_trans]))
        if med_exp_spd < 6.0 and med_tf > 0.02:
            # Blend smooth relative translation speed scaled to nominal 10.5 m/s urban cruise
            tf_spd = np.where(active_trans, trans_flow_pair * (10.5 / med_tf), 0.0)
            speed_pair = np.clip(0.25 * speed_pair + 0.75 * tf_spd, 0.0, 35.0)

    # Map frame-pair measurements symmetrically onto N timestamps
    raw_yaw_frame = _pairs_to_frames(yaw_rate_pair, dt)
    raw_speed_frame = _pairs_to_frames(speed_pair, dt)
    flow_p40_frame = _pairs_to_frames(flow_p40_pair, dt)

    # Detect stationary intervals BEFORE smoothing eats stop edges
    is_stopped = _detect_stopped(
        raw_speed_frame=raw_speed_frame,
        raw_yaw_frame=raw_yaw_frame,
        flow_p40_frame=flow_p40_frame,
        sample_fps=sample_fps,
    )

    # Gentle zero-phase Gaussian temporal smoothing (sigma ~ 0.25 s)
    sigma_samples = max(0.5, 0.25 * sample_fps)
    if n_frames >= 4:
        yaw_rate_rad_s = gaussian_filter1d(raw_yaw_frame, sigma=sigma_samples, mode="nearest")
        speed_m_s = gaussian_filter1d(raw_speed_frame, sigma=sigma_samples, mode="nearest")
    else:
        yaw_rate_rad_s = raw_yaw_frame.copy()
        speed_m_s = raw_speed_frame.copy()

    speed_m_s = np.maximum(speed_m_s, 0.0)

    # Zero-clamp tiny drift on stationary frames
    stopped_mask = is_stopped == 1
    speed_m_s[stopped_mask] = 0.0
    yaw_rate_rad_s[stopped_mask] = 0.0

    # Semantic cues: roundabout & tunnel
    is_roundabout, roundabout_detected, roundabout_spin = _detect_roundabout(
        timestamps=timestamps,
        speed_m_s=speed_m_s,
        yaw_rate_rad_s=yaw_rate_rad_s,
        is_stopped=is_stopped,
        sample_fps=sample_fps,
    )
    is_tunnel, tunnel_detected = _detect_tunnel(
        timestamps=timestamps,
        upper_luma=upper_luma,
        sample_fps=sample_fps,
    )

    process_ms = (time.perf_counter() - t_start) * 1000.0
    duration_sec = float(timestamps[-1] - timestamps[0]) if n_frames >= 2 else 0.0
    stopped_pct = float(100.0 * np.mean(is_stopped))

    return {
        "timestamps": timestamps.astype(np.float64, copy=False),
        "speed_m_s": speed_m_s.astype(np.float64, copy=False),
        "yaw_rate_rad_s": yaw_rate_rad_s.astype(np.float64, copy=False),
        "is_roundabout": is_roundabout.astype(np.uint8, copy=False),
        "is_tunnel": is_tunnel.astype(np.uint8, copy=False),
        "is_stopped": is_stopped.astype(np.uint8, copy=False),
        "meta": {
            "duration_sec": round(duration_sec, 3),
            "n_frames": int(n_frames),
            "sample_fps": round(sample_fps, 3),
            "hfov_deg": round(eff_hfov, 2),
            "privacy_blur": bool(privacy_blur),
            "blur_ksize": int(eff_blur_ksize),
            "process_ms": round(process_ms, 2),
            "width": int(width),
            "height": int(height),
            "roundabout_detected": bool(roundabout_detected),
            "roundabout_spin": roundabout_spin,
            "tunnel_detected": bool(tunnel_detected),
            "stopped_pct": round(stopped_pct, 2),
            "preview_path": written_preview_path,
        },
    }
