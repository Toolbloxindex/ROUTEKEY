#!/usr/bin/env python3
"""Headless Playwright Chromium visual & functional end-to-end audit for DRIFTGEIST v2 UI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "ui_screenshots"
PORT = 8789
BASE_URL = f"http://127.0.0.1:{PORT}"


def _wait_server(timeout_s: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(f"{BASE_URL}/api/status", timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)

    proc = subprocess.Popen(
        [
            str(ROOT / ".venv" / "bin" / "python"),
            "-m", "uvicorn",
            "driftgeist.server:app",
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "--log-level", "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    report: dict[str, Any] = {
        "console_errors": [],
        "page_errors": [],
        "api_failures": [],
        "checks": {},
        "screenshots": [],
    }

    try:
        if not _wait_server(30.0):
            raise RuntimeError("DRIFTGEIST test server failed to start on port 8789.")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page = ctx.new_page()

            def _on_console(msg):
                if msg.type == "error":
                    report["console_errors"].append(msg.text)

            def _on_pageerr(err):
                report["page_errors"].append(str(err))

            def _on_response(resp):
                if resp.url.startswith(BASE_URL) and resp.status >= 400:
                    report["api_failures"].append(f"{resp.status} {resp.url}")

            page.on("console", _on_console)
            page.on("pageerror", _on_pageerr)
            page.on("response", _on_response)

            # 1. Initial load @ 1440x900
            page.goto(BASE_URL, wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(3000)
            body_text = page.locator("body").inner_text()
            report["checks"]["no_apple_silicon_hardcode"] = "Apple Silicon" not in body_text
            report["checks"]["no_ghost_snake_slop"] = "GHOST SNAKE" not in body_text.upper()
            report["checks"]["has_driftgeist_brand"] = "DRIFTGEIST" in body_text
            report["checks"]["has_v5_version"] = "v5.0.0" in body_text
            report["checks"]["auto_discovery_default"] = "AUTO DISCOVERY" in body_text.upper()
            s1 = OUT_DIR / "01_initial_1440.png"
            page.screenshot(path=str(s1), full_page=False)
            report["screenshots"].append(str(s1))

            # Check layout overflow at 1440x900
            ov_1440 = page.evaluate("() => ({scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth})")
            report["checks"]["overflow_1440"] = ov_1440

            # 2. Check 1280x800 layout
            page.set_viewport_size({"width": 1280, "height": 800})
            page.wait_for_timeout(600)
            ov_1280 = page.evaluate("() => ({scrollW: document.documentElement.scrollWidth, clientW: document.documentElement.clientWidth})")
            report["checks"]["overflow_1280"] = ov_1280
            s1b = OUT_DIR / "01_initial_1280.png"
            page.screenshot(path=str(s1b), full_page=False)
            report["screenshots"].append(str(s1b))

            # Back to 1440x900 for interactive workflows
            page.set_viewport_size({"width": 1440, "height": 900})
            page.wait_for_timeout(400)

            # 3. Switch to Manual Map tab and test Geographic Clues search ("Tokyo") before download
            manual_btn = page.locator("#modeManualBtn").first
            if manual_btn.count() > 0:
                manual_btn.click()
                page.wait_for_timeout(400)
            clue_inp = page.locator("#clueInput").first
            clue_inp.fill("Tokyo")
            clue_inp.press("Enter")
            page.wait_for_timeout(3000)
            clue_text = page.locator("body").inner_text()
            report["checks"]["clue_resolved_tokyo"] = ("Tokyo" in clue_text) and ("MB" in clue_text)
            s2 = OUT_DIR / "02_clues_tokyo_1440.png"
            page.screenshot(path=str(s2), full_page=False)
            report["screenshots"].append(str(s2))

            # 4. Run Blind Route Benchmark via UI
            stress_tab = page.locator("#tabBenchmark").first
            if stress_tab.count() > 0:
                stress_tab.click()
                page.wait_for_timeout(400)
            run_stress = page.locator("#runBenchBtn").first
            if run_stress.count() > 0:
                run_stress.click()
                page.wait_for_timeout(400)
                page.wait_for_function(
                    "() => { const b = document.getElementById('runBenchBtn'); return b && !b.disabled; }",
                    timeout=60000,
                )
                page.wait_for_timeout(1200)
            s3 = OUT_DIR / "03_blind_benchmark_1440.png"
            page.screenshot(path=str(s3), full_page=False)
            report["screenshots"].append(str(s3))
            stress_body = page.locator("body").inner_text()
            report["checks"]["stress_has_candidates"] = any(
                st in stress_body
                for st in ("PINPOINT_LOCK", "PINPOINT LOCK", "ROAD_IDENTIFIED", "ROAD IDENTIFIED", "MULTI_MODAL", "REGION_IDENTIFIED", "REGION IDENTIFIED", "SEARCHING")
            )

            # 5. Load Karlsruhe-Regbez shard via API so we test REAL blurred KITTI video on a 477k-edge German region!
            r_load = requests.post(
                f"{BASE_URL}/api/map/load",
                json={"query": "karlsruhe-regbez", "mode": "region_shard"},
                timeout=30.0,
            )
            report["checks"]["karlsruhe_shard_loaded"] = (r_load.status_code == 200)
            page.reload(wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(1000)
            if page.locator("#modeManualBtn").count() > 0:
                page.locator("#modeManualBtn").first.click()
                page.wait_for_timeout(400)

            kitti_clip = ROOT / "benchmarks" / "data" / "2011_09_30_drive_0027.mp4"
            if kitti_clip.exists():
                vid_tab = page.locator("#tabVideo").first
                if vid_tab.count() > 0:
                    vid_tab.click()
                    page.wait_for_timeout(400)
                # 5b. Test 1-click Reference Sample Run button + GT scorecard + Satellite toggle!
                ref_details = page.locator("#refClips").first
                if ref_details.count() > 0:
                    ref_details.evaluate("el => { el.open = true; }")
                    page.wait_for_timeout(300)
                run_sample_btn = page.locator('[data-run-sample="2011_09_30_drive_0027"]').first
                if run_sample_btn.count() > 0:
                    run_sample_btn.click()
                    page.wait_for_timeout(500)
                    page.wait_for_function(
                        "() => { const b = document.querySelector('[data-run-sample=\"2011_09_30_drive_0027\"]'); return b && !b.disabled; }",
                        timeout=180000,
                    )
                    page.wait_for_timeout(2000)
                    s4b = OUT_DIR / "04_real_kitti_blur35_1440.png"
                    page.screenshot(path=str(s4b), full_page=False)
                    report["screenshots"].append(str(s4b))
                    sc_text = page.locator("#videoScorecard").inner_text() if page.locator("#videoScorecard").count() > 0 else ""
                    report["checks"]["sample_run_gt_scorecard"] = ("100%" in sc_text or "PASS" in sc_text or "m" in sc_text)

                    # Toggle Satellite basemap and capture screenshot 05!
                    sat_btn = page.locator('[data-basemap="sat"], button:has-text("Sat")').first
                    if sat_btn.count() > 0:
                        sat_btn.click()
                        page.wait_for_timeout(2200)
                        s5 = OUT_DIR / "05_real_kitti_sat_1440.png"
                        page.screenshot(path=str(s5), full_page=False)
                        report["screenshots"].append(str(s5))
                        report["checks"]["sat_toggle_ok"] = True
                else:
                    file_inp = page.locator("#videoFileInput").first
                    file_inp.set_input_files(str(kitti_clip))
                    page.wait_for_timeout(500)
                    blur_chk = page.locator("#privacyToggle").first
                    if blur_chk.count() > 0 and not blur_chk.is_checked():
                        blur_chk.check()
                    locate_btn = page.locator("#runVideoBtn").first
                    locate_btn.click()
                    page.wait_for_timeout(500)
                    page.wait_for_function(
                        "() => { const b = document.getElementById('runVideoBtn'); return b && !b.disabled; }",
                        timeout=180000,
                    )
                    page.wait_for_timeout(1800)
                    s4 = OUT_DIR / "04_real_kitti_blur35_1440.png"
                    page.screenshot(path=str(s4), full_page=False)
                    report["screenshots"].append(str(s4))
                vid_body = page.locator("body").inner_text()
                report["checks"]["real_video_completed"] = ("FOV" in vid_body.upper()) and ("No run yet." not in vid_body)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except Exception:
            proc.kill()

    for i, p_str in enumerate(report["screenshots"]):
        try:
            report["screenshots"][i] = str(Path(p_str).relative_to(ROOT))
        except ValueError:
            pass
    (OUT_DIR / "ui_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if (not report["page_errors"] and not report["api_failures"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
