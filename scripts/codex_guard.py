#!/usr/bin/env python3
"""Quota-guarded wrapper for invoking Codex (gpt-6.3-astra xhigh) with a strict 1.0% remaining floor."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

CODEX_SESSIONS_GLOB = "/root/.codex/sessions/**/*.jsonl"
HARD_MIN_REMAINING_PCT = 1.0


def get_codex_quota() -> dict[str, Any]:
    """Read the most recent rate_limits payload from Codex session logs."""
    files = sorted(
        glob.glob(CODEX_SESSIONS_GLOB, recursive=True),
        key=os.path.getmtime,
        reverse=True,
    )
    for fpath in files[:12]:
        last_rl = None
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if "rate_limits" not in line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    payload = obj.get("payload")
                    if isinstance(payload, dict) and payload.get("rate_limits"):
                        rl = payload["rate_limits"]
                        if isinstance(rl, dict) and rl.get("primary"):
                            last_rl = rl
        except OSError:
            continue
        if last_rl is not None:
            primary = last_rl.get("primary") or {}
            used = float(primary.get("used_percent", 100.0))
            remaining = max(0.0, 100.0 - used)
            return {
                "used_percent": round(used, 2),
                "remaining_percent": round(remaining, 2),
                "resets_at": primary.get("resets_at"),
                "window_minutes": primary.get("window_minutes"),
                "source_file": fpath,
            }
    return {
        "used_percent": 100.0,
        "remaining_percent": 0.0,
        "resets_at": None,
        "window_minutes": None,
        "source_file": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe quota-guarded Codex runner.")
    parser.add_argument("--check", action="store_true", help="Only print current quota and exit.")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--effort", default="xhigh", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--min-remaining", type=float, default=HARD_MIN_REMAINING_PCT)
    parser.add_argument("--cwd", default="/root/driftgeist")
    parser.add_argument("--output-file", default=None, help="Write final message to this path.")
    parser.add_argument("--prompt-file", default=None, help="Read prompt from file.")
    parser.add_argument("--sandbox", default="read-only", choices=["read-only", "workspace-write"])
    parser.add_argument("prompt", nargs="?", default=None)
    args = parser.parse_args()

    floor = max(HARD_MIN_REMAINING_PCT, float(args.min_remaining))
    before = get_codex_quota()
    print(f"[codex_guard] BEFORE: used={before['used_percent']}% remaining={before['remaining_percent']}% (floor={floor}%)", file=sys.stderr)

    if args.check:
        print(json.dumps(before, indent=2))
        return 0 if before["remaining_percent"] > floor else 2

    if before["remaining_percent"] <= floor:
        print(
            f"[codex_guard] BLOCKED: remaining quota {before['remaining_percent']}% <= hard floor {floor}%.",
            file=sys.stderr,
        )
        return 3

    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt:
        prompt_text = args.prompt
    else:
        prompt_text = sys.stdin.read()

    if not prompt_text.strip():
        print("[codex_guard] Empty prompt.", file=sys.stderr)
        return 1

    cmd = [
        "/usr/local/bin/codex",
        "exec",
        "-m", args.model,
        "-c", f'model_reasoning_effort="{args.effort}"',
        "-c", 'approval_policy="never"',
        "-s", args.sandbox,
        "-C", args.cwd,
        "--skip-git-repo-check",
    ]
    if args.output_file:
        cmd.extend(["-o", args.output_file])
    cmd.append("-")

    proc = subprocess.run(cmd, input=prompt_text, text=True, check=False)

    after = get_codex_quota()
    delta = round(after["used_percent"] - before["used_percent"], 2)
    print(
        f"[codex_guard] AFTER: used={after['used_percent']}% remaining={after['remaining_percent']}% (delta=+{delta}%)",
        file=sys.stderr,
    )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
