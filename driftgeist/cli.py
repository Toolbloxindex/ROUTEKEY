"""CLI entrypoint for the DRIFTGEIST local geolocation workbench."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser

# Guard against macOS duplicate libomp.dylib aborts before native libs load.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import uvicorn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="driftgeist",
        description="DRIFTGEIST: Global GPS-free video and trajectory geolocation server",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8780,
        help="Bind TCP port (default: 8780)",
    )
    parser.add_argument(
        "--city",
        default=None,
        help="Optional city or 'lat, lon' to preload on startup (e.g. Lisbon, Tokyo, London)",
    )
    parser.add_argument(
        "--radius-km",
        type=float,
        default=3.0,
        help="OSM road graph radius in kilometers when preloading --city (default: 3.0)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web UI in the default browser",
    )
    return parser.parse_args()


def _open_browser_delayed(url: str, delay_sec: float = 1.2) -> None:
    time.sleep(delay_sec)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> None:
    args = parse_args()
    if args.city:
        os.environ["DRIFTGEIST_CITY"] = args.city
        os.environ["DRIFTGEIST_RADIUS_KM"] = str(args.radius_km)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{args.port}"

    mode_str = (
        f"Preload {args.city} ({args.radius_km:.1f} km)"
        if args.city
        else "Auto Discovery (Worldwide, zero manual map needed)"
    )
    print(
        f"\n"
        f"  DRIFTGEIST v5 | Worldwide Video Geolocation Workbench\n"
        f"    URL    : {url}\n"
        f"    Mode   : {mode_str}\n"
        f"    Press Ctrl+C to stop.\n",
        flush=True,
    )

    if not args.no_browser:
        threading.Thread(
            target=_open_browser_delayed,
            args=(url,),
            daemon=True,
        ).start()

    uvicorn.run(
        "driftgeist.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
