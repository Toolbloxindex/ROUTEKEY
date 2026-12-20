"""Worldwide Geographic Clue Resolver, Geofabrik Region Catalog, and Lightweight Storage Manager.

Enables DRIFTGEIST to localize driving clips ANYWHERE on Earth without forcing users to
download multi-gigabyte planetary datasets:
  * Tier 1 (City / Area / Coordinates + Radius 1..20 km): instant Overpass fetch (~1-12 MB).
  * Tier 2 (Country / State / Metro Region): resolves against the 554-region official Geofabrik
    catalog, reports exact download size BEFORE fetching, compiles via native Rust
    ``driftgeist-compile`` into a compact binary shard, and deletes the raw ``.osm.pbf``.
  * Storage hygiene: tracks total disk cache and enforces an LRU size budget (default 2.0 GB).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable
import threading

import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
GEOFABRIK_INDEX_PATH = DATA_DIR / "geofabrik_index.json"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHARDS_DIR = PROJECT_ROOT / "cache" / "shards"
RUST_COMPILER_BIN = PROJECT_ROOT / "rust" / "driftgeist-compile" / "target" / "release" / "driftgeist-compile"
USER_AGENT = "DriftGeist/0.2 (global-osm-geolocation-research)"

# Countries / territories driving on the LEFT (LHT -> clockwise roundabouts)
LHT_ISO2 = frozenset(
    {
        "GB", "IE", "JP", "AU", "NZ", "HK", "MO", "SG", "MY", "TH", "ID", "IN",
        "PK", "BD", "LK", "NP", "ZA", "KE", "TZ", "UG", "ZW", "BW", "NA", "MT",
        "CY", "JM", "TT", "BB", "BS", "FJ", "PG", "MU", "SC", "BN", "TL",
    }
)

LHT_REGION_HINTS = frozenset(
    {
        "united-kingdom", "britain-and-ireland", "great-britain", "england",
        "scotland", "wales", "greater-london",
        "northern-ireland", "ireland-and-northern-ireland", "japan", "kanto",
        "kansai", "chubu", "kyushu", "hokkaido", "tohoku", "chugoku", "shikoku",
        "australia", "new-zealand", "new-south-wales", "victoria", "queensland",
        "malaysia-singapore-brunei", "thailand", "indonesia", "india", "south-africa",
        "south-africa-and-lesotho", "malta", "cyprus", "hong-kong",
    }
)

# Handy aliases -> Geofabrik region IDs for intuitive user clues
REGION_ALIASES: dict[str, str] = {
    "uk": "great-britain",
    "united kingdom": "great-britain",
    "britain": "great-britain",
    "london": "greater-london",
    "tokyo": "kanto",
    "osaka": "kansai",
    "kyoto": "kansai",
    "sf": "norcal",
    "bay area": "norcal",
    "san francisco bay area": "norcal",
    "northern california": "norcal",
    "southern california": "socal",
    "la": "socal",
    "los angeles": "socal",
    "nyc": "new-york",
    "karlsruhe": "karlsruhe-regbez",
    "lisbon": "portugal",
    "lisboa": "portugal",
    "porto": "portugal",
    "singapore": "malaysia-singapore-brunei",
    "hong kong": "china",
    "zurich": "switzerland",
    "sydney": "australia",
    "melbourne": "australia",
    "paris": "ile-de-france",
    "berlin": "berlin",
    "munich": "oberbayern",
    "madrid": "madrid",
    "barcelona": "cataluna",
    "rome": "centro",
    "milan": "nord-ovest",
    "amsterdam": "noord-holland",
    "toronto": "ontario",
    "vancouver": "british-columbia",
    "montreal": "quebec",
}


class GeofabrikCatalog:
    """In-memory index over the official 554-region Geofabrik global catalog."""

    def __init__(self, index_path: Path = GEOFABRIK_INDEX_PATH) -> None:
        self.index_path = index_path
        self.regions: dict[str, dict[str, Any]] = {}
        self.children: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        for feat in raw.get("features", []):
            props = feat.get("properties") or {}
            rid = str(props.get("id") or "").strip()
            urls = props.get("urls") or {}
            pbf_url = urls.get("pbf")
            if not rid or not pbf_url:
                continue
            parent = props.get("parent")
            iso2_list = props.get("iso3166-1:alpha2") or []
            iso2 = [str(c).upper() for c in iso2_list]
            driving_side = "LHT" if (
                any(c in LHT_ISO2 for c in iso2)
                or rid in LHT_REGION_HINTS
                or (parent in LHT_REGION_HINTS)
            ) else "RHT"
            self.regions[rid] = {
                "id": rid,
                "name": str(props.get("name") or rid),
                "parent": str(parent) if parent else None,
                "iso2": iso2,
                "pbf_url": str(pbf_url),
                "driving_side": driving_side,
            }
            if parent:
                self.children.setdefault(str(parent), []).append(rid)

        # Propagate LHT down parent hierarchy (e.g., england -> surrey)
        for rid, rec in self.regions.items():
            cur = rec.get("parent")
            depth = 0
            while cur and depth < 5:
                parent_rec = self.regions.get(cur)
                if parent_rec and parent_rec["driving_side"] == "LHT":
                    rec["driving_side"] = "LHT"
                    break
                cur = parent_rec.get("parent") if parent_rec else None
                depth += 1

    def get(self, region_id: str) -> dict[str, Any] | None:
        key = region_id.strip().lower()
        if key in self.regions:
            return self.regions[key]
        alias = REGION_ALIASES.get(key)
        if alias and alias in self.regions:
            return self.regions[alias]
        return None

    def search(
        self,
        query: str,
        driving_side: str | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Fuzzy-search global Geofabrik regions by name, ID, alias, or ISO code."""
        q = query.strip().lower()
        ds_filter = driving_side.strip().upper() if driving_side and driving_side.upper() in ("LHT", "RHT") else None

        scored: list[tuple[float, dict[str, Any]]] = []
        alias_id = REGION_ALIASES.get(q)

        for rid, rec in self.regions.items():
            if ds_filter and rec["driving_side"] != ds_filter:
                continue
            name_l = rec["name"].lower()
            rid_l = rid.lower()
            iso_l = [c.lower() for c in rec["iso2"]]

            score = 0.0
            if not q:
                # Popular starter regions when query is empty
                if rid in (
                    "portugal", "luxembourg", "karlsruhe-regbez", "greater-london",
                    "kanto", "norcal", "ile-de-france", "switzerland", "new-york",
                    "malaysia-singapore-brunei",
                ):
                    score = 10.0
                else:
                    continue
            elif rid_l == q or name_l == q or q in iso_l:
                score = 100.0
            elif alias_id and rid == alias_id:
                score = 95.0
            elif name_l.startswith(q) or rid_l.startswith(q):
                score = 75.0
            elif q in name_l or q in rid_l:
                score = 50.0
            else:
                tokens = [t for t in re.split(r"[\s,/-]+", q) if len(t) >= 2]
                if tokens and all((t in name_l or t in rid_l) for t in tokens):
                    score = 40.0
                else:
                    continue

            # Slightly prefer smaller leaf subregions over huge continents
            if rid not in self.children:
                score += 4.0
            scored.append((score, rec))

        scored.sort(key=lambda pair: (-pair[0], len(pair[1]["name"]), pair[1]["name"]))
        return [rec for _, rec in scored[:limit]]

    def probe_pbf_size_mb(self, region_id: str, timeout: float = 8.0) -> float | None:
        """Fetch exact Content-Length in MB via HTTP HEAD before downloading."""
        rec = self.get(region_id)
        if not rec:
            return None
        try:
            resp = requests.head(
                rec["pbf_url"],
                allow_redirects=True,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                return round(int(cl) / (1024.0 * 1024.0), 1)
        except Exception:
            return None
        return None


_CATALOG_SINGLETON: GeofabrikCatalog | None = None


def get_catalog() -> GeofabrikCatalog:
    global _CATALOG_SINGLETON
    if _CATALOG_SINGLETON is None:
        _CATALOG_SINGLETON = GeofabrikCatalog()
    return _CATALOG_SINGLETON


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def list_compiled_shards(shards_dir: Path = DEFAULT_SHARDS_DIR) -> list[dict[str, Any]]:
    """List all compiled Rust binary shards currently installed on disk."""
    if not shards_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for manifest_path in sorted(shards_dir.glob("*/manifest.json")):
        shard_dir = manifest_path.parent
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            size_mb = round(_dir_size_bytes(shard_dir) / (1024.0 * 1024.0), 2)
            mtime = manifest_path.stat().st_mtime
            out.append(
                {
                    "shard_id": shard_dir.name,
                    "path": str(shard_dir),
                    "name": manifest.get("name", shard_dir.name),
                    "origin_lat": manifest.get("origin_lat", 0.0),
                    "origin_lon": manifest.get("origin_lon", 0.0),
                    "bbox": manifest.get("bbox", [0, 0, 0, 0]),
                    "num_nodes": int(manifest.get("num_nodes", 0)),
                    "num_edges": int(manifest.get("num_edges", 0)),
                    "num_restrictions": int(manifest.get("num_restrictions", 0)),
                    "total_road_km": float(manifest.get("total_road_km", 0.0)),
                    "roundabout_edges": int(manifest.get("roundabout_edges", 0)),
                    "size_mb": size_mb,
                    "mtime": mtime,
                }
            )
        except Exception:
            continue
    out.sort(key=lambda item: item["mtime"], reverse=True)
    return out


def compile_geofabrik_region(
    region_id: str,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
    bbox: tuple[float, float, float, float] | None = None,
    force_rebuild: bool = False,
    max_pbf_mb: float = 950.0,
    custom_shard_id: str | None = None,
    progress_cb: Callable[[str, float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download a Geofabrik .osm.pbf on demand, compile to compact binary shard, and delete raw PBF.

    Supports optional ``progress_cb(stage, pct, detail)`` and ``cancel_event`` for real-time
    Auto-Map Discovery streaming and instant user cancellation.
    """
    catalog = get_catalog()
    rec = catalog.get(region_id)
    if rec is None:
        raise ValueError(f"Unknown Geofabrik region '{region_id}'.")

    rid = rec["id"]
    safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", custom_shard_id or rid)
    out_dir = shards_dir / safe_id
    if (out_dir / "manifest.json").exists() and not force_rebuild:
        if progress_cb is not None:
            progress_cb("cached", 100.0, f"Using cached shard {rec['name']}")
        return out_dir

    if not RUST_COMPILER_BIN.exists():
        raise RuntimeError(
            f"Native Rust compiler not built yet at {RUST_COMPILER_BIN}. "
            "Run cargo build --release inside rust/driftgeist-compile."
        )

    size_mb = catalog.probe_pbf_size_mb(rid)
    if size_mb is not None and size_mb > max_pbf_mb:
        raise ValueError(
            f"Region '{rec['name']}' raw extract is {size_mb:.0f} MB (exceeds storage-tier limit "
            f"{max_pbf_mb:.0f} MB). Raise your storage tier or narrow to a subregion."
        )

    shards_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dg_pbf_") as tmp_str:
        pbf_path = Path(tmp_str) / f"{safe_id}.osm.pbf"
        if progress_cb is not None:
            sz_txt = f" ({size_mb:.1f} MB)" if size_mb else ""
            progress_cb("downloading", 0.0, f"Downloading {rec['name']}{sz_txt}")
        with requests.get(
            rec["pbf_url"],
            stream=True,
            headers={"User-Agent": USER_AGENT},
            timeout=(15.0, 300.0),
        ) as resp:
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length") or 0)
            if total_bytes <= 0 and size_mb:
                total_bytes = int(size_mb * 1024 * 1024)
            dl_bytes = 0
            last_emit = 0.0
            with pbf_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Cancelled by user")
                    if chunk:
                        fh.write(chunk)
                        dl_bytes += len(chunk)
                        now = time.perf_counter()
                        if progress_cb is not None and (now - last_emit >= 0.4 or dl_bytes >= total_bytes):
                            last_emit = now
                            pct = min(99.0, 100.0 * dl_bytes / max(total_bytes, 1)) if total_bytes > 0 else 50.0
                            mb_done = dl_bytes / (1024.0 * 1024.0)
                            mb_tot = total_bytes / (1024.0 * 1024.0) if total_bytes > 0 else 0.0
                            detail = f"{mb_done:.1f} / {mb_tot:.1f} MB" if mb_tot > 0 else f"{mb_done:.1f} MB"
                            progress_cb("downloading", round(pct, 1), detail)

        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Cancelled by user")
        if progress_cb is not None:
            progress_cb("compiling", 0.0, f"Compiling {rec['name']} road graph (Rust)")

        staging_dir = shards_dir / f".staging_{safe_id}_{int(time.time())}"
        cmd = [
            str(RUST_COMPILER_BIN),
            "--input", str(pbf_path),
            "--output", str(staging_dir),
            "--name", rec["name"],
        ]
        if bbox is not None:
            s, w, n, e = bbox
            cmd.extend(["--bbox", f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600.0, check=False)
        if proc.returncode != 0 or not (staging_dir / "manifest.json").exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise RuntimeError(
                f"driftgeist-compile failed for {rid} (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '')[-600:]}"
            )

        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        staging_dir.rename(out_dir)
        if progress_cb is not None:
            progress_cb("compiling", 100.0, f"Compiled {rec['name']} (raw PBF deleted)")

    return out_dir


def get_storage_summary(
    maps_dir: Path | None = None,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
    jobs_dir: Path | None = None,
    budget_mb: float = 2048.0,
) -> dict[str, Any]:
    """Return transparent disk footprint across city maps, compiled regional shards, and job previews."""
    m_dir = maps_dir or (PROJECT_ROOT / "cache" / "maps")
    j_dir = jobs_dir or (PROJECT_ROOT / "cache" / "jobs")
    maps_mb = round(_dir_size_bytes(m_dir) / (1024.0 * 1024.0), 2)
    shards_mb = round(_dir_size_bytes(shards_dir) / (1024.0 * 1024.0), 2)
    jobs_mb = round(_dir_size_bytes(j_dir) / (1024.0 * 1024.0), 2)
    total_mb = round(maps_mb + shards_mb + jobs_mb, 2)
    return {
        "maps_mb": maps_mb,
        "shards_mb": shards_mb,
        "jobs_mb": jobs_mb,
        "total_mb": total_mb,
        "budget_mb": round(budget_mb, 1),
        "usage_pct": round(min(100.0, 100.0 * total_mb / max(budget_mb, 1.0)), 1),
        "shards": list_compiled_shards(shards_dir),
    }


def prune_cache_lru(
    maps_dir: Path | None = None,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
    jobs_dir: Path | None = None,
    max_total_mb: float = 1800.0,
    keep_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Evict oldest job previews first, then oldest unused city maps/shards until under budget."""
    m_dir = maps_dir or (PROJECT_ROOT / "cache" / "maps")
    j_dir = jobs_dir or (PROJECT_ROOT / "cache" / "jobs")
    keep = keep_keys or set()
    removed: list[str] = []

    def _current_mb() -> float:
        return (
            _dir_size_bytes(m_dir) + _dir_size_bytes(shards_dir) + _dir_size_bytes(j_dir)
        ) / (1024.0 * 1024.0)

    # 1. Evict old jobs (> 10 most recent, or oldest if over budget)
    if j_dir.exists():
        job_dirs = sorted(
            [p for p in j_dir.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
        )
        for p in job_dirs[:-5]:
            if _current_mb() <= max_total_mb and len(job_dirs) <= 15:
                break
            shutil.rmtree(p, ignore_errors=True)
            removed.append(f"job:{p.name}")

    # 2. Evict oldest city map caches if still over budget
    if _current_mb() > max_total_mb and m_dir.exists():
        meta_files = sorted(m_dir.glob("*.meta.json"), key=lambda p: p.stat().st_mtime)
        for mp in meta_files:
            if _current_mb() <= max_total_mb:
                break
            ck = mp.name[: -len(".meta.json")]
            if ck in keep:
                continue
            mp.unlink(missing_ok=True)
            (m_dir / f"{ck}.npz").unlink(missing_ok=True)
            removed.append(f"map:{ck}")

    # 3. Evict oldest compiled shards if still over budget
    if _current_mb() > max_total_mb and shards_dir.exists():
        shards = sorted(list_compiled_shards(shards_dir), key=lambda s: s["mtime"])
        for sh in shards:
            if _current_mb() <= max_total_mb:
                break
            if sh["shard_id"] in keep:
                continue
            shutil.rmtree(Path(sh["path"]), ignore_errors=True)
            removed.append(f"shard:{sh['shard_id']}")

    return {
        "removed": removed,
        "storage": get_storage_summary(m_dir, shards_dir, j_dir),
    }
