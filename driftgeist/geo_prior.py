"""Stage 0 Worldwide Visual Geo-Prior (StreetCLIP) for DRIFTGEIST v3 Auto Discovery.

Zero-shot hierarchical geographic ranking over the official 554-region Geofabrik
catalog from clean driving frames (plus optional VO roundabout driving-side cue
and optional user region hint).

Runs natively via pure PyTorch + HuggingFace ``transformers`` on:
  * Linux / Windows NVIDIA CUDA (``cuda``, FP16 autocast)
  * macOS Apple Silicon Metal (``mps``, FP32)
  * CPU fallback (``cpu``)
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from driftgeist.geofabrik_catalog import (
    DEFAULT_SHARDS_DIR,
    GeofabrikCatalog,
    get_catalog,
    list_compiled_shards,
)

logger = logging.getLogger("driftgeist.geo_prior")

STREETCLIP_MODEL_ID = "geolocal/StreetCLIP"

# 3-Tier Storage Budget Configuration (shared across geo_prior, auto_search, server, UI)
STORAGE_TIERS: dict[str, dict[str, Any]] = {
    "lean": {
        "id": "lean",
        "label": "Lean (<= 2 GB)",
        "max_cache_mb": 2048.0,
        "max_pbf_mb": 680.0,
        "workers": 1,
        "evict_on_miss": True,
        "max_regions": 8,
        "description": "Streams 1 region at a time; deletes non-matching shards immediately to stay under 2 GB.",
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced (<= 8 GB)",
        "max_cache_mb": 8192.0,
        "max_pbf_mb": 1650.0,
        "workers": 2,
        "evict_on_miss": False,
        "max_regions": 12,
        "description": "Prefetches & compiles 2 regions in parallel; retains an 8 GB LRU regional cache.",
    },
    "wide": {
        "id": "wide",
        "label": "Wide / High-Capacity (<= 32 GB)",
        "max_cache_mb": 32768.0,
        "max_pbf_mb": 4500.0,
        "workers": 3,
        "evict_on_miss": False,
        "max_regions": 18,
        "description": "3-way parallel search across large countries & states; retains a 32 GB cache.",
    },
}

# Overlapping multi-country / multi-state super-bundles in Geofabrik to exclude from Auto search
EXCLUDED_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "alps",
        "antarctica",
        "britain-and-ireland",
        "dach",
        "great-britain",
        "ile-de-clipperton",
        "pitcairn-islands",
        "sea",
        "us-midwest",
        "us-northeast",
        "us-pacific",
        "us-south",
        "us-west",
    }
)

# Approximate raw .osm.pbf sizes (MB) for large regions so we drill down cleanly BEFORE HTTP HEAD calls
APPROX_LARGE_PBF_MB: dict[str, float] = {
    "us": 10500.0,
    "germany": 4200.0,
    "france": 4100.0,
    "russia": 3600.0,
    "canada": 3300.0,
    "poland": 1950.0,
    "italy": 1850.0,
    "united-kingdom": 1850.0,
    "japan": 1800.0,
    "brazil": 1750.0,
    "india": 1600.0,
    "england": 1520.0,
    "china": 1450.0,
    "netherlands": 1350.0,
    "spain": 1250.0,
    "us/california": 1150.0,
    "australia": 1100.0,
    "czech-republic": 820.0,
    "bayern": 790.0,
    "nordrhein-westfalen": 760.0,
    "baden-wuerttemberg": 560.0,
    "niedersachsen": 520.0,
    "kanto": 520.0,
    "norcal": 460.0,
    "socal": 460.0,
    "portugal": 280.0,
    "karlsruhe-regbez": 135.0,
    "luxembourg": 40.0,
}

# Rich geographic anchor text for high-value Geofabrik sub-regions (improves StreetCLIP drilldown!)
SUBREGION_PROMPT_HINTS: dict[str, str] = {
    "norcal": "Northern California, San Francisco Bay Area, San Jose, Oakland, Sacramento",
    "socal": "Southern California, Los Angeles, San Diego, Orange County",
    "baden-wuerttemberg": "Baden-Württemberg, Stuttgart, Karlsruhe, Freiburg, Mannheim",
    "karlsruhe-regbez": "Karlsruhe, Pforzheim, Baden-Baden, Baden-Württemberg",
    "stuttgart-regbez": "Stuttgart, Heilbronn, Baden-Württemberg",
    "freiburg-regbez": "Freiburg, Black Forest, Baden-Württemberg",
    "tuebingen-regbez": "Tübingen, Ulm, Lake Constance, Baden-Württemberg",
    "bayern": "Bavaria, Munich, Nuremberg, Augsburg",
    "oberbayern": "Upper Bavaria, Munich",
    "nordrhein-westfalen": "North Rhine-Westphalia, Cologne, Düsseldorf, Dortmund, Essen",
    "hessen": "Hesse, Frankfurt, Wiesbaden",
    "niedersachsen": "Lower Saxony, Hanover, Braunschweig",
    "sachsen": "Saxony, Dresden, Leipzig",
    "berlin": "Berlin, Germany",
    "hamburg": "Hamburg, Germany",
    "kanto": "Kanto, Tokyo, Yokohama, Saitama, Chiba",
    "kansai": "Kansai, Osaka, Kyoto, Kobe",
    "chubu": "Chubu, Nagoya, Shizuoka",
    "hokkaido": "Hokkaido, Sapporo",
    "kyushu": "Kyushu, Fukuoka",
    "tohoku": "Tohoku, Sendai",
    "ile-de-france": "Île-de-France, Paris",
    "provence-alpes-cote-d-azur": "Provence, Marseille, Nice, Côte d'Azur",
    "auvergne-rhone-alpes": "Lyon, Grenoble, Rhône-Alpes",
    "cataluna": "Catalonia, Barcelona",
    "madrid": "Madrid, Spain",
    "andalucia": "Andalusia, Seville, Malaga",
    "nord-ovest": "North West Italy, Milan, Turin, Genoa",
    "nord-est": "North East Italy, Venice, Bologna, Verona",
    "centro": "Central Italy, Rome, Florence",
    "sud": "Southern Italy, Naples, Bari",
    "greater-london": "Greater London, Central London",
    "cheshire": "Cheshire, North West England, Chester, Warrington",
    "greater-manchester": "Greater Manchester, Manchester",
    "merseyside": "Merseyside, Liverpool",
    "west-midlands": "West Midlands, Birmingham",
    "west-yorkshire": "West Yorkshire, Leeds, Bradford",
    "surrey": "Surrey, South East England",
    "kent": "Kent, South East England",
    "scotland": "Scotland, Edinburgh, Glasgow",
    "wales": "Wales, Cardiff",
    "noord-holland": "North Holland, Amsterdam",
    "zuid-holland": "South Holland, Rotterdam, The Hague",
    "us/new-york": "New York State, New York City, Manhattan, Brooklyn",
    "us/texas": "Texas, Houston, Dallas, Austin",
    "us/florida": "Florida, Miami, Orlando, Tampa",
    "us/illinois": "Illinois, Chicago",
    "us/washington": "Washington State, Seattle",
    "us/massachusetts": "Massachusetts, Boston",
    "us/pennsylvania": "Pennsylvania, Philadelphia, Pittsburgh",
    "us/georgia": "Georgia, Atlanta",
    "us/arizona": "Arizona, Phoenix, Tucson",
    "us/colorado": "Colorado, Denver",
    "us/district-of-columbia": "Washington DC",
    "ontario": "Ontario, Toronto, Ottawa",
    "quebec": "Quebec, Montreal, Quebec City",
    "british-columbia": "British Columbia, Vancouver",
    "new-south-wales": "New South Wales, Sydney",
    "victoria": "Victoria, Melbourne",
    "queensland": "Queensland, Brisbane",
}


def sample_clean_video_frames(
    video_path: str | Path,
    n_frames: int = 8,
    max_duration_sec: float = 180.0,
) -> list[Any]:
    """Sample ``n_frames`` diverse RGB PIL images uniformly across a driving video.

    Crops out the bottom 18% (ego dashboard/hood) so the visual encoder focuses on
    road markings, signage, plates, architecture, vegetation, and sky.
    """
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return []
    try:
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps <= 0.1 or fps > 500.0:
            fps = 30.0
        max_f = min(nf - 1, int(max_duration_sec * fps)) if nf > 10 else max(1, nf - 1)
        if max_f <= 2:
            idxs = [0]
        else:
            idxs = np.linspace(
                max(0, int(0.05 * max_f)),
                max(1, int(0.95 * max_f)),
                max(1, int(n_frames)),
                dtype=int,
            ).tolist()
        imgs: list[Any] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                continue
            h, w = frame.shape[:2]
            # Crop ego-hood/dashboard bottom 18% when aspect ratio is standard/tall
            if h >= int(0.45 * w):
                frame = frame[: max(32, int(0.82 * h)), :]
            if w > 672:
                sc = 672.0 / float(w)
                frame = cv2.resize(frame, (672, max(64, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
            imgs.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return imgs
    finally:
        cap.release()


class StreetClipGeoPrior:
    """Lazy-loaded singleton StreetCLIP hierarchical worldwide geo-prior."""

    _instance: "StreetClipGeoPrior | None" = None
    _lock = threading.Lock()

    def __init__(self, model_id: str = STREETCLIP_MODEL_ID) -> None:
        self.model_id = model_id
        self.available = False
        self.device = "cpu"
        self.processor = None
        self.model = None
        self._country_ids: list[str] = []
        self._country_text_feats: Any = None
        self._sub_cache: dict[str, tuple[list[str], Any]] = {}
        self._load_error: str | None = None

    @classmethod
    def get(cls) -> "StreetClipGeoPrior":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _ensure_loaded(self) -> bool:
        if self.available:
            return True
        if self._load_error is not None:
            return False
        with self._lock:
            if self.available:
                return True
            try:
                import torch
                from transformers import AutoModel, AutoProcessor

                if torch.cuda.is_available():
                    self.device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"

                self.processor = AutoProcessor.from_pretrained(self.model_id)
                self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
                self.available = True
                logger.info("Loaded Stage 0 Geo-Prior %s on %s", self.model_id, self.device)
                return True
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("Stage 0 Geo-Prior %s unavailable: %s", self.model_id, exc)
                return False

    def _encode_texts(self, prompts: list[str]) -> Any:
        import torch

        assert self.processor is not None and self.model is not None
        feats_chunks = []
        use_amp = self.device == "cuda"
        with torch.inference_mode():
            for s in range(0, len(prompts), 64):
                batch = prompts[s : s + 64]
                inp = self.processor(text=batch, padding=True, truncation=True, return_tensors="pt").to(self.device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    feat = self.model.get_text_features(**inp)
                if not isinstance(feat, torch.Tensor):
                    feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
                feat = feat.float()
                feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                feats_chunks.append(feat)
        return torch.cat(feats_chunks, dim=0)

    def _encode_images(self, pil_images: list[Any]) -> Any:
        import torch

        assert self.processor is not None and self.model is not None
        use_amp = self.device == "cuda"
        with torch.inference_mode():
            inp = self.processor(images=pil_images, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                feat = self.model.get_image_features(**inp)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
            feat = feat.float()
            feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            return feat

    def _build_country_index(self, catalog: GeofabrikCatalog) -> tuple[list[str], Any]:
        if self._country_text_feats is not None and self._country_ids:
            return self._country_ids, self._country_text_feats

        roots = [r["id"] for r in catalog.regions.values() if not r["parent"]]
        cids: list[str] = []
        prompts_a: list[str] = []
        prompts_b: list[str] = []

        for rt in sorted(roots):
            if rt == "antarctica":
                continue
            if rt == "russia":
                cids.append("russia")
                prompts_a.append("A street-level driving photo in Russia")
                prompts_b.append("Driving on a road in Russia")
                continue
            for cid in sorted(catalog.children.get(rt, [])):
                if cid in EXCLUDED_BUNDLE_IDS:
                    continue
                rec = catalog.regions.get(cid)
                if not rec:
                    continue
                cname = rec["name"]
                if cid == "us":
                    cname = "United States"
                elif cid == "united-kingdom":
                    cname = "United Kingdom"
                cids.append(cid)
                prompts_a.append(f"A street-level driving photo in {cname}")
                prompts_b.append(f"Driving on a road in {cname}")

        fa = self._encode_texts(prompts_a)
        fb = self._encode_texts(prompts_b)
        feat = 0.65 * fa + 0.35 * fb
        feat = feat / feat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self._country_ids = cids
        self._country_text_feats = feat
        return cids, feat

    def _get_subregion_feats(self, parent_id: str, catalog: GeofabrikCatalog) -> tuple[list[str], Any]:
        if parent_id in self._sub_cache:
            return self._sub_cache[parent_id]

        parent_rec = catalog.regions.get(parent_id) or {}
        parent_name = parent_rec.get("name", parent_id)
        if parent_id == "us":
            parent_name = "United States"
        elif parent_id == "united-kingdom":
            parent_name = "United Kingdom"

        child_ids = [
            cid
            for cid in sorted(catalog.children.get(parent_id, []))
            if cid not in EXCLUDED_BUNDLE_IDS and cid not in ("bermuda", "falklands")
        ]
        if not child_ids:
            return [], None

        prompts = []
        for cid in child_ids:
            rec = catalog.regions[cid]
            hint = SUBREGION_PROMPT_HINTS.get(cid) or f"{rec['name']}, {parent_name}"
            prompts.append(f"A street-level driving photo in {hint}")

        feat = self._encode_texts(prompts)
        self._sub_cache[parent_id] = (child_ids, feat)
        return child_ids, feat

    def rank_regions_for_video(
        self,
        video_path: str | Path,
        storage_tier: str = "balanced",
        driving_side_clue: str | None = None,
        region_hint: str | None = None,
        shards_dir: Path = DEFAULT_SHARDS_DIR,
        max_regions: int | None = None,
        n_frames: int = 8,
    ) -> dict[str, Any]:
        """Rank worldwide Geofabrik searchable regions for ``video_path``.

        Returns a structured summary with ``top_countries`` and size-aware
        ``ranked_regions`` ready for streaming Auto Discovery.
        """
        t0 = time.perf_counter()
        tier_cfg = STORAGE_TIERS.get(str(storage_tier or "balanced").strip().lower(), STORAGE_TIERS["balanced"])
        max_pbf_mb = float(tier_cfg["max_pbf_mb"])
        limit_regions = int(max_regions or tier_cfg["max_regions"])
        catalog = get_catalog()
        installed_ids = {s["shard_id"] for s in list_compiled_shards(shards_dir)}

        ds_filter = (
            str(driving_side_clue).strip().upper()
            if driving_side_clue and str(driving_side_clue).strip().upper() in ("LHT", "RHT")
            else None
        )
        hint_clean = str(region_hint or "").strip()

        # Check if user explicitly narrowed to a specific Geofabrik region or continent
        hint_match_ids: set[str] = set()
        if hint_clean:
            direct = catalog.get(hint_clean)
            if direct:
                hint_match_ids.add(direct["id"])
            else:
                for m in catalog.search(hint_clean, driving_side=ds_filter, limit=8):
                    hint_match_ids.add(m["id"])

        imgs = sample_clean_video_frames(video_path, n_frames=n_frames)
        if not imgs or not self._ensure_loaded():
            # Graceful fallback if StreetCLIP unavailable (rank installed shards + hint matches)
            fallback_regions = self._fallback_rank(catalog, installed_ids, ds_filter, hint_match_ids, max_pbf_mb, limit_regions)
            return {
                "model_id": self.model_id,
                "available": False,
                "device": self.device,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "storage_tier": tier_cfg["id"],
                "driving_side_cue": ds_filter,
                "region_hint": hint_clean or None,
                "top_countries": [],
                "ranked_regions": fallback_regions,
            }

        import torch

        cids, c_feats = self._build_country_index(catalog)
        img_feats = self._encode_images(imgs)

        # Level 1: Country scores
        raw_logits = (img_feats @ c_feats.T).mean(dim=0).cpu().numpy().astype(np.float64)
        logit_scale = 38.0
        if self.model is not None and hasattr(self.model, "logit_scale"):
            try:
                logit_scale = min(float(self.model.logit_scale.exp().item()), 48.0)
            except Exception:
                logit_scale = 38.0

        adj_logits = raw_logits * logit_scale
        for idx, cid in enumerate(cids):
            rec = catalog.regions[cid]
            if ds_filter:
                if rec["driving_side"] == ds_filter:
                    adj_logits[idx] += 1.4
                else:
                    adj_logits[idx] -= 3.5
            if hint_match_ids:
                if cid in hint_match_ids or (rec.get("parent") in hint_match_ids):
                    adj_logits[idx] += 8.0
                else:
                    # Check if any hinted region is a descendant of this country
                    for hid in hint_match_ids:
                        cur = catalog.regions.get(hid, {}).get("parent")
                        depth = 0
                        while cur and depth < 4:
                            if cur == cid:
                                adj_logits[idx] += 8.0
                                break
                            cur = catalog.regions.get(cur, {}).get("parent")
                            depth += 1

        adj_logits -= np.max(adj_logits)
        probs = np.exp(adj_logits)
        probs /= max(float(np.sum(probs)), 1e-12)
        order = np.argsort(-probs)

        top_countries: list[dict[str, Any]] = []
        for k in order[:8]:
            cid = cids[int(k)]
            rec = catalog.regions[cid]
            top_countries.append(
                {
                    "id": cid,
                    "name": rec["name"],
                    "prob_pct": round(float(probs[int(k)]) * 100.0, 1),
                    "driving_side": rec["driving_side"],
                    "cached": cid in installed_ids,
                }
            )

        # Level 2: Hierarchical drilldown respecting storage tier's max_pbf_mb!
        candidates: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _add_candidate(rid: str, score: float, country_id: str, country_name: str, is_sub: bool) -> None:
            if rid in seen_ids or rid in EXCLUDED_BUNDLE_IDS:
                return
            rec = catalog.regions.get(rid)
            if not rec:
                return
            est_mb = APPROX_LARGE_PBF_MB.get(rid)
            seen_ids.add(rid)
            candidates.append(
                {
                    "region_id": rid,
                    "name": rec["name"],
                    "country_id": country_id,
                    "country_name": country_name,
                    "prob_pct": round(min(99.9, score * 100.0), 1),
                    "raw_score": float(score),
                    "driving_side": rec["driving_side"],
                    "cached": rid in installed_ids,
                    "est_pbf_mb": est_mb,
                    "is_subregion": is_sub,
                }
            )

        def _drill(parent_id: str, parent_prob: float, country_id: str, country_name: str, depth: int = 0) -> None:
            children = [
                c
                for c in catalog.children.get(parent_id, [])
                if c not in EXCLUDED_BUNDLE_IDS and c not in ("bermuda", "falklands")
            ]
            est_mb = APPROX_LARGE_PBF_MB.get(parent_id, 200.0)
            # Drill down if: (a) parent exceeds tier PBF cap and has children, OR
            # (b) parent is a major multi-region country (> 900 MB) and not already cached!
            must_drill = bool(children) and (
                (est_mb > max_pbf_mb)
                or (depth == 0 and est_mb > 900.0 and parent_id not in installed_ids)
            )
            if not must_drill:
                _add_candidate(parent_id, parent_prob, country_id, country_name, is_sub=(depth > 0))
                return

            sub_ids, sub_feats = self._get_subregion_feats(parent_id, catalog)
            if not sub_ids or sub_feats is None:
                _add_candidate(parent_id, parent_prob, country_id, country_name, is_sub=(depth > 0))
                return

            s_logits = (img_feats @ sub_feats.T).mean(dim=0).cpu().numpy().astype(np.float64) * logit_scale
            # Boost any explicitly hinted sub-region
            if hint_match_ids:
                for si, sid in enumerate(sub_ids):
                    if sid in hint_match_ids:
                        s_logits[si] += 8.0
            s_logits -= np.max(s_logits)
            s_probs = np.exp(s_logits)
            s_probs /= max(float(np.sum(s_probs)), 1e-12)
            s_order = np.argsort(-s_probs)

            # Expand top sub-regions (more for rank #1 country, fewer for lower-ranked countries)
            n_expand = 3 if depth == 0 and parent_prob >= 0.12 else (2 if depth == 0 else 2)
            if parent_id == "england" and max_pbf_mb < 1500.0:
                n_expand = 5  # Counties are tiny (~35 MB), explore top 5 in Lean mode

            s_max = max(float(np.max(s_probs)), 1e-9)
            for rank_in_parent, sk in enumerate(s_order[:n_expand]):
                sid = sub_ids[int(sk)]
                rel_p = float(s_probs[int(sk)]) / s_max
                # Prevent 16-state / 50-state probability dilution from ranking the #1 state of the
                # #1 country below tiny unsplit leaf countries (e.g. Liechtenstein / Luxembourg)!
                decay = 0.96 * (0.82 ** rank_in_parent)
                sp = parent_prob * decay * (0.65 + 0.35 * rel_p)
                sub_est = APPROX_LARGE_PBF_MB.get(sid, 200.0)
                sub_children = [c for c in catalog.children.get(sid, []) if c not in EXCLUDED_BUNDLE_IDS]
                if sub_children and (sub_est > max_pbf_mb or (sid == "us/california") or (sid == "baden-wuerttemberg" and max_pbf_mb <= 700.0 and any(c in installed_ids for c in sub_children))):
                    _drill(sid, sp, country_id, country_name, depth=depth + 1)
                else:
                    _add_candidate(sid, sp, country_id, country_name, is_sub=True)

        # If user explicitly named a leaf region, put it first!
        for hid in hint_match_ids:
            hrec = catalog.regions.get(hid)
            if hrec and not catalog.children.get(hid):
                _add_candidate(hid, 0.99, hid, hrec["name"], is_sub=False)

        # Drill top 6 visual countries
        for rank_idx, k in enumerate(order[:6]):
            cid = cids[int(k)]
            cprob = float(probs[int(k)])
            if rank_idx >= 3 and cprob < 0.025:
                break
            crec = catalog.regions[cid]
            _drill(cid, cprob, cid, crec["name"], depth=0)

        # Sort by combined probability (with slight tie-break preference for already-cached shards)
        candidates.sort(key=lambda r: (r["raw_score"] * (1.08 if r["cached"] else 1.0)), reverse=True)
        ranked = candidates[:limit_regions]
        for r in ranked:
            r.pop("raw_score", None)

        return {
            "model_id": self.model_id,
            "available": True,
            "device": self.device,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "storage_tier": tier_cfg["id"],
            "driving_side_cue": ds_filter,
            "region_hint": hint_clean or None,
            "top_countries": top_countries,
            "ranked_regions": ranked,
        }

    def _fallback_rank(
        self,
        catalog: GeofabrikCatalog,
        installed_ids: set[str],
        ds_filter: str | None,
        hint_match_ids: set[str],
        max_pbf_mb: float,
        limit_regions: int,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rid in list(hint_match_ids) + sorted(installed_ids):
            if rid in seen or rid not in catalog.regions:
                continue
            rec = catalog.regions[rid]
            if ds_filter and rec["driving_side"] != ds_filter:
                continue
            seen.add(rid)
            out.append(
                {
                    "region_id": rid,
                    "name": rec["name"],
                    "country_id": rid,
                    "country_name": rec["name"],
                    "prob_pct": 0.0,
                    "driving_side": rec["driving_side"],
                    "cached": rid in installed_ids,
                    "est_pbf_mb": APPROX_LARGE_PBF_MB.get(rid),
                    "is_subregion": False,
                }
            )
            if len(out) >= limit_regions:
                break
        return out
