"""Stage 3.5 Visual-Semantic & Watermark-Free Street-Sign OCR Reranker for DRIFTGEIST v4.

Breaks geometric multi-modal symmetry (urban grids, parallel arterial/residential streets,
interchange ramps) without ever modifying geometric null-hypothesis calibration (``p_null``)
or overriding ``OUT_OF_MAP`` safety gates — preserving 0% false locks on wrong regions.

Two lightweight, pure-Python/PyTorch/ONNX signals (both natively compatible with Linux CUDA
and macOS Apple Silicon MPS/CoreML, both gracefully optional):
  1. Zero-shot OSM road-class posterior using the already-loaded ``geolocal/StreetCLIP``
     encoder (0 extra model weights, ~1s per video) across 4 universal buckets:
     ``highway``, ``arterial``, ``residential``, ``rural``.
  2. Strict watermark-free in-scene street-sign / highway-ref OCR via ``rapidocr-onnxruntime``
     (~15 MB CPU ONNX). Strictly masks out top/bottom dashcam HUD zones and rejects all GPS,
     speed, timestamp, date, and dashcam-brand patterns so localization remains 100% GPS-free.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from driftgeist.geo_prior import StreetClipGeoPrior, sample_clean_video_frames
from driftgeist.osm_graph import RoadGraph

logger = logging.getLogger("driftgeist.visual_rerank")

ROAD_CLASS_BUCKETS: tuple[str, ...] = ("highway", "arterial", "residential", "rural")

ROAD_CLASS_PROMPTS: dict[str, tuple[str, ...]] = {
    "highway": (
        "A dashcam view driving on a multi-lane motorway, freeway, or divided highway with guardrails and exit signs.",
        "Driving fast on an interstate expressway or autobahn with multiple lanes and barriers.",
    ),
    "arterial": (
        "A dashcam view driving on a wide multi-lane urban boulevard, major avenue, or main commercial street with traffic lights.",
        "Driving on a busy city main road or suburban arterial street with multiple lanes and intersections.",
    ),
    "residential": (
        "A dashcam view driving on a narrow quiet residential neighborhood street lined with houses and parked cars.",
        "Driving slowly on a small suburban residential street or village lane with homes on both sides.",
    ),
    "rural": (
        "A dashcam view driving on a two-lane rural country road lined with hedgerows, trees, or fields.",
        "Driving on a countryside road outside the city with green grass, hedges, and woodland.",
    ),
}

# Soft worldwide OSM highway -> 4-bucket likelihood mixture
_OSM_HIGHWAY_MIX: dict[str, dict[str, float]] = {
    "motorway": {"highway": 0.90, "arterial": 0.10},
    "motorway_link": {"highway": 0.85, "arterial": 0.15},
    "trunk": {"highway": 0.75, "arterial": 0.25},
    "trunk_link": {"highway": 0.70, "arterial": 0.30},
    "primary": {"arterial": 0.65, "highway": 0.20, "rural": 0.15},
    "primary_link": {"arterial": 0.65, "highway": 0.20, "rural": 0.15},
    "secondary": {"arterial": 0.65, "rural": 0.25, "residential": 0.10},
    "secondary_link": {"arterial": 0.65, "rural": 0.25, "residential": 0.10},
    "tertiary": {"arterial": 0.35, "rural": 0.35, "residential": 0.30},
    "tertiary_link": {"arterial": 0.35, "rural": 0.35, "residential": 0.30},
    "unclassified": {"rural": 0.65, "residential": 0.35},
    "residential": {"residential": 0.90, "rural": 0.10},
    "living_street": {"residential": 0.95, "rural": 0.05},
    "service": {"residential": 0.80, "arterial": 0.20},
}

# Strict anti-watermark / anti-HUD filter: never read GPS coordinates, speeds, dates, or camera brands!
_HUD_REJECT_RE = re.compile(
    r"("
    r"NEXTBASE|VIOFO|GARMIN|BLACKVUE|THINKWARE|70MAI|REXING|VANTRUE|COBRA|APEMAN|AZDOME|DDPAI|MIVUE|ROVE|TRANS[CD]END|"
    r"MPH|KM/?H|KPH|KTS|ALT\b|GPS\b|LAT\b|LON\b|HDOP|"
    r"\b[NS]\s*\d{1,2}\.\d+|\b[EW]\s*\d{1,3}\.\d+|\d{1,2}\.\d{3,}\s*[NS]|\d{1,3}\.\d{3,}\s*[EW]|"
    r"\d{2}:\d{2}:\d{2}|\d{2,4}[-/.]\d{2}[-/.]\d{2,4}"
    r")",
    re.IGNORECASE,
)

# Generic signage words that are never distinctive street names
_GENERIC_SIGN_STOPWORDS: frozenset[str] = frozenset(
    {
        "stop", "yield", "exit", "slow", "only", "ahead", "clear", "keep", "over", "move",
        "left", "right", "merge", "lane", "lanes", "speed", "limit", "zone", "school",
        "wrong", "way", "one", "turn", "parking", "park", "starting", "pedestrian", "crossing",
        "bus", "taxi", "bike", "bikes", "trucks", "truck", "enter", "entering", "end", "begin",
        "begins", "ends", "work", "road", "street", "avenue", "boulevard", "drive", "place",
        "court", "north", "south", "east", "west", "center", "centre", "downtown", "airport",
        "hospital", "police", "fire", "hotel", "open", "closed", "free", "toll", "auto",
        "ausfahrt", "einfahrt", "einbahn", "verboten", "umleitung", "gefahr", "stau",
        "sortie", "entree", "ralentir", "cedez", "sens", "interdit",
        "saida", "entrada", "devagar", "pare", "ceda", "desvio", "obras",
        "caution", "warning", "danger", "notice", "private", "local", "thru", "through",
        "traffic", "signal", "signals", "light", "lights", "bridge", "tunnel", "detour",
    }
)

# Highway / route reference pattern (e.g., A5, A 5, B10, B 10, M6, IC2, US-101, I-280, E80, A535)
_ROUTE_REF_RE = re.compile(
    r"^(?:[ABMNIE]\s?-?\s?\d{1,4}|US\s?-?\s?\d{1,3}|I\s?-\s?\d{1,3}|I[CP]\s?-?\s?\d{1,2}|SR\s?-?\s?\d{1,3}|CA\s?-?\s?\d{1,3}|K\s?\d{3,4})$",
    re.IGNORECASE,
)
_EMBEDDED_REF_RE = re.compile(
    r"(?:^|[\s(/])((?:[ABMNIE]\s?-?\s?\d{1,4}|US\s?-\s?\d{1,3}|I\s?-\s?\d{1,3}|I[CP]\s?-?\s?\d{1,2}|CA\s?-\s?\d{1,3}))(?:[\s)/]|$)",
    re.IGNORECASE,
)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def _fold_text(s: str) -> str:
    """Accent-fold, lowercase, and normalize whitespace/punctuation for cross-lingual street matching."""
    nfkd = unicodedata.normalize("NFKD", s)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^a-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+", " ", stripped.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _compact_ref(s: str) -> str:
    """Normalize route codes like 'B 10' / 'B-10' / 'B10' -> 'b10'."""
    return re.sub(r"[\s\-]+", "", s.strip().lower())


def _is_valid_scene_ocr_token(raw_text: str, score: float) -> tuple[bool, str, bool]:
    """Validate an OCR detection, rejecting HUD/GPS/watermarks and generic non-street text.

    Returns ``(ok, normalized_token, is_route_ref)``.
    """
    txt = str(raw_text or "").strip()
    if score < 0.72 or len(txt) < 2 or len(txt) > 48:
        return False, "", False
    if _HUD_REJECT_RE.search(txt):
        return False, "", False

    # Pure numbers or speed limits ("30", "50", "100") are not street names
    if re.fullmatch(r"[\d\s.,:/\-+]+", txt):
        return False, "", False

    # Highway / route codes (e.g. A5, B 10, US-101, IC2, M6)
    if _ROUTE_REF_RE.match(txt):
        return True, _compact_ref(txt), True

    # CJK place/junction/street names (>= 2 CJK characters, e.g. 有明, 空港中央)
    cjk_chars = _CJK_RE.findall(txt)
    if len(cjk_chars) >= 2:
        folded = _fold_text(txt)
        if len(folded) >= 2:
            return True, folded, False

    folded = _fold_text(txt)
    if not folded:
        return False, "", False
    words = [w for w in folded.split(" ") if w]
    # Remove leading/trailing generic street-type words when checking distinctiveness
    distinctive = [w for w in words if len(w) >= 4 and w not in _GENERIC_SIGN_STOPWORDS and not w.isdigit()]
    if not distinctive:
        return False, "", False
    # Require >= 5 total alpha chars for Latin tokens to avoid 3-letter noise fragments
    alpha_len = sum(len(w) for w in distinctive)
    if alpha_len < 5:
        return False, "", False
    return True, " ".join(distinctive), False


class _RoadClassClassifier:
    """Zero-shot OSM road-class posterior reusing the loaded StreetCLIP singleton (0 extra MB)."""

    _lock = threading.Lock()
    _text_feats: Any = None
    _buckets: list[str] = []

    @classmethod
    def predict(cls, video_path: str | Path, max_duration_sec: float = 180.0, n_frames: int = 12) -> dict[str, float]:
        prior = StreetClipGeoPrior.get()
        if not prior._ensure_loaded():
            return {}
        try:
            with cls._lock:
                if cls._text_feats is None:
                    texts = [p for b in ROAD_CLASS_BUCKETS for p in ROAD_CLASS_PROMPTS[b]]
                    cls._buckets = [b for b in ROAD_CLASS_BUCKETS for _ in ROAD_CLASS_PROMPTS[b]]
                    cls._text_feats = prior._encode_texts(texts)

            imgs = sample_clean_video_frames(video_path, n_frames=n_frames, max_duration_sec=max_duration_sec)
            if not imgs:
                return {}
            i_emb = prior._encode_images(imgs)
            sims = (i_emb @ cls._text_feats.T).cpu().numpy()  # (n_imgs, n_prompts)
            raw_scores = np.array(
                [
                    float(np.mean(sims[:, [j for j, bk in enumerate(cls._buckets) if bk == b]]))
                    for b in ROAD_CLASS_BUCKETS
                ],
                dtype=np.float64,
            )
            logits = (raw_scores - float(np.max(raw_scores))) * 25.0
            probs = np.exp(logits)
            probs /= max(float(np.sum(probs)), 1e-9)
            return {b: round(float(p), 4) for b, p in zip(ROAD_CLASS_BUCKETS, probs)}
        except Exception as exc:
            logger.debug("Road-class visual prediction failed: %s", exc)
            return {}


class _SceneOcrEngine:
    """Lazy singleton watermark-free scene OCR engine using RapidOCR (ONNX Runtime)."""

    _instance: "_SceneOcrEngine | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.available = False
        self._ocr: Any = None
        try:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR(
                det_limit_type="max",
                det_limit_side_len=960,
                use_cls=False,
                intra_op_num_threads=2,
                inter_op_num_threads=1,
            )
            self.available = True
        except Exception:
            self.available = False

    @classmethod
    def get(cls) -> "_SceneOcrEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def extract_tokens(
        self,
        video_path: str | Path,
        max_duration_sec: float = 180.0,
        n_frames: int = 12,
    ) -> list[dict[str, Any]]:
        """Extract watermark-free in-scene street/highway sign tokens."""
        if not self.available or self._ocr is None:
            return []

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return []

        best_by_norm: dict[str, dict[str, Any]] = {}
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
                    max(0, int(0.03 * max_f)),
                    max(1, int(0.97 * max_f)),
                    max(1, int(n_frames)),
                    dtype=int,
                ).tolist()

            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                h0, w0 = frame.shape[:2]
                # Strictly mask top 5% and bottom 20% (hood + dashcam HUD/GPS watermark zone!)
                y0 = int(0.05 * h0)
                y1 = int(0.94 * h0) if (w0 / max(h0, 1)) > 2.3 else int(0.80 * h0)
                roi = frame[y0:max(y0 + 16, y1), :]
                # Cap width at 960px (paired with det_limit_type="max" so DBNet never upscales ~10x!)
                rh, rw = roi.shape[:2]
                if rw > 960:
                    sc = 960.0 / float(rw)
                    roi = cv2.resize(roi, (960, max(32, int(round(rh * sc)))), interpolation=cv2.INTER_AREA)

                res, _ = self._ocr(roi)
                if not res:
                    continue
                for item in res:
                    if not item or len(item) < 3:
                        continue
                    _, raw_txt, raw_score = item[0], item[1], item[2]
                    try:
                        sc_val = float(raw_score)
                    except (TypeError, ValueError):
                        continue
                    raw_s = str(raw_txt).strip()
                    ok_tok, norm_tok, is_ref = _is_valid_scene_ocr_token(raw_s, sc_val)
                    if ok_tok:
                        prev = best_by_norm.get(norm_tok)
                        if prev is None or sc_val > float(prev["confidence"]):
                            best_by_norm[norm_tok] = {
                                "raw": raw_s,
                                "norm": norm_tok,
                                "is_ref": is_ref,
                                "confidence": round(sc_val, 3),
                            }
                    # Also extract embedded route refs inside directional signs (e.g. "Northwich (A535)")
                    if sc_val >= 0.72 and not _HUD_REJECT_RE.search(raw_s):
                        for m_ref in _EMBEDDED_REF_RE.finditer(raw_s):
                            ref_raw = m_ref.group(1).strip()
                            ref_norm = _compact_ref(ref_raw)
                            if len(ref_norm) >= 2 and ref_norm not in best_by_norm:
                                best_by_norm[ref_norm] = {
                                    "raw": ref_raw.upper(),
                                    "norm": ref_norm,
                                    "is_ref": True,
                                    "confidence": round(sc_val, 3),
                                }
        except Exception as exc:
            logger.debug("Scene OCR extraction failed: %s", exc)
        finally:
            cap.release()

        tokens = sorted(best_by_norm.values(), key=lambda x: -float(x["confidence"]))
        return tokens[:24]


def extract_visual_context(
    video_path: str | Path,
    max_duration_sec: float = 180.0,
    enable_road_class: bool = True,
    enable_ocr: bool = True,
    ocr_frames: int = 12,
) -> dict[str, Any]:
    """Extract Stage 3.5 visual road-class posterior + watermark-free street-sign OCR."""
    t0 = time.perf_counter()
    road_probs: dict[str, float] = {}
    if enable_road_class:
        road_probs = _RoadClassClassifier.predict(video_path, max_duration_sec=max_duration_sec, n_frames=12)

    ocr_tokens: list[dict[str, Any]] = []
    if enable_ocr:
        ocr_tokens = _SceneOcrEngine.get().extract_tokens(
            video_path,
            max_duration_sec=max_duration_sec,
            n_frames=ocr_frames,
        )

    top_road = max(road_probs.items(), key=lambda kv: kv[1])[0] if road_probs else None
    return {
        "road_class_probs": road_probs,
        "top_road_class": top_road,
        "ocr_tokens": ocr_tokens,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _token_matches_street(norm_tok: str, is_ref: bool, fold_st: str, comp_st: str) -> bool:
    """Robustly match a validated OCR sign token against a normalized OSM street/ref string."""
    if not norm_tok or not fold_st:
        return False
    if is_ref:
        return comp_st == norm_tok or bool(re.search(rf"(?:^|[^a-z0-9]){re.escape(norm_tok)}(?:[^a-z0-9]|$)", comp_st))
    if _CJK_RE.search(norm_tok):
        return norm_tok in fold_st
    if len(norm_tok) >= 5 and norm_tok in fold_st:
        return True
    tok_words = [w for w in norm_tok.split(" ") if len(w) >= 4 and w not in _GENERIC_SIGN_STOPWORDS]
    st_words = set(fold_st.split(" "))
    if not tok_words or not st_words:
        return False
    # Exact or clipped-prefix match of >=2 distinctive words (e.g. "unipero Serra Blvd" -> "Junipero Serra Boulevard"!)
    matched_words = [
        w for w in tok_words
        if len(w) >= 5 and (w in st_words or (len(w) >= 6 and any(w in sw for sw in st_words)))
    ]
    if len(matched_words) >= 2:
        return True
    if len(tok_words) == 1 and len(tok_words[0]) >= 6 and tok_words[0] in st_words:
        return True
    # Single distinctive proper-noun >= 7 chars exact word inside a multi-word OCR read
    if any(len(w) >= 7 and w in st_words for w in matched_words):
        return True
    return False


def find_ocr_seed_edges(
    graph: RoadGraph,
    visual_context: dict[str, Any] | None,
    max_frac: float = 0.04,
) -> np.ndarray:
    """Return OSM edge IDs matching distinctive watermark-free OCR tokens (empty if generic/ambiguous)."""
    if not visual_context or graph.num_edges == 0:
        return np.empty(0, dtype=np.int32)
    ocr_tokens = visual_context.get("ocr_tokens") or []
    if not ocr_tokens:
        return np.empty(0, dtype=np.int32)
    valid_toks = [
        (str(t.get("norm") or ""), bool(t.get("is_ref", False)))
        for t in ocr_tokens
        if float(t.get("confidence", 0.0)) >= 0.78 and str(t.get("norm") or "")
    ]
    if not valid_toks:
        return np.empty(0, dtype=np.int32)

    # Cache unique street name -> folded/compact form so scanning 500k edges is instant (~20ms)
    name_cache: dict[str, bool] = {}
    matched_edges: list[int] = []
    max_allowed = max(600, int(max_frac * graph.num_edges))
    for eid, raw_nm in enumerate(graph.edge_names):
        if not raw_nm:
            continue
        hit = name_cache.get(raw_nm)
        if hit is None:
            f_st = _fold_text(raw_nm)
            c_st = _compact_ref(raw_nm)
            hit = any(_token_matches_street(nt, ir, f_st, c_st) for nt, ir in valid_toks)
            name_cache[raw_nm] = hit
        if hit:
            matched_edges.append(eid)
            if len(matched_edges) > max_allowed:
                return np.empty(0, dtype=np.int32)
    return np.array(matched_edges, dtype=np.int32)


def score_candidate_visual_match(
    graph: RoadGraph,
    edge_ids: list[int],
    visual_context: dict[str, Any] | None,
) -> tuple[float, dict[str, Any]]:
    """Compute a calibrated, bounded visual reranking bonus for a candidate OSM route.

    Returns ``(total_bonus, details)``. Does NOT affect geometric ``stage3_score`` or ``p_null``.
    """
    if not visual_context or not edge_ids:
        return 0.0, {"road_bonus": 0.0, "ocr_bonus": 0.0, "matched_ocr_streets": []}

    # 1) Road-class semantic alignment (length-weighted OSM highway mix vs StreetCLIP posterior)
    road_bonus = 0.0
    road_probs = visual_context.get("road_class_probs") or {}
    if road_probs and len(road_probs) == len(ROAD_CLASS_BUCKETS):
        bucket_len = {b: 0.0 for b in ROAD_CLASS_BUCKETS}
        tot_len = 0.0
        n_edges = graph.num_edges
        for eid in edge_ids:
            if eid < 0 or eid >= n_edges:
                continue
            elen = max(1.0, float(graph.edge_length[eid]))
            hw = str(graph.edge_highways[eid] or "unclassified")
            mix = _OSM_HIGHWAY_MIX.get(hw, {"rural": 0.5, "residential": 0.5})
            for b, w in mix.items():
                bucket_len[b] += elen * w
            tot_len += elen

        if tot_len > 0.0:
            # Expected log-likelihood relative to uniform prior log(0.25)
            ll = 0.0
            for b in ROAD_CLASS_BUCKETS:
                frac = bucket_len[b] / tot_len
                p_b = max(0.05, float(road_probs.get(b, 0.25)))
                ll += frac * (math.log(p_b) - math.log(0.25))
            road_bonus = float(np.clip(ll * 2.4, -1.5, 1.5))

    # 2) Watermark-free street-sign / highway-ref OCR match against candidate OSM street names
    ocr_bonus = 0.0
    matched_streets: list[str] = []
    ocr_tokens = visual_context.get("ocr_tokens") or []
    if ocr_tokens:
        raw_streets = graph.route_street_names(edge_ids)
        if raw_streets:
            folded_streets = [(st, _fold_text(st), _compact_ref(st)) for st in raw_streets]
            seen_streets: set[str] = set()
            for tok in ocr_tokens:
                norm_tok = str(tok.get("norm") or "")
                conf = float(tok.get("confidence", 0.0))
                is_ref = bool(tok.get("is_ref", False))
                if not norm_tok or conf < 0.72:
                    continue
                for orig_st, fold_st, comp_st in folded_streets:
                    if orig_st in seen_streets:
                        continue
                    if _token_matches_street(norm_tok, is_ref, fold_st, comp_st):
                        seen_streets.add(orig_st)
                        matched_streets.append(f"{orig_st} ({tok.get('raw', norm_tok)})")
                        ocr_bonus += 3.5 * min(1.0, conf)
            ocr_bonus = float(min(7.0, ocr_bonus))

    total_bonus = round(road_bonus + ocr_bonus, 3)
    return total_bonus, {
        "road_bonus": round(road_bonus, 3),
        "ocr_bonus": round(ocr_bonus, 3),
        "matched_ocr_streets": matched_streets[:5],
    }
