/* ==========================================================================
   DRIFTGEIST — Trajectory Geolocation Workbench client (API v2)

   Endpoints:
     GET  /api/status              host, capabilities, active map, inventory, storage
     GET  /api/clues/search        geocode + Geofabrik catalog footprint preview
     POST /api/map/load            city extract | cached map | region shard
     POST /api/storage/prune       LRU cache hygiene
     POST /api/locate-video        multipart video geolocation (fail-closed privacy)
     POST /api/stress-test         blind route benchmark with ground truth
     GET  /api/benchmarks/samples  local reference clip manifest
     POST /api/benchmarks/run-sample  1-click reference clip solve (+ GT evaluation)
     GET  /api/video/{job_id}      blurred preview (served via <video src>)
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------------
  // Constants
  // ------------------------------------------------------------------------
  const WORLD_VIEW = { center: [12, 28], zoom: 1.35 };
  const SYM_SCORE_DELTA = 2.6; // backend MULTI_MODAL_SYMMETRY score window
  const CUTOFF_SPREAD_M = 260; // backend anonymity cutoff spread threshold
  const COMPILE_CAP_MB = 950; // backend raw PBF safety cap
  const VIDEO_EXTS = [".mp4", ".mov", ".webm", ".mkv"];
  const RESULT_FIT_PAD = 64; // px padding when framing a solved route
  const BASEMAP_PREF_KEY = "driftgeist.basemap";

  // Basemaps: keyless OpenFreeMap dark vector style; Esri Dark Gray Canvas raster fallback
  // (graticule underneath as last resort); Esri World Imagery as the toggleable satellite layer.
  const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services";
  const BASEMAP = {
    vectorStyle: "https://tiles.openfreemap.org/styles/dark",
    darkBase: `${ESRI}/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}`,
    darkRef: `${ESRI}/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}`,
    imagery: `${ESRI}/World_Imagery/MapServer/tile/{z}/{y}/{x}`,
    styleTimeoutMs: 8000,
    darkAttribution:
      'Tiles &copy; <a href="https://www.esri.com/" target="_blank" rel="noopener">Esri</a> — Esri, HERE, Garmin, &copy; OpenStreetMap contributors',
    imageryAttribution:
      'Imagery &copy; <a href="https://www.esri.com/" target="_blank" rel="noopener">Esri</a> — Maxar, Earthstar Geographics, GIS User Community',
  };
  const OVERLAY_SOURCES = ["area", "pick", "alt", "gt", "sel", "trail", "particles", "unc", "markers", "beacon"];
  const NON_BASEMAP_SOURCES = new Set([...OVERLAY_SOURCES, "sat", "graticule"]);

  const COLOR = {
    blue: "#3B82F6",
    blue2: "#60A5FA",
    green: "#2EA043",
    amber: "#D29922",
    red: "#F85149",
    neutral: "#A4AEBB",
    ink: "#0B0D10",
    text: "#E3E8EF",
    gt: "#D0D7E2",
  };

  const STATE_COLOR = {
    lock: COLOR.green,
    track: COLOR.blue2,
    sym: COLOR.amber,
    search: COLOR.neutral,
    out: COLOR.red,
  };

  const STATUS = {
    PINPOINT_LOCK: {
      cls: "st-lock",
      label: "PINPOINT LOCK",
      beacon: "lock",
      text: "Single dominant hypothesis. Posterior mass is concentrated within 100 m with negligible out-of-map probability.",
    },
    ROAD_IDENTIFIED: {
      cls: "st-road",
      label: "ROAD IDENTIFIED",
      beacon: "track",
      text: "A dominant road corridor is identified, but position along it is not pinpointed. Treat as a corridor, not a fix.",
    },
    REGION_IDENTIFIED: {
      cls: "st-region",
      label: "REGION IDENTIFIED",
      beacon: "track",
      text: "Posterior is concentrated within roughly 1 km. The specific road is not resolved.",
    },
    MULTI_MODAL_SYMMETRY: {
      cls: "st-symmetry",
      label: "MULTI-MODAL SYMMETRY",
      beacon: "sym",
      text: "Several geometrically symmetric corridors explain the trajectory almost equally well. All symmetric hypotheses are highlighted; rank #1 is not a reliable fix.",
    },
    SEARCHING: {
      cls: "st-searching",
      label: "SEARCHING",
      beacon: "search",
      text: "The posterior has not converged. The clip does not contain enough distinctive maneuvers for this map.",
    },
    OUT_OF_MAP: {
      cls: "st-out",
      label: "OUT OF MAP",
      beacon: "out",
      text: "The trajectory does not match the active region, or map coverage is incomplete. Load a different region or widen the radius before re-running.",
    },
  };

  const LEGACY_STATUS = {
    LOCKED: "PINPOINT_LOCK",
    CONVERGING: "ROAD_IDENTIFIED",
    AMBIGUOUS: "SEARCHING",
    OUT_OF_MAP: "OUT_OF_MAP",
  };

  const STATE_CLASSES = ["st-idle", "st-lock", "st-road", "st-region", "st-symmetry", "st-searching", "st-out", "st-error"];

  const MODE_SHORT = { offline: "OFFLINE", live: "LIVE", fixed_lag: "FIXED-LAG" };

  const ESTIMATOR_LABEL = {
    ground_plane: "Ground Plane",
    fused: "Fused (GP + Depth)",
    depth: "Metric Depth",
  };

  const SOURCE_KIND_LABEL = { overpass: "CITY", pbf_shard: "SHARD", subgraph: "SUBGRAPH" };

  const MANEUVER_LABEL = {
    TURN: "Turn",
    HAIRPIN: "Hairpin",
    S_BEND: "S-bend",
    CHICANE_ROUNDABOUT: "Chicane/RB",
    ROUNDABOUT_LOOP: "Roundabout",
  };

  const DIR_LABEL = { LEFT: "LEFT", RIGHT: "RIGHT", STRAIGHT_DEFLECT: "DEFL" };

  // ------------------------------------------------------------------------
  // DOM
  // ------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  const dom = {
    workspace: $("workspace"),

    // Top bar
    brandVersion: $("brandVersion"),
    activeMapName: $("activeMapName"),
    activeMapSource: $("activeMapSource"),
    activeMapMeta: $("activeMapMeta"),
    serverDot: $("serverDot"),
    sysChip: $("sysChip"),
    sysCores: $("sysCores"),
    capDepth: $("capDepth"),
    capRust: $("capRust"),
    solveTime: $("solveTime"),
    statusBadge: $("statusBadge"),
    statusBadgeText: $("statusBadgeText"),
    statusBadgeConf: $("statusBadgeConf"),

    // Scope & clues
    clueStatus: $("clueStatus"),
    clueForm: $("clueForm"),
    clueInput: $("clueInput"),
    clueSearchBtn: $("clueSearchBtn"),
    pickOnMapBtn: $("pickOnMapBtn"),
    drivingSideGroup: $("drivingSideGroup"),
    radiusSlider: $("radiusSlider"),
    radiusValue: $("radiusValue"),
    clueEmpty: $("clueEmpty"),
    cityOptionGroup: $("cityOptionGroup"),
    cityOption: $("cityOption"),
    regionGroup: $("regionGroup"),
    regionCount: $("regionCount"),
    regionList: $("regionList"),
    clueNotice: $("clueNotice"),

    // Installed & storage
    installedCount: $("installedCount"),
    installedList: $("installedList"),
    storageUsed: $("storageUsed"),
    storageBudget: $("storageBudget"),
    storageMeter: $("storageMeter"),
    storageBarMaps: $("storageBarMaps"),
    storageBarShards: $("storageBarShards"),
    storageBarJobs: $("storageBarJobs"),
    storageBreakdown: $("storageBreakdown"),
    pruneTarget: $("pruneTarget"),
    pruneBtn: $("pruneBtn"),
    storageNotice: $("storageNotice"),

    // Tabs
    tabVideo: $("tabVideo"),
    tabBenchmark: $("tabBenchmark"),
    paneVideo: $("paneVideo"),
    paneBenchmark: $("paneBenchmark"),

    // Video
    videoDropzone: $("videoDropzone"),
    videoFileInput: $("videoFileInput"),
    dropzoneTitle: $("dropzoneTitle"),
    dropzoneMeta: $("dropzoneMeta"),
    videoClearBtn: $("videoClearBtn"),
    privacyRow: $("privacyRow"),
    privacyToggle: $("privacyToggle"),
    privacyState: $("privacyState"),
    privacyWarn: $("privacyWarn"),
    inferenceModeSelect: $("inferenceModeSelect"),
    speedEstimatorSelect: $("speedEstimatorSelect"),
    fovSelect: $("fovSelect"),
    maxDurationSelect: $("maxDurationSelect"),
    depthNote: $("depthNote"),
    runVideoBtn: $("runVideoBtn"),
    runVideoLabel: $("runVideoLabel"),
    videoNotice: $("videoNotice"),
    videoPreview: $("videoPreview"),
    syncedVideo: $("syncedVideo"),
    videoTimestamp: $("videoTimestamp"),
    videoPrivacyStamp: $("videoPrivacyStamp"),
    videoMeta: $("videoMeta"),
    refClips: $("refClips"),
    refClipCount: $("refClipCount"),
    refClipList: $("refClipList"),
    videoScorecard: $("videoScorecard"),
    vsDrive: $("vsDrive"),
    vsGrid: $("vsGrid"),
    vsEndpoint: $("vsEndpoint"),
    vsSymmetric: $("vsSymmetric"),
    vsOverlap: $("vsOverlap"),
    vsRank: $("vsRank"),
    vsPass: $("vsPass"),
    vsTop3: $("vsTop3"),
    vsNote: $("vsNote"),
    vsVerdict: $("vsVerdict"),

    // Benchmark
    scaleErrorSlider: $("scaleErrorSlider"),
    scaleErrorValue: $("scaleErrorValue"),
    yawNoiseSlider: $("yawNoiseSlider"),
    yawNoiseValue: $("yawNoiseValue"),
    minTurnsSlider: $("minTurnsSlider"),
    minTurnsValue: $("minTurnsValue"),
    benchModeGroup: $("benchModeGroup"),
    preferRoundabout: $("preferRoundabout"),
    roundaboutAvail: $("roundaboutAvail"),
    benchSeed: $("benchSeed"),
    runBenchBtn: $("runBenchBtn"),
    runBenchLabel: $("runBenchLabel"),
    benchNotice: $("benchNotice"),
    scorecard: $("scorecard"),
    scSeed: $("scSeed"),
    scEndpoint: $("scEndpoint"),
    scSymmetric: $("scSymmetric"),
    scOverlap: $("scOverlap"),
    scRank: $("scRank"),
    scPass: $("scPass"),
    scTop3: $("scTop3"),
    scScale: $("scScale"),

    // Map toolbar
    lyrParticles: $("lyrParticles"),
    lyrBeacon: $("lyrBeacon"),
    lyrFollow: $("lyrFollow"),
    lyrTop5: $("lyrTop5"),
    lyrGroundTruth: $("lyrGroundTruth"),
    lyrBbox: $("lyrBbox"),
    lyrPin: $("lyrPin"),
    basemapGroup: $("basemapGroup"),
    btnFitView: $("btnFitView"),
    btnWorldView: $("btnWorldView"),

    // Map viewport
    mapEl: $("map"),
    mapBusy: $("mapBusy"),
    mapBusyBox: $("mapBusyBox"),
    mapBusyText: $("mapBusyText"),
    mapBusyElapsed: $("mapBusyElapsed"),
    pickHint: $("pickHint"),
    mapHud: $("mapHud"),
    hudState: $("hudState"),
    hudConf: $("hudConf"),
    hudSource: $("hudSource"),
    hudCoords: $("hudCoords"),
    hudStreet: $("hudStreet"),
    hudSpread: $("hudSpread"),
    basemapNote: $("basemapNote"),
    cursorReadout: $("cursorReadout"),

    // Playback
    stepBackBtn: $("stepBackBtn"),
    playBtn: $("playBtn"),
    playIcon: $("playIcon"),
    stepFwdBtn: $("stepFwdBtn"),
    playbackTime: $("playbackTime"),
    playbackStep: $("playbackStep"),
    scrubberTicks: $("scrubberTicks"),
    scrubber: $("scrubber"),
    replaySourceGroup: $("replaySourceGroup"),
    speedGroup: $("speedGroup"),
    pbSpread: $("pbSpread"),
    pbEss: $("pbEss"),

    // Posterior
    pP25: $("pP25"),
    pP25Bar: $("pP25Bar"),
    pP100: $("pP100"),
    pP100Bar: $("pP100Bar"),
    pP1000: $("pP1000"),
    pP1000Bar: $("pP1000Bar"),
    pNull: $("pNull"),
    pNullBar: $("pNullBar"),
    pNeff: $("pNeff"),
    pMargin: $("pMargin"),
    pCoverage: $("pCoverage"),
    pCoverageBar: $("pCoverageBar"),
    pEntropy: $("pEntropy"),
    pEntropyGrade: $("pEntropyGrade"),

    // Runline
    retrievalTag: $("retrievalTag"),
    retrievalLine: $("retrievalLine"),
    runMetaLine: $("runMetaLine"),

    // Dock
    odoSpeed: $("odoSpeed"),
    odoYaw: $("odoYaw"),
    odoDist: $("odoDist"),
    odoHdg: $("odoHdg"),
    odoCanvas: $("odoCanvas"),
    maneuverCount: $("maneuverCount"),
    maneuverList: $("maneuverList"),
    cutoffBadge: $("cutoffBadge"),
    cutoffSafe: $("cutoffSafe"),
    cutoffExposed: $("cutoffExposed"),
    cutoffPin: $("cutoffPin"),
    cutoffPlayhead: $("cutoffPlayhead"),
    cutoffCaption: $("cutoffCaption"),

    // Hypotheses
    hypToggleBtn: $("hypToggleBtn"),
    hypToggleIcon: $("hypToggleIcon"),
    hypCount: $("hypCount"),
    assessment: $("assessment"),
    assessState: $("assessState"),
    assessMode: $("assessMode"),
    assessText: $("assessText"),
    hypModeNote: $("hypModeNote"),
    hypList: $("hypList"),
  };

  // ------------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------------
  const S = {
    // Server / inventory
    activeMap: null,
    cachedMaps: [],
    shards: [],
    storage: null,
    depthReady: false,
    rustReady: false,
    fovPopulated: false,
    statusRetryTimer: null,

    // Scope
    drivingSide: "auto",
    benchMode: "offline",
    clue: { timer: null, ctrl: null, seq: 0, last: null },
    pick: null,
    pickArmed: false,

    // Work
    busy: { kind: null, t0: 0, timer: null, btn: null },
    file: null,
    refClips: [],

    // Result
    result: null,
    kind: null,
    mode: "offline",
    statusKey: null,
    t0: 0,
    duration: 0,
    snaps: [],
    snapTimes: [],
    ghost: [],
    ghostBounds: null,
    heading0: Math.PI / 2,
    lastRelHdg: 0,
    maneuvers: [],
    manState: "",
    cutoffT: null,
    selectedRank: 1,
    symRanks: new Set(),
    replaySource: "map",
    revealed: true,
    revealFitDone: true,
    gt: [],

    // Playback
    t: 0,
    playing: false,
    speed: 1,
    rafId: null,
    lastTs: null,
    hasVideo: false,
    lastSnapIdx: -2,
    lastPoseKey: "",
    causalTrailIdx: -2,
    causalTrail: [],
    lastFollowTs: 0,

    // Map
    map: null,
    mapReady: false,
    basemap: "dark", // "dark" | "sat"
    basemapKind: "vector", // "vector" (OpenFreeMap) | "raster" (Esri fallback)
    basemapErrors: 0,
    basemapOk: false,
    satOk: false,
    satErrors: 0,
    styleSeen: false,
    styleTimer: null,
    noteTimer: null,
    initialFitDone: false,
  };

  // ------------------------------------------------------------------------
  // Formatting
  // ------------------------------------------------------------------------
  const NF0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

  const isNum = (v) => v !== null && v !== undefined && v !== "" && typeof v !== "boolean" && Number.isFinite(Number(v));
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  function fmtInt(v) {
    return isNum(v) ? NF0.format(Math.round(Number(v))) : "—";
  }

  function fmtFixed(v, d = 1) {
    return isNum(v) ? Number(v).toFixed(d) : "—";
  }

  function fmtProb(v) {
    return isNum(v) ? Number(v).toFixed(3) : "—";
  }

  function fmtPct(v, d = 1) {
    return isNum(v) ? `${Number(v).toFixed(d)}%` : "—";
  }

  function fmtMB(v) {
    if (!isNum(v)) return "—";
    const n = Number(v);
    if (n >= 100) return n.toFixed(0);
    if (n >= 10) return n.toFixed(1);
    return n.toFixed(2);
  }

  function fmtMs(v) {
    return isNum(v) ? `${NF0.format(Math.round(Number(v)))} ms` : "—";
  }

  function fmtMeters(v) {
    if (!isNum(v)) return "—";
    const m = Number(v);
    const a = Math.abs(m);
    if (a >= 10000) return `${(m / 1000).toFixed(1)} km`;
    if (a >= 1000) return `${(m / 1000).toFixed(2)} km`;
    if (a >= 100) return `${Math.round(m)} m`;
    return `${m.toFixed(1)} m`;
  }

  function fmtBytes(bytes) {
    if (!isNum(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let v = Number(bytes);
    let i = 0;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function fmtClock(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    const whole = Math.floor(rem);
    const tenth = Math.min(9, Math.floor((rem - whole) * 10));
    return `${m}:${String(whole).padStart(2, "0")}.${tenth}`;
  }

  function fmtElapsed(ms) {
    const s = Math.floor(ms / 1000);
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }

  function fmtSigned(v, d = 1, unit = "") {
    if (!isNum(v)) return "—";
    const n = Number(v);
    const r = Number(Math.abs(n).toFixed(d));
    const sign = r === 0 ? "" : n > 0 ? "+" : "−";
    return `${sign}${Math.abs(n).toFixed(d)}${unit}`;
  }

  function fmtLatLon(lat, lon) {
    if (!isNum(lat) || !isNum(lon)) return "—";
    const la = Number(lat);
    const lo = Number(lon);
    return `${Math.abs(la).toFixed(5)}° ${la >= 0 ? "N" : "S"}  ${Math.abs(lo).toFixed(5)}° ${lo >= 0 ? "E" : "W"}`;
  }

  function fmtHeading(deg) {
    if (!isNum(deg)) return "";
    const d = ((Number(deg) % 360) + 360) % 360;
    const card = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(d / 45) % 8];
    return `${String(Math.round(d) % 360).padStart(3, "0")}° ${card}`;
  }

  function fmtDist(m) {
    return m >= 1000 ? `${+(m / 1000).toFixed(2)} km` : `${+m.toFixed(m < 1 ? 2 : 0)} m`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  const safeShardId = (id) => String(id || "").replace(/[^a-zA-Z0-9_-]+/g, "_");

  // "2011_09_30_drive_0027" -> "drive_0027" (compact label; full id goes in title).
  const shortDriveId = (id) => {
    const s = String(id || "");
    const m = s.match(/drive_[A-Za-z0-9]+$/);
    return m ? m[0] : s;
  };

  const prefersReducedMotion = () =>
    typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function svgIcon(name) {
    return `<svg class="ico ico-14" aria-hidden="true"><use href="#${name}"></use></svg>`;
  }

  // ------------------------------------------------------------------------
  // UI primitives
  // ------------------------------------------------------------------------
  function showNotice(el, message, kind = "info") {
    if (!el) return;
    el.classList.remove("n-info", "n-ok", "n-warn", "n-error");
    if (!message) {
      el.textContent = "";
      el.classList.add("hidden");
      return;
    }
    el.textContent = message;
    el.classList.add(`n-${kind}`);
    el.classList.remove("hidden");
  }

  function setStateClass(el, cls) {
    if (!el) return;
    STATE_CLASSES.forEach((c) => el.classList.remove(c));
    el.classList.add(cls);
  }

  function setValueClass(el, cls) {
    el.classList.remove("v-good", "v-warn", "v-bad", "v-dim");
    if (cls) el.classList.add(cls);
  }

  function setSeg(group, attr, value) {
    group.querySelectorAll(".seg-btn").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset[attr] === String(value)));
    });
  }

  function bindSeg(group, attr, onChange) {
    group.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn || btn.disabled || !group.contains(btn)) return;
      setSeg(group, attr, btn.dataset[attr]);
      onChange(btn.dataset[attr]);
    });
  }

  function setBusy(kind, text, btn) {
    S.busy.kind = kind;
    S.busy.t0 = performance.now();
    S.busy.btn = btn || null;
    if (btn) btn.classList.add("is-busy");
    dom.mapBusyText.textContent = text;
    dom.mapBusyElapsed.textContent = "00:00";
    dom.mapBusy.classList.remove("hidden");
    dom.mapBusyBox.classList.remove("hidden");
    clearInterval(S.busy.timer);
    S.busy.timer = setInterval(() => {
      dom.mapBusyElapsed.textContent = fmtElapsed(performance.now() - S.busy.t0);
    }, 500);
    syncActionStates();
  }

  function setBusyText(text) {
    dom.mapBusyText.textContent = text;
  }

  function clearBusy() {
    clearInterval(S.busy.timer);
    if (S.busy.btn) S.busy.btn.classList.remove("is-busy");
    S.busy = { kind: null, t0: 0, timer: null, btn: null };
    dom.mapBusy.classList.add("hidden");
    dom.mapBusyBox.classList.add("hidden");
    syncActionStates();
  }

  function syncActionStates() {
    const busy = Boolean(S.busy.kind);
    const hasMap = Boolean(S.activeMap);

    dom.runVideoBtn.disabled = busy || !S.file || !hasMap;
    dom.runVideoBtn.title = !hasMap ? "Load a map first" : !S.file ? "Select a video clip first" : "";
    dom.runBenchBtn.disabled = busy || !hasMap;
    dom.runBenchBtn.title = hasMap ? "" : "Load a map first";
    dom.pruneBtn.disabled = busy;

    document.querySelectorAll("[data-load]").forEach((b) => {
      b.disabled = busy || b.dataset.blocked === "1";
    });

    document.querySelectorAll("[data-run-sample]").forEach((b) => {
      const blocked = b.dataset.blocked === "1";
      b.disabled = busy || blocked;
      b.title = blocked
        ? "Clip has no drive_id"
        : `Run ${b.dataset.runSample} (auto-loads matching local map if needed)`;
    });
  }

  // ------------------------------------------------------------------------
  // API
  // ------------------------------------------------------------------------
  function formatDetail(detail) {
    if (!detail) return "";
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => {
          if (d && typeof d === "object" && d.msg) {
            const loc = Array.isArray(d.loc) ? d.loc.filter((x) => x !== "body").join(".") : "";
            return loc ? `${loc}: ${d.msg}` : d.msg;
          }
          return String(d);
        })
        .join("; ");
    }
    try {
      return JSON.stringify(detail);
    } catch {
      return String(detail);
    }
  }

  function parseBody(text) {
    if (!text) return {};
    try {
      return JSON.parse(text);
    } catch {
      return { detail: text.slice(0, 400) };
    }
  }

  async function api(url, options = {}) {
    const resp = await fetch(url, options);
    const data = parseBody(await resp.text());
    if (!resp.ok) {
      const err = new Error(formatDetail(data.detail) || `Request failed (HTTP ${resp.status})`);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  function postJson(url, body) {
    return api(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  function uploadForm(url, formData, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url);
      xhr.upload.addEventListener("progress", (e) => {
        if (e.lengthComputable) onProgress(e.loaded / Math.max(e.total, 1), false);
      });
      xhr.upload.addEventListener("load", () => onProgress(1, true));
      xhr.addEventListener("load", () => {
        const data = parseBody(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300) resolve(data);
        else reject(new Error(formatDetail(data.detail) || `Request failed (HTTP ${xhr.status})`));
      });
      xhr.addEventListener("error", () => reject(new Error("Network error during upload.")));
      xhr.addEventListener("abort", () => reject(new Error("Upload aborted.")));
      xhr.send(formData);
    });
  }

  // ------------------------------------------------------------------------
  // Status, host, capabilities, inventory
  // ------------------------------------------------------------------------
  function setConn(ok, message) {
    dom.serverDot.classList.toggle("ok", ok);
    dom.serverDot.classList.toggle("err", !ok);
    dom.serverDot.title = ok ? "API reachable" : `API unreachable: ${message || ""}`;
  }

  async function refreshStatus(opts = {}) {
    try {
      const st = await api("/api/status");
      clearTimeout(S.statusRetryTimer);
      setConn(true);
      applySystem(st);
      applyCapabilities(st);
      applyInventory(st);
      if (st.map_summary) {
        const changed = !S.activeMap || S.activeMap.cache_key !== st.map_summary.cache_key;
        setActiveMap(st.map_summary);
        if (changed && opts.fit) fitActiveMap(false);
      } else if (!S.activeMap) {
        setActiveMap(null);
        if (opts.fit) worldView(false);
      }
      return st;
    } catch (err) {
      setConn(false, err.message);
      if (!S.activeMap) {
        dom.activeMapName.textContent = "API unreachable";
        dom.activeMapSource.textContent = "—";
        dom.activeMapMeta.textContent = "retrying";
      }
      clearTimeout(S.statusRetryTimer);
      S.statusRetryTimer = setTimeout(() => refreshStatus(opts), 6000);
      return null;
    }
  }

  function applySystem(st) {
    const sys = st.system || {};
    dom.brandVersion.textContent = st.version ? `v${st.version}` : "v—";
    const chip = sys.chip || st.chip || "Unknown host";
    dom.sysChip.textContent = chip;
    dom.sysChip.title = [
      sys.cpu ? `CPU  ${sys.cpu}` : "",
      sys.gpu ? `GPU  ${sys.gpu}` : "GPU  none reported",
      sys.os ? `OS   ${sys.os} ${sys.arch || ""}` : "",
    ]
      .filter(Boolean)
      .join("\n");
    dom.sysCores.textContent = isNum(sys.cores) ? `${sys.cores} cores` : "— cores";
  }

  function setCap(el, on, name, onText, offText) {
    el.textContent = `${name} ${on ? onText : offText}`;
    el.classList.toggle("on", on);
    el.classList.toggle("off", !on);
  }

  function applyCapabilities(st) {
    S.depthReady = Boolean(st.depth_gpu_ready);
    S.rustReady = Boolean(st.rust_compiler_ready);
    setCap(dom.capDepth, S.depthReady, "DEPTH", "READY", "N/A");
    setCap(dom.capRust, S.rustReady, "COMPILER", "READY", "MISSING");

    if (!S.fovPopulated && Array.isArray(st.fov_presets) && st.fov_presets.length) {
      populateFov(st.fov_presets);
      S.fovPopulated = true;
    }
    applyModeOptions(st.inference_modes);
    applyEstimatorOptions(st.speed_estimators);
    dom.depthNote.classList.toggle("hidden", S.depthReady);
  }

  function populateFov(presets) {
    const prev = dom.fovSelect.value || "auto";
    dom.fovSelect.replaceChildren();
    presets.forEach((p) => {
      const opt = document.createElement("option");
      if (typeof p === "string") {
        opt.value = p;
        opt.textContent = p;
      } else {
        opt.value = String(p.id);
        opt.textContent = p.label || String(p.id);
        if (isNum(p.hfov_deg)) opt.dataset.hfov = String(p.hfov_deg);
      }
      dom.fovSelect.appendChild(opt);
    });
    if ([...dom.fovSelect.options].some((o) => o.value === prev)) dom.fovSelect.value = prev;
  }

  function applyModeOptions(modes) {
    if (!Array.isArray(modes) || !modes.length) return;
    [...dom.inferenceModeSelect.options].forEach((o) => {
      const ok = modes.includes(o.value);
      o.disabled = !ok;
      o.hidden = !ok;
    });
    if (dom.inferenceModeSelect.selectedOptions[0]?.disabled) {
      dom.inferenceModeSelect.value = modes.includes("offline") ? "offline" : modes[0];
    }
    dom.benchModeGroup.querySelectorAll(".seg-btn").forEach((b) => {
      b.disabled = !modes.includes(b.dataset.mode);
    });
  }

  function applyEstimatorOptions(list) {
    const avail = Array.isArray(list) && list.length ? list : Object.keys(ESTIMATOR_LABEL);
    [...dom.speedEstimatorSelect.options].forEach((o) => {
      const needsGpu = o.value !== "ground_plane";
      const ok = avail.includes(o.value) && (!needsGpu || S.depthReady);
      o.disabled = !ok;
      o.textContent = (ESTIMATOR_LABEL[o.value] || o.value) + (needsGpu && !S.depthReady ? " — GPU required" : "");
    });
    if (dom.speedEstimatorSelect.selectedOptions[0]?.disabled) {
      dom.speedEstimatorSelect.value = "ground_plane";
    }
  }

  function applyInventory(src) {
    if (!src) return;
    if (Array.isArray(src.cached_maps)) S.cachedMaps = src.cached_maps;
    if (Array.isArray(src.compiled_shards)) S.shards = src.compiled_shards;
    if (src.storage) S.storage = src.storage;
    renderInstalled();
    renderStorage();
    if (S.clue.last) renderClueResults(S.clue.last, false);
  }

  function setActiveMap(summary) {
    S.activeMap = summary || null;
    if (!summary) {
      dom.activeMapName.textContent = "No map loaded";
      dom.activeMapSource.textContent = "—";
      dom.activeMapMeta.textContent = "resolve a clue to load a region";
      dom.roundaboutAvail.textContent = "—";
    } else {
      const kind = SOURCE_KIND_LABEL[summary.source_kind] || String(summary.source_kind || "MAP").toUpperCase();
      dom.activeMapName.textContent = summary.name || summary.cache_key || "Unnamed map";
      dom.activeMapName.title = `${summary.name || ""}\n${summary.cache_key || ""}`;
      dom.activeMapSource.textContent = kind;
      const parts = [`${fmtInt(summary.num_edges)} edges`, `${fmtFixed(summary.total_road_km, 0)} km road`];
      if (summary.source_kind !== "pbf_shard" && isNum(summary.radius_km)) parts.push(`r ${fmtFixed(summary.radius_km, 1)} km`);
      dom.activeMapMeta.textContent = parts.join(" · ");
      const rb = Number(summary.roundabout_edges) || 0;
      dom.roundaboutAvail.textContent = rb > 0 ? `${fmtInt(rb)} RB edges` : "none on map";
    }
    renderArea();
    renderInstalled();
    if (S.clue.last) renderClueResults(S.clue.last, false);
    syncActionStates();
  }

  // ------------------------------------------------------------------------
  // Installed maps & storage
  // ------------------------------------------------------------------------
  function installedItems() {
    const shards = S.shards.map((s) => ({
      kind: "SHARD",
      key: `shard_${s.shard_id}`,
      query: s.shard_id,
      mode: "region_shard",
      name: s.name || s.shard_id,
      meta: `${fmtInt(s.num_edges)} e · ${fmtMB(s.size_mb)} MB`,
      radius: 3,
      title: `${s.name || s.shard_id}\n${fmtInt(s.num_edges)} edges · ${fmtFixed(s.total_road_km, 0)} km road · ${fmtMB(s.size_mb)} MB`,
    }));
    const maps = S.cachedMaps.map((m) => ({
      kind: "CITY",
      key: m.cache_key,
      query: m.cache_key,
      mode: "cached",
      name: m.name || m.cache_key,
      meta: `r ${fmtFixed(m.radius_km, 1)} km · ${fmtMB(m.size_mb)} MB`,
      radius: clamp(Number(m.radius_km) || 3, 0.5, 20),
      title: `${m.name || m.cache_key}\n${fmtInt(m.num_edges)} edges · r ${fmtFixed(m.radius_km, 1)} km · ${fmtMB(m.size_mb)} MB`,
    }));
    return [...shards, ...maps];
  }

  function renderInstalled() {
    const items = installedItems();
    const activeKey = S.activeMap?.cache_key || "";
    dom.installedCount.textContent = String(items.length);
    const nodes = items.map((it) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      const active = it.key === activeKey;
      btn.type = "button";
      btn.className = `inst-item${active ? " active" : ""}`;
      btn.dataset.load = "installed";
      btn.title = active ? `${it.title}\nActive — click to frame` : `${it.title}\nSwitch (no download)`;
      if (active) btn.setAttribute("aria-current", "true");
      btn.innerHTML =
        `<span class="inst-kind mono">${it.kind}</span>` +
        `<span class="inst-name">${escapeHtml(it.name)}</span>` +
        `<span class="inst-meta mono">${escapeHtml(it.meta)}</span>`;
      btn.addEventListener("click", () => {
        if (active) {
          fitActiveMap(true);
          return;
        }
        loadMap(
          { query: it.query, mode: it.mode, radius_km: it.radius },
          { label: it.name, kind: "installed", btn, noticeEl: dom.storageNotice }
        );
      });
      li.appendChild(btn);
      return li;
    });
    dom.installedList.replaceChildren(...nodes);
    syncActionStates();
  }

  function renderStorage() {
    const st = S.storage;
    if (!st) return;
    const budget = Math.max(1, Number(st.budget_mb) || 2048);
    const pct = (v) => `${clamp(((Number(v) || 0) / budget) * 100, 0, 100).toFixed(2)}%`;
    dom.storageBarMaps.style.width = pct(st.maps_mb);
    dom.storageBarShards.style.width = pct(st.shards_mb);
    dom.storageBarJobs.style.width = pct(st.jobs_mb);
    dom.storageUsed.textContent = fmtMB(st.total_mb);
    dom.storageBudget.textContent = fmtInt(budget);
    const usage = Number(st.usage_pct) || 0;
    const fig = dom.storageUsed.parentElement;
    fig.classList.toggle("warn", usage >= 80 && usage < 100);
    fig.classList.toggle("bad", usage >= 100);
    dom.storageMeter.setAttribute("aria-valuenow", String(usage));
    dom.storageMeter.title = `${fmtPct(usage)} of ${fmtInt(budget)} MB budget`;
    dom.storageBreakdown.textContent = `maps ${fmtMB(st.maps_mb)} · shards ${fmtMB(st.shards_mb)} · jobs ${fmtMB(st.jobs_mb)} MB`;
  }

  async function pruneCache() {
    if (S.busy.kind) return;
    const target = Number(dom.pruneTarget.value) || 1024;
    const ok = window.confirm(
      `Prune cache to at most ${target} MB?\n\nOldest job previews are removed first, then least-recently-used city extracts and shards. The active map is always kept.`
    );
    if (!ok) return;
    setBusy("prune", `PRUNING CACHE TO ≤ ${target} MB`, dom.pruneBtn);
    showNotice(dom.storageNotice, "");
    try {
      const data = await postJson("/api/storage/prune", { max_total_mb: target });
      applyInventory(data);
      const removed = Array.isArray(data.removed) ? data.removed : [];
      const counts = { job: 0, map: 0, shard: 0 };
      removed.forEach((r) => {
        const k = String(r).split(":")[0];
        if (k in counts) counts[k] += 1;
      });
      if (removed.length) {
        showNotice(
          dom.storageNotice,
          `Removed ${removed.length}: ${counts.job} job preview(s), ${counts.map} city extract(s), ${counts.shard} shard(s). Cache now ${fmtMB(data.storage?.total_mb)} MB.`,
          "ok"
        );
      } else {
        showNotice(dom.storageNotice, `Nothing removed — cache is already within ${target} MB.`, "info");
      }
    } catch (err) {
      showNotice(dom.storageNotice, `Prune failed: ${err.message}`, "error");
    } finally {
      clearBusy();
    }
  }

  // ------------------------------------------------------------------------
  // Geographic clues
  // ------------------------------------------------------------------------
  const currentRadius = () => Number(dom.radiusSlider.value) || 3;

  function setClueStatus(text) {
    dom.clueStatus.textContent = text;
  }

  function resetClueResults() {
    S.clue.last = null;
    dom.cityOptionGroup.classList.add("hidden");
    dom.regionGroup.classList.add("hidden");
    dom.cityOption.replaceChildren();
    dom.regionList.replaceChildren();
    dom.clueEmpty.textContent =
      "Resolve a place name or coordinates to preview download footprints before anything is fetched.";
    dom.clueEmpty.classList.remove("hidden");
    setClueStatus("IDLE");
  }

  function scheduleClueSearch(delay = 650) {
    clearTimeout(S.clue.timer);
    const q = dom.clueInput.value.trim();
    if (!q) {
      if (S.clue.ctrl) S.clue.ctrl.abort();
      resetClueResults();
      return;
    }
    if (q.length < 3) return;
    S.clue.timer = setTimeout(() => runClueSearch(q, { explicit: false }), delay);
  }

  async function runClueSearch(q, opts = {}) {
    clearTimeout(S.clue.timer);
    const query = String(q || "").trim();
    if (!query) {
      resetClueResults();
      return;
    }
    if (S.clue.ctrl) S.clue.ctrl.abort();
    const ctrl = new AbortController();
    S.clue.ctrl = ctrl;
    const seq = ++S.clue.seq;
    setClueStatus("RESOLVING");
    showNotice(dom.clueNotice, "");
    const params = new URLSearchParams({
      q: query,
      driving_side: S.drivingSide,
      radius_km: currentRadius().toFixed(1),
    });
    try {
      const data = await api(`/api/clues/search?${params.toString()}`, { signal: ctrl.signal });
      if (seq !== S.clue.seq) return;
      S.clue.last = data;
      const fly = opts.fly !== undefined ? opts.fly : Boolean(opts.explicit) || !S.result;
      renderClueResults(data, fly);
    } catch (err) {
      if (err.name === "AbortError") return;
      if (seq !== S.clue.seq) return;
      setClueStatus("ERROR");
      showNotice(dom.clueNotice, `Clue lookup failed: ${err.message}`, "error");
    } finally {
      if (S.clue.ctrl === ctrl) S.clue.ctrl = null;
    }
  }

  function renderClueResults(data, allowFly) {
    if (!data) return;
    if (typeof data.rust_compiler_ready === "boolean" && data.rust_compiler_ready !== S.rustReady) {
      S.rustReady = data.rust_compiler_ready;
      setCap(dom.capRust, S.rustReady, "COMPILER", "READY", "MISSING");
    }
    const city = data.city_option || null;
    const regions = Array.isArray(data.region_options) ? data.region_options : [];
    const total = (city ? 1 : 0) + regions.length;

    setClueStatus(total ? `${total} OPTION${total === 1 ? "" : "S"}` : "NO MATCH");
    dom.clueEmpty.classList.toggle("hidden", total > 0);
    if (!total) {
      dom.clueEmpty.textContent = data.query
        ? `No geocoder or catalog match for "${data.query}". Try a city name, an ISO country code, or "lat, lon".`
        : "Resolve a place name or coordinates to preview download footprints before anything is fetched.";
    }

    // Local city extract
    if (city) {
      dom.cityOptionGroup.classList.remove("hidden");
      const el = document.createElement("div");
      el.className = "opt";
      el.innerHTML =
        `<span class="opt-name" title="${escapeHtml(city.display_name)}">${escapeHtml(city.display_name)}</span>` +
        `<button type="button" class="btn btn-sm opt-action" data-load="city">${svgIcon("i-download")}<span>Load City</span></button>` +
        `<span class="opt-sub mono">${fmtFixed(city.lat, 5)}, ${fmtFixed(city.lon, 5)} · r ${fmtFixed(city.radius_km, 1)} km</span>` +
        `<span class="opt-foot mono"><span class="opt-size">~${fmtMB(city.est_download_mb)} MB</span><span>instant Overpass fetch</span></span>`;
      const btn = el.querySelector("button");
      btn.addEventListener("click", () =>
        loadMap(
          { query: city.query, mode: "city", radius_km: currentRadius() },
          { label: city.display_name || city.query, kind: "city", btn, noticeEl: dom.clueNotice }
        )
      );
      dom.cityOption.replaceChildren(el);
      if (isNum(city.lat) && isNum(city.lon)) setPick(Number(city.lat), Number(city.lon), { fly: allowFly });
    } else {
      dom.cityOptionGroup.classList.add("hidden");
      dom.cityOption.replaceChildren();
    }

    // Regional / country shards
    if (regions.length) {
      dom.regionGroup.classList.remove("hidden");
      dom.regionCount.textContent = String(regions.length);
      const activeKey = S.activeMap?.cache_key || "";
      const nodes = regions.map((r) => {
        const sid = safeShardId(r.id);
        const shard = S.shards.find((s) => s.shard_id === sid);
        const installed = Boolean(shard) || Boolean(r.installed);
        const sizeMb = shard ? shard.size_mb : r.installed_size_mb;
        const active = activeKey === `shard_${sid}`;
        const overCap = !installed && isNum(r.est_download_mb) && Number(r.est_download_mb) > COMPILE_CAP_MB;
        const noCompiler = !installed && !S.rustReady;
        const blocked = !active && (overCap || noCompiler);

        const tags = [];
        if (r.driving_side === "RHT" || r.driving_side === "LHT") {
          tags.push(`<span class="tag mono">${r.driving_side}</span>`);
        }
        if (active) tags.push('<span class="tag tag-active mono">ACTIVE</span>');
        if (installed) {
          tags.push(`<span class="tag tag-installed mono">INSTALLED</span><span class="opt-size">${fmtMB(sizeMb)} MB</span>`);
        } else if (isNum(r.est_download_mb)) {
          tags.push(
            `<span class="opt-size">~${fmtMB(r.est_download_mb)} MB</span><span class="opt-arrow">download →</span>` +
              `<span class="opt-size">~${fmtMB(r.est_compiled_mb)} MB</span><span>shard</span>`
          );
        } else {
          tags.push("<span>size not probed</span>");
        }
        if (overCap) tags.push(`<span class="tag tag-bad mono">OVER ${COMPILE_CAP_MB} MB CAP</span>`);

        let label = "Compile Shard";
        let icon = "i-chip";
        if (active) {
          label = "Active";
          icon = "i-check";
        } else if (installed) {
          label = "Load Shard";
          icon = "i-download";
        }
        let title = installed ? "Load installed shard (no download)" : "Download Geofabrik extract, compile, delete raw PBF";
        if (noCompiler) title = "Native shard compiler not built on host (driftgeist-compile)";
        if (overCap) title = `Raw extract exceeds the ${COMPILE_CAP_MB} MB safety cap — narrow the clue`;
        if (active) title = "Active map — click to frame";

        const el = document.createElement("div");
        el.className = "opt";
        el.innerHTML =
          `<span class="opt-name" title="${escapeHtml(r.name)}">${escapeHtml(r.name)}</span>` +
          `<button type="button" class="btn btn-sm opt-action" data-load="region" data-blocked="${blocked ? "1" : "0"}" title="${escapeHtml(title)}">${svgIcon(icon)}<span>${label}</span></button>` +
          `<span class="opt-sub mono">${escapeHtml(r.parent || "—")} / ${escapeHtml(r.id)}</span>` +
          `<span class="opt-foot mono">${tags.join("")}</span>`;
        const btn = el.querySelector("button");
        btn.disabled = blocked || Boolean(S.busy.kind);
        btn.addEventListener("click", () => {
          if (active) {
            fitActiveMap(true);
            return;
          }
          loadMap(
            { query: installed ? sid : r.id, mode: "region_shard", radius_km: currentRadius() },
            { label: r.name, kind: installed ? "installed" : "compile", btn, noticeEl: dom.clueNotice }
          );
        });
        return el;
      });
      dom.regionList.replaceChildren(...nodes);
    } else {
      dom.regionGroup.classList.add("hidden");
      dom.regionList.replaceChildren();
    }
    syncActionStates();
  }

  async function loadMap(payload, meta) {
    if (S.busy.kind) return;
    const label = String(meta.label || payload.query);
    const noticeEl = meta.noticeEl || dom.clueNotice;
    const text =
      meta.kind === "compile"
        ? `DOWNLOADING + COMPILING SHARD · ${label}`
        : meta.kind === "city"
        ? `FETCHING OVERPASS EXTRACT · ${label}`
        : `LOADING · ${label}`;
    setBusy("map", text.toUpperCase(), meta.btn);
    showNotice(
      noticeEl,
      meta.kind === "compile"
        ? "Downloading the Geofabrik extract and compiling a compact shard. The raw PBF is deleted after compilation. This can take several minutes; elapsed time is shown on the map."
        : "",
      "info"
    );
    try {
      const data = await postJson("/api/map/load", {
        query: payload.query,
        radius_km: clamp(Number(payload.radius_km) || currentRadius(), 0.5, 20),
        mode: payload.mode,
        force_refresh: false,
      });
      const summary = data.map_summary || data;
      clearResult();
      applyInventory(data);
      setActiveMap(summary);
      fitActiveMap(true);
      showNotice(
        noticeEl,
        `Loaded ${summary.name} — ${fmtInt(summary.num_edges)} edges, ${fmtFixed(summary.total_road_km, 1)} km of road.`,
        "ok"
      );
    } catch (err) {
      showNotice(noticeEl, `Map load failed: ${err.message}`, "error");
    } finally {
      clearBusy();
    }
  }

  // ------------------------------------------------------------------------
  // Pick on map
  // ------------------------------------------------------------------------
  function setPickArmed(on) {
    S.pickArmed = Boolean(on);
    dom.pickOnMapBtn.setAttribute("aria-pressed", String(S.pickArmed));
    dom.pickHint.classList.toggle("hidden", !S.pickArmed);
    dom.mapEl.parentElement.classList.toggle("picking", S.pickArmed);
    if (S.pickArmed && !dom.lyrPin.checked) {
      dom.lyrPin.checked = true;
      applyLayerVisibility();
    }
  }

  function setPick(lat, lon, opts = {}) {
    S.pick = { lat, lon };
    renderPick();
    if (opts.fly) fitPick();
  }

  function onMapClick(e) {
    if (!S.pickArmed) return;
    const ll = e.lngLat.wrap();
    const lat = clamp(ll.lat, -85, 85);
    const lon = ll.lng;
    dom.clueInput.value = `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
    setPick(lat, lon, { fly: false });
    runClueSearch(dom.clueInput.value, { explicit: true, fly: false });
  }

  // ------------------------------------------------------------------------
  // Reference clips (/api/benchmarks/samples)
  // ------------------------------------------------------------------------
  async function loadRefClips() {
    try {
      const data = await api("/api/benchmarks/samples");
      S.refClips = Array.isArray(data.samples) ? data.samples : [];
    } catch {
      S.refClips = [];
    }
    dom.refClipCount.textContent = String(S.refClips.length);
    if (!S.refClips.length) {
      dom.refClips.classList.add("hidden");
      return;
    }
    dom.refClips.classList.remove("hidden");
    const nodes = S.refClips.map((c) => {
      const li = document.createElement("li");
      li.className = "ref-row";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ref-item";
      const name = c.region || c.country || c.drive_id || c.video_file || "Clip";
      const meta = [
        isNum(c.duration_sec) ? `${fmtFixed(c.duration_sec, 0)} s` : null,
        c.driving_side || null,
        c.has_gt ? "GT" : "NO GT",
      ]
        .filter(Boolean)
        .join(" · ");
      const desc = [c.drive_id || c.video_file, c.description || c.source].filter(Boolean).join(" — ");
      btn.title = [c.video_file, c.source, c.license].filter(Boolean).join(" · ");
      btn.innerHTML =
        `<span class="ref-name">${escapeHtml(name)}</span>` +
        `<span class="ref-meta mono">${escapeHtml(meta)}</span>` +
        `<span class="ref-desc">${escapeHtml(desc)}</span>`;
      btn.addEventListener("click", () => applyRefClip(c));
      li.appendChild(btn);

      const run = document.createElement("button");
      run.type = "button";
      run.className = "btn btn-sm ref-run";
      run.dataset.runSample = c.drive_id ? String(c.drive_id) : "";
      if (!c.drive_id) run.dataset.blocked = "1";
      run.setAttribute("aria-label", `Run reference clip ${c.drive_id || name} on the active map`);
      run.innerHTML = `<svg class="ico ico-12" aria-hidden="true"><use href="#i-play"></use></svg><span>Run</span>`;
      run.addEventListener("click", () => runSample(c, run));
      li.appendChild(run);
      return li;
    });
    dom.refClipList.replaceChildren(...nodes);
    syncActionStates();
  }

  function applyClipParams(c) {
    if (c.driving_side === "RHT" || c.driving_side === "LHT") {
      S.drivingSide = c.driving_side;
      setSeg(dom.drivingSideGroup, "side", c.driving_side);
    }
    if (isNum(c.hfov_deg)) {
      let best = null;
      let bestErr = Infinity;
      [...dom.fovSelect.options].forEach((o) => {
        if (!isNum(o.dataset.hfov) || o.value === "auto") return;
        const err = Math.abs(Number(o.dataset.hfov) - Number(c.hfov_deg));
        if (err < bestErr) {
          bestErr = err;
          best = o.value;
        }
      });
      if (best !== null && bestErr <= 8) dom.fovSelect.value = best;
    }
    if (isNum(c.duration_sec)) {
      const opts = [...dom.maxDurationSelect.options].map((o) => Number(o.value));
      const fit = opts.find((v) => v >= Number(c.duration_sec));
      dom.maxDurationSelect.value = String(fit !== undefined ? fit : opts[opts.length - 1]);
    }
  }

  function applyRefClip(c) {
    const start = Array.isArray(c.start_latlon) ? c.start_latlon : null;
    if (start && isNum(start[0]) && isNum(start[1])) {
      dom.clueInput.value = `${Number(start[0]).toFixed(5)}, ${Number(start[1]).toFixed(5)}`;
    } else if (c.region) {
      dom.clueInput.value = c.region;
    }
    applyClipParams(c);
    runClueSearch(dom.clueInput.value, { explicit: true });
    showNotice(
      dom.videoNotice,
      `Reference clip ${c.video_file || c.drive_id}: clue, driving side, FOV and duration set. Load a map covering it, then press Run (or select this file as input).`,
      "info"
    );
  }

  async function runSample(c, btn) {
    if (S.busy.kind) return;
    const id = c && c.drive_id ? String(c.drive_id) : "";
    if (!id) return;
    applyClipParams(c);
    const privacy = dom.privacyToggle.checked;
    const body = {
      drive_id: id,
      privacy_blur: privacy,
      blur_ksize: 35,
      fov_preset: dom.fovSelect.value || "auto",
      max_duration_sec: Number(dom.maxDurationSelect.value) || 180,
      inference_mode: dom.inferenceModeSelect.value || "offline",
      speed_estimator: dom.speedEstimatorSelect.value || "ground_plane",
      driving_side_clue: S.drivingSide,
      auto_load_map: true,
    };

    pause();
    teardownVideo();
    dom.videoScorecard.classList.add("hidden");
    const targetRegion = c.region || (S.activeMap && S.activeMap.name) || "clip region";
    setBusy("sample", `REFERENCE ${shortDriveId(id)} · ${privacy ? "BLURRING · " : ""}VO · MATCHING`, btn);
    showNotice(
      dom.videoNotice,
      privacy
        ? `Running ${id} (${targetRegion}) — auto-loading map if needed; frames blurred (35×35) before optical flow.`
        : `Running ${id} (${targetRegion}) — privacy blur is OFF; the unblurred clip will be served back for preview.`,
      privacy ? "info" : "warn"
    );
    try {
      const res = await postJson("/api/benchmarks/run-sample", body);
      if (res.auto_loaded_map && res.map_summary) {
        setActiveMap(res.map_summary);
      }
      showNotice(
        dom.videoNotice,
        res.auto_loaded_map ? `Auto-loaded ${res.map_summary?.name || targetRegion} map to cover ${id}.` : "",
        res.auto_loaded_map ? "info" : "info"
      );
      ingestResult(res, "sample");
      refreshStatus();
    } catch (err) {
      showNotice(dom.videoNotice, `Reference clip ${id}: ${err.message}`, "error");
    } finally {
      clearBusy();
    }
  }

  // ------------------------------------------------------------------------
  // Video input
  // ------------------------------------------------------------------------
  function handleFile(file) {
    if (!file) return;
    const ext = (file.name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
    if (!VIDEO_EXTS.includes(ext)) {
      showNotice(dom.videoNotice, `Unsupported file type "${ext || file.name}". Use .mp4, .mov, .webm or .mkv.`, "error");
      return;
    }
    S.file = file;
    dom.videoDropzone.classList.add("has-file");
    dom.dropzoneTitle.textContent = file.name;
    dom.dropzoneTitle.title = file.name;
    dom.dropzoneMeta.textContent = `${fmtBytes(file.size)} · ready`;
    dom.videoClearBtn.classList.remove("hidden");
    showNotice(dom.videoNotice, "");
    syncActionStates();
  }

  function clearFile() {
    S.file = null;
    dom.videoFileInput.value = "";
    dom.videoDropzone.classList.remove("has-file");
    dom.dropzoneTitle.textContent = "Drop a driving clip or click to browse";
    dom.dropzoneTitle.title = "";
    dom.dropzoneMeta.textContent = ".MP4 · .MOV · .WEBM · .MKV";
    dom.videoClearBtn.classList.add("hidden");
    syncActionStates();
  }

  function syncPrivacyUi() {
    const on = dom.privacyToggle.checked;
    dom.privacyRow.classList.toggle("off", !on);
    dom.privacyState.textContent = on ? "FAIL-CLOSED" : "OFF";
    dom.privacyWarn.classList.toggle("hidden", on);
  }

  async function runVideo() {
    if (S.busy.kind) return;
    if (!S.file) {
      showNotice(dom.videoNotice, "Select a video clip first.", "error");
      return;
    }
    if (!S.activeMap) {
      showNotice(dom.videoNotice, "Load a map first — the clip is matched against the active road graph.", "error");
      return;
    }
    const privacy = dom.privacyToggle.checked;
    const fd = new FormData();
    fd.append("video", S.file, S.file.name);
    fd.append("privacy_blur", privacy ? "true" : "false");
    fd.append("blur_ksize", "35");
    fd.append("fov_preset", dom.fovSelect.value || "auto");
    fd.append("max_duration_sec", dom.maxDurationSelect.value || "180");
    fd.append("inference_mode", dom.inferenceModeSelect.value || "offline");
    fd.append("speed_estimator", dom.speedEstimatorSelect.value || "ground_plane");
    fd.append("driving_side_clue", S.drivingSide);

    pause();
    teardownVideo();
    dom.videoScorecard.classList.add("hidden");
    setBusy("video", "UPLOADING 0%", dom.runVideoBtn);
    dom.runVideoLabel.textContent = "Uploading";
    showNotice(
      dom.videoNotice,
      privacy
        ? "Frames are blurred (35×35) before optical flow; the raw upload is deleted immediately after extraction."
        : "Privacy blur is OFF — the unblurred clip will be served back for preview.",
      privacy ? "info" : "warn"
    );
    try {
      const res = await uploadForm("/api/locate-video", fd, (frac, done) => {
        if (done) {
          setBusyText(privacy ? "BLURRING · VISUAL ODOMETRY · MATCHING" : "VISUAL ODOMETRY · MATCHING");
          dom.runVideoLabel.textContent = "Processing";
        } else {
          setBusyText(`UPLOADING ${Math.round(frac * 100)}%`);
        }
      });
      showNotice(dom.videoNotice, "");
      ingestResult(res, "video");
      refreshStatus();
    } catch (err) {
      showNotice(dom.videoNotice, err.message, "error");
    } finally {
      clearBusy();
      dom.runVideoLabel.textContent = "Locate Video";
    }
  }

  function setupVideo() {
    const res = S.result;
    if (!res || !res.video_url) {
      teardownVideo();
      return;
    }
    S.hasVideo = true;
    dom.videoPreview.classList.remove("hidden");
    dom.syncedVideo.src = res.video_url;
    dom.syncedVideo.playbackRate = clamp(S.speed, 0.25, 16);
    dom.videoTimestamp.textContent = fmtClock(0);

    const privacy = Boolean(res.privacy_blur);
    const rawDeleted = Boolean(res.raw_deleted);
    dom.videoPrivacyStamp.textContent = privacy
      ? `PRIVACY BLURRED${rawDeleted ? " · RAW DELETED" : ""}`
      : `UNBLURRED PREVIEW${rawDeleted ? " · RAW DELETED" : ""}`;
    dom.videoPrivacyStamp.classList.toggle("unblurred", !privacy);
    dom.videoPrivacyStamp.classList.remove("hidden");

    const vm = res.vo_meta || {};
    const v2 = res.vo_v2 || {};
    const parts = [
      res.filename || null,
      isNum(vm.width) && isNum(vm.height) ? `${vm.width}×${vm.height}` : null,
      isNum(vm.sample_fps) ? `${fmtFixed(vm.sample_fps, 1)} fps` : null,
      isNum(vm.hfov_deg) ? `FOV ${fmtFixed(vm.hfov_deg, 0)}°` : null,
      isNum(vm.n_frames) ? `${fmtInt(vm.n_frames)} fr` : null,
      isNum(vm.process_ms) ? `VO ${fmtMs(vm.process_ms)}` : null,
      v2.speed_estimator ? String(v2.speed_estimator).toUpperCase() : null,
      v2.depth_used ? "DEPTH" : null,
      v2.driving_side_hint ? `DS ${v2.driving_side_hint}` : null,
      vm.roundabout_detected ? `RB ${vm.roundabout_spin || ""}`.trim() : null,
      vm.tunnel_detected ? "TUNNEL" : null,
      isNum(vm.stopped_pct) ? `${fmtFixed(vm.stopped_pct, 0)}% stopped` : null,
      privacy && isNum(res.blur_ksize) ? `blur ${res.blur_ksize}×${res.blur_ksize}` : null,
    ].filter(Boolean);
    dom.videoMeta.textContent = parts.join(" · ") || "Synchronised preview";
    dom.videoMeta.title = dom.videoMeta.textContent;
  }

  function teardownVideo() {
    S.hasVideo = false;
    const v = dom.syncedVideo;
    try {
      v.pause();
    } catch {
      /* ignore */
    }
    if (v.getAttribute("src")) {
      v.removeAttribute("src");
      v.load();
    }
    dom.videoPreview.classList.add("hidden");
    dom.videoPrivacyStamp.classList.add("hidden");
  }

  // ------------------------------------------------------------------------
  // Blind route benchmark
  // ------------------------------------------------------------------------
  function syncBenchLabels() {
    const s = Number(dom.scaleErrorSlider.value);
    dom.scaleErrorValue.textContent = `${s.toFixed(2)}×`;
    dom.scaleErrorValue.title = `${fmtSigned((s - 1) * 100, 0, "%")} speed scale bias`;
    dom.yawNoiseValue.textContent = `${Number(dom.yawNoiseSlider.value).toFixed(1)} °/s`;
    dom.minTurnsValue.textContent = String(Number(dom.minTurnsSlider.value));
  }

  async function runBenchmark() {
    if (S.busy.kind) return;
    if (!S.activeMap) {
      showNotice(dom.benchNotice, "Load a map first — routes are sampled from the active road graph.", "error");
      return;
    }
    const seedRaw = dom.benchSeed.value.trim();
    let seed = null;
    if (seedRaw) {
      if (!/^\d{1,10}$/.test(seedRaw) || Number(seedRaw) > 2147483647) {
        showNotice(dom.benchNotice, "Seed must be an integer between 0 and 2147483647.", "error");
        return;
      }
      seed = Number(seedRaw);
    }
    const body = {
      scale_error: Number(dom.scaleErrorSlider.value),
      yaw_noise_deg: Number(dom.yawNoiseSlider.value),
      min_turns: Number(dom.minTurnsSlider.value),
      prefer_roundabout: dom.preferRoundabout.checked,
      inference_mode: S.benchMode,
    };
    if (seed !== null) body.seed = seed;

    pause();
    teardownVideo();
    setBusy("bench", `BLIND BENCHMARK · ${MODE_SHORT[S.benchMode] || S.benchMode} · SAMPLING HIDDEN ROUTE`, dom.runBenchBtn);
    dom.runBenchLabel.textContent = "Solving";
    showNotice(dom.benchNotice, "");
    try {
      const res = await postJson("/api/stress-test", body);
      ingestResult(res, "bench");
    } catch (err) {
      showNotice(dom.benchNotice, err.message, "error");
    } finally {
      clearBusy();
      dom.runBenchLabel.textContent = "Run Blind Benchmark";
    }
  }

  // ------------------------------------------------------------------------
  // Result ingestion
  // ------------------------------------------------------------------------
  function resolveStatusKey(res) {
    if (!res) return null;
    if (res.status_v2 && STATUS[res.status_v2]) return res.status_v2;
    return LEGACY_STATUS[String(res.lock_status || "").toUpperCase()] || "SEARCHING";
  }

  const isLive = () => S.mode === "live";
  const hasGT = () => S.gt.length >= 2;

  // Ground-truth polyline: blind benchmark (ground_truth.geojson_coords) or reference clip
  // (gt_geojson_coords, only drawn when the GT actually lies on the active map).
  function extractGt(res) {
    if (!res) return [];
    const valid = (arr) =>
      Array.isArray(arr) ? arr.filter((c) => Array.isArray(c) && isNum(c[0]) && isNum(c[1])).map((c) => [Number(c[0]), Number(c[1])]) : [];
    const bench = valid(res.ground_truth?.geojson_coords);
    if (bench.length >= 2) return bench;
    if (res.gt_in_active_map === false) return [];
    const sample = valid(res.gt_geojson_coords);
    return sample.length >= 2 ? sample : [];
  }
  const candidates = () => (S.result && Array.isArray(S.result.candidates) ? S.result.candidates : []);
  const selectedCandidate = () => {
    const c = candidates();
    return c.find((x) => x.rank === S.selectedRank) || c[0] || null;
  };
  const finalMeta = () => STATUS[S.statusKey] || STATUS.SEARCHING;
  const effectiveSource = () => (isLive() ? "causal" : S.replaySource);

  function computeSymRanks(res) {
    const set = new Set();
    if (resolveStatusKey(res) !== "MULTI_MODAL_SYMMETRY") return set;
    const c = Array.isArray(res.candidates) ? res.candidates : [];
    if (c.length < 2) return set;
    const top = Number(c[0].score);
    c.forEach((x) => {
      if (isNum(x.score) && isNum(top) && top - Number(x.score) <= SYM_SCORE_DELTA + 1e-9) set.add(x.rank);
    });
    if (set.size < 2) c.slice(0, 2).forEach((x) => set.add(x.rank));
    return set;
  }

  function prepareGhost(raw) {
    const t0 = S.t0;
    const pts = raw
      .filter((p) => isNum(p.t) && isNum(p.x) && isNum(p.y))
      .map((p) => ({ t: Number(p.t) - t0, x: Number(p.x), y: Number(p.y), v: Number(p.speed) || 0, w: Number(p.yaw_deg_s) || 0, s: 0 }));
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < pts.length; i += 1) {
      const p = pts[i];
      if (i > 0) p.s = pts[i - 1].s + Math.hypot(p.x - pts[i - 1].x, p.y - pts[i - 1].y);
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
    }
    // Origin (clip start) is always inside the plotted extent.
    if (pts.length) {
      minX = Math.min(minX, pts[0].x);
      minY = Math.min(minY, pts[0].y);
    }
    S.ghost = pts;
    S.ghostBounds = pts.length ? { minX, maxX, minY, maxY } : null;
    S.heading0 = Math.PI / 2;
    for (let i = 1; i < pts.length; i += 1) {
      const dx = pts[i].x - pts[0].x;
      const dy = pts[i].y - pts[0].y;
      if (Math.hypot(dx, dy) > 1.0) {
        S.heading0 = Math.atan2(dy, dx);
        break;
      }
    }
    S.lastRelHdg = 0;
  }

  function collectManeuvers(res) {
    const t0 = S.t0;
    if (Array.isArray(res.maneuvers) && res.maneuvers.length) {
      return res.maneuvers
        .filter((m) => isNum(m.t_start))
        .map((m) => ({
          t: (isNum(m.t_mid) ? Number(m.t_mid) : Number(m.t_start)) - t0,
          ta: Number(m.t_start) - t0,
          tb: (isNum(m.t_end) ? Number(m.t_end) : Number(m.t_start)) - t0,
          kind: m.kind || "TURN",
          angle: m.a_net_deg,
          dir: m.direction || "",
        }));
    }
    const turns = res.motion_summary?.detected_turns || [];
    return turns
      .filter((tr) => isNum(tr.time_sec))
      .map((tr) => {
        const t = Number(tr.time_sec) - t0;
        return { t, ta: t - 0.6, tb: t + 0.6, kind: "TURN", angle: tr.angle_deg, dir: tr.direction || "" };
      });
  }

  function ingestResult(res, kind) {
    pause();
    S.result = res;
    S.kind = kind;
    S.mode = ["live", "fixed_lag", "offline"].includes(res.inference_mode) ? res.inference_mode : "offline";
    S.statusKey = resolveStatusKey(res);
    S.gt = extractGt(res);

    const motion = res.motion_summary || {};
    const ghostRaw = Array.isArray(motion.ghost_points) ? motion.ghost_points : [];
    S.t0 = ghostRaw.length && isNum(ghostRaw[0].t) ? Number(ghostRaw[0].t) : 0;
    prepareGhost(ghostRaw);

    S.snaps = Array.isArray(res.snapshots) ? res.snapshots : [];
    S.snapTimes = S.snaps.map((s) => Number(s.time_sec) - S.t0);
    S.maneuvers = collectManeuvers(res);
    S.manState = "";
    S.cutoffT = isNum(res.anonymity_cutoff_sec) ? Number(res.anonymity_cutoff_sec) - S.t0 : null;

    const lastSnap = S.snapTimes.length ? S.snapTimes[S.snapTimes.length - 1] : 0;
    const lastGhost = S.ghost.length ? S.ghost[S.ghost.length - 1].t : 0;
    S.duration = Math.max(Number(motion.duration_sec) || 0, lastSnap, lastGhost, 0.1);

    const cands = candidates();
    S.selectedRank = cands.length ? cands[0].rank : 1;
    S.symRanks = computeSymRanks(res);
    const hasTimed = cands.some((c) => Array.isArray(c.timed_points) && c.timed_points.length);
    S.replaySource = isLive() || !hasTimed ? "causal" : "map";

    S.t = 0;
    S.lastSnapIdx = -2;
    S.lastPoseKey = "";
    S.causalTrailIdx = -2;
    S.causalTrail = [];
    S.revealed = !isLive();
    S.revealFitDone = !isLive();

    if (res.map_summary && (!S.activeMap || S.activeMap.cache_key !== res.map_summary.cache_key)) {
      setActiveMap(res.map_summary);
    }

    setSpeed(kind === "bench" ? 4 : 1);
    renderStatus();
    renderPosterior();
    renderRunline();
    renderHypotheses();
    renderScorecard();
    renderManeuvers();
    renderCutoff();
    renderTicks();
    renderReplaySourceControls();
    setupVideo();
    renderVideoScorecard();

    dom.mapHud.classList.remove("hidden");
    dom.lyrGroundTruth.disabled = !hasGT();
    dom.playBtn.disabled = false;
    dom.stepBackBtn.disabled = false;
    dom.stepFwdBtn.disabled = false;
    dom.scrubber.disabled = false;

    renderRoutes();
    applyLayerVisibility();
    fitForNewResult();
    frame(0, true);
    play();
    if (kind !== "bench") revealVideoResult();
  }

  function clearResult() {
    pause();
    S.result = null;
    S.kind = null;
    S.statusKey = null;
    S.gt = [];
    S.revealFitDone = true;
    S.snaps = [];
    S.snapTimes = [];
    S.ghost = [];
    S.ghostBounds = null;
    S.maneuvers = [];
    S.manState = "";
    S.cutoffT = null;
    S.symRanks = new Set();
    S.duration = 0;
    S.t = 0;
    S.lastSnapIdx = -2;
    S.lastPoseKey = "";
    S.causalTrailIdx = -2;
    S.causalTrail = [];
    S.revealed = true;
    teardownVideo();

    setStateClass(dom.statusBadge, "st-idle");
    dom.statusBadgeText.textContent = "STANDBY";
    dom.statusBadgeConf.textContent = "";
    dom.solveTime.textContent = "—";

    setStateClass(dom.assessment, "st-idle");
    dom.assessState.textContent = "STANDBY";
    dom.assessMode.textContent = "";
    dom.assessText.textContent = S.activeMap
      ? "Run a video or a blind benchmark against the active map."
      : "Load a map, then run a video or a blind benchmark.";
    dom.hypModeNote.classList.add("hidden");
    dom.hypCount.textContent = "0";
    dom.hypList.replaceChildren();

    [
      [dom.pP25, dom.pP25Bar],
      [dom.pP100, dom.pP100Bar],
      [dom.pP1000, dom.pP1000Bar],
      [dom.pNull, dom.pNullBar],
      [dom.pCoverage, dom.pCoverageBar],
    ].forEach(([v, b]) => {
      v.textContent = "—";
      setValueClass(v, null);
      b.style.width = "0%";
    });
    dom.pNeff.textContent = "—";
    setValueClass(dom.pNeff, null);
    dom.pMargin.textContent = "margin —";
    dom.pEntropy.textContent = "—";
    dom.pEntropyGrade.textContent = "—";
    setValueClass(dom.pEntropyGrade, null);

    dom.retrievalTag.textContent = "RETRIEVAL";
    dom.retrievalTag.classList.remove("tag-3ch");
    dom.retrievalLine.textContent = "No run yet.";
    dom.retrievalLine.title = "";
    dom.runMetaLine.textContent = "";

    dom.scorecard.classList.add("hidden");
    dom.videoScorecard.classList.add("hidden");
    renderManeuvers();
    renderCutoff();
    dom.scrubberTicks.replaceChildren();

    dom.playBtn.disabled = true;
    dom.stepBackBtn.disabled = true;
    dom.stepFwdBtn.disabled = true;
    dom.scrubber.disabled = true;
    dom.scrubber.value = "0";
    dom.playbackTime.textContent = "0:00.0 / 0:00.0";
    dom.playbackStep.textContent = "STEP — / —";
    dom.pbSpread.textContent = "—";
    dom.pbSpread.className = "mono";
    dom.pbEss.textContent = "—";
    renderReplaySourceControls();

    dom.mapHud.classList.add("hidden");
    dom.lyrGroundTruth.disabled = true;

    if (S.mapReady) {
      ["alt", "gt", "sel", "trail", "particles", "unc", "markers", "beacon"].forEach((id) => setData(id, fc()));
    }
    applyLayerVisibility();
    resetOdoReadouts();
    drawOdometry(0);
  }

  // ------------------------------------------------------------------------
  // Result panels
  // ------------------------------------------------------------------------
  function renderStatus() {
    const res = S.result;
    const key = S.statusKey;
    const meta = finalMeta();
    setStateClass(dom.statusBadge, meta.cls);
    dom.statusBadgeText.textContent = meta.label;
    dom.statusBadgeConf.textContent = key === "OUT_OF_MAP" ? "" : fmtPct(res.top_confidence_pct);
    dom.solveTime.textContent = fmtMs(isNum(res.total_ms) ? res.total_ms : res.pf_ms);

    const cal = res.calibration || {};
    let detail = "";
    switch (key) {
      case "PINPOINT_LOCK":
        detail = `P(100 m) = ${fmtProb(cal.p_100)}, margin ${fmtFixed(res.margin_over_second_pct, 1)} pts over #2.`;
        break;
      case "ROAD_IDENTIFIED":
        detail = `P(100 m) = ${fmtProb(cal.p_100)}, N_eff = ${fmtFixed(cal.n_eff_modes, 2)}.`;
        break;
      case "REGION_IDENTIFIED":
        detail = `P(1 km) = ${fmtProb(cal.p_1000)}, P(100 m) = ${fmtProb(cal.p_100)}.`;
        break;
      case "MULTI_MODAL_SYMMETRY":
        detail = `${S.symRanks.size} symmetric hypotheses within Δscore ≤ ${SYM_SCORE_DELTA} (N_eff = ${fmtFixed(cal.n_eff_modes, 2)}).`;
        break;
      case "OUT_OF_MAP":
        detail = `P_null = ${fmtProb(cal.p_null)} on ${S.activeMap?.name || "the active map"}.`;
        break;
      default:
        detail = `N_eff = ${fmtFixed(cal.n_eff_modes, 2)}, final spread ${fmtMeters(res.final_spread_m)}.`;
    }
    setStateClass(dom.assessment, meta.cls);
    dom.assessState.textContent = meta.label;
    const kindLabel = S.kind === "bench" ? "BENCHMARK" : S.kind === "sample" ? "REFERENCE" : "VIDEO";
    dom.assessMode.textContent = `${MODE_SHORT[S.mode]} · ${kindLabel}`;
    dom.assessText.textContent = `${meta.text} ${detail}`;

    let note = "";
    if (isLive()) {
      note =
        "Strict causal replay: the beacon uses only snapshot i at time t. Final hypotheses are drawn on the map once playback reaches the end of the clip.";
    } else if (S.mode === "fixed_lag") {
      note = "Fixed-lag run: MAP replay uses bounded look-ahead. Switch REPLAY to Causal to view forward-filter convergence.";
    } else {
      note = "Offline run: MAP replay is smoothed over the full clip. Switch REPLAY to Causal to view forward-filter convergence.";
    }
    dom.hypModeNote.textContent = note;
    dom.hypModeNote.classList.remove("hidden");
  }

  function setProb(valEl, barEl, p) {
    valEl.textContent = fmtProb(p);
    barEl.style.width = isNum(p) ? `${clamp(Number(p) * 100, 0, 100).toFixed(1)}%` : "0%";
  }

  function renderPosterior() {
    const res = S.result;
    const cal = res.calibration || {};
    setProb(dom.pP25, dom.pP25Bar, cal.p_25);
    setProb(dom.pP100, dom.pP100Bar, cal.p_100);
    setProb(dom.pP1000, dom.pP1000Bar, cal.p_1000);
    setProb(dom.pNull, dom.pNullBar, cal.p_null);
    setValueClass(dom.pNull, isNum(cal.p_null) ? (cal.p_null >= 0.6 ? "v-bad" : cal.p_null >= 0.15 ? "v-warn" : null) : null);
    setValueClass(dom.pP100, isNum(cal.p_100) && cal.p_100 >= 0.8 ? "v-good" : null);

    dom.pNeff.textContent = fmtFixed(cal.n_eff_modes, 2);
    setValueClass(dom.pNeff, isNum(cal.n_eff_modes) && cal.n_eff_modes >= 1.85 ? "v-warn" : null);
    dom.pMargin.textContent = isNum(res.margin_over_second_pct)
      ? `margin ${fmtFixed(res.margin_over_second_pct, 1)}`
      : "margin —";
    dom.pMargin.title = "Confidence margin of #1 over #2 (percentage points)";

    dom.pCoverage.textContent = fmtPct(res.coverage_pct);
    dom.pCoverageBar.style.width = isNum(res.coverage_pct) ? `${clamp(Number(res.coverage_pct), 0, 100)}%` : "0%";

    const ent = res.entropy || {};
    if (isNum(ent.entropy_bits)) {
      dom.pEntropy.textContent = fmtFixed(ent.entropy_bits, 1);
      const grade = String(ent.grade || "—");
      dom.pEntropyGrade.textContent = grade;
      dom.pEntropyGrade.title = `${fmtInt(ent.maneuver_count)} maneuvers · ${fmtMeters(ent.total_dist_m)} · ${fmtFixed(ent.total_abs_turn_deg, 0)}° total |turn| · ${fmtInt(ent.roundabout_chicane_count)} RB/chicane`;
      setValueClass(
        dom.pEntropyGrade,
        grade === "INSUFFICIENT" ? "v-bad" : grade === "LOW" ? "v-warn" : grade === "HIGH" ? "v-good" : null
      );
    } else {
      dom.pEntropy.textContent = "—";
      dom.pEntropyGrade.textContent = S.kind === "bench" ? "n/a · synthetic" : "not reported";
      dom.pEntropyGrade.title = "";
      setValueClass(dom.pEntropyGrade, null);
    }
  }

  function renderRunline() {
    const res = S.result;
    const rm = res.retrieval_meta || {};
    const edges = isNum(rm.graph_edges) ? rm.graph_edges : res.map_summary?.num_edges;
    if (rm.used_3channel) {
      dom.retrievalTag.textContent = "3-CHANNEL";
      dom.retrievalTag.classList.add("tag-3ch");
      dom.retrievalLine.textContent = `3-Channel Retrieval: ${fmtInt(rm.corridors_searched || 0)} corridors searched in ${fmtMs(rm.retrieval_ms)} across ${fmtInt(edges)} edges`;
      const corr = Array.isArray(rm.corridor_edges) ? rm.corridor_edges.map((e, i) => `C${i + 1}: ${fmtInt(e)} edges, ${rm.halo_rings?.[i] ?? "—"} halo rings`) : [];
      dom.retrievalLine.title = corr.length ? corr.join("\n") : "No corridor matched the motion signature.";
    } else {
      dom.retrievalTag.textContent = "DIRECT";
      dom.retrievalTag.classList.remove("tag-3ch");
      dom.retrievalLine.textContent = `Direct beam search · single corridor · ${fmtInt(edges)} edges (city scale)`;
      dom.retrievalLine.title = "Graph at or below the 28,000-edge city-scale threshold; Stage 2+3 beam runs on the full graph.";
    }
    const meta = [
      MODE_SHORT[S.mode],
      `PF ${fmtMs(res.pf_ms)}`,
      `total ${fmtMs(res.total_ms)}`,
      `anchors ${fmtInt(res.anchors_used)}/${fmtInt(res.anchor_candidates)}`,
      `${fmtInt(res.n_particles)} particles`,
      `${fmtInt(res.n_steps)} steps`,
    ];
    dom.runMetaLine.textContent = meta.join(" · ");
  }

  function hypCardHtml(c, sym) {
    const conf = clamp(Number(c.confidence_pct) || 0, 0, 100);
    const streets =
      Array.isArray(c.street_names) && c.street_names.length
        ? c.street_names.map((s) => `<span>${escapeHtml(s || "Unnamed")}</span>`).join('<span class="sep">→</span>')
        : '<span class="v-dim">Unnamed road segments</span>';
    const tags = [];
    if (sym) tags.push('<span class="tag tag-warn mono">SYM</span>');
    if (isNum(c.corridor_rank)) tags.push(`<span class="tag mono" title="Retrieval corridor rank">C${c.corridor_rank}</span>`);
    if (typeof c.strict_pass === "boolean") {
      tags.push(c.strict_pass ? '<span class="tag tag-installed mono">PASS</span>' : '<span class="tag tag-bad mono">FAIL</span>');
    }
    const kv = (k, v) => `<span class="hc-kv"><span class="hc-k">${k}</span><span class="hc-v mono">${v}</span></span>`;
    let gt = "";
    if (isNum(c.endpoint_error_m)) {
      gt =
        '<span class="hc-gt mono">' +
        `<span>End <b class="${errClass(c.endpoint_error_m)}">${fmtMeters(c.endpoint_error_m)}</b></span>` +
        `<span>Sym <b class="${errClass(c.mean_route_error_m)}">${fmtMeters(c.mean_route_error_m)}</b></span>` +
        `<span>Overlap <b>${fmtPct(c.directed_overlap_pct, 0)}</b></span>` +
        "</span>";
    }
    return (
      `<span class="hc-top"><span class="hc-rank mono">#${c.rank}</span><span class="hc-conf mono">${conf.toFixed(1)}%</span><span class="hc-tags">${tags.join("")}</span></span>` +
      `<span class="hc-bar"><i style="width:${Math.max(1.5, conf).toFixed(1)}%"></i></span>` +
      '<span class="hc-grid">' +
      kv("S3 score", fmtFixed(c.stage3_score, 2)) +
      kv("Hdg MAE", isNum(c.heading_mae_deg) ? `${fmtFixed(c.heading_mae_deg, 1)}°` : "—") +
      kv("Shape RMS", isNum(c.shape_rms_m) ? `${fmtFixed(c.shape_rms_m, 1)} m` : "—") +
      kv("Coverage", fmtPct(c.coverage_pct)) +
      kv("Est scale", isNum(c.est_speed_scale) ? `${fmtFixed(c.est_speed_scale, 3)}×` : "—") +
      kv("Length", fmtMeters(c.matched_dist_m)) +
      "</span>" +
      `<span class="hc-streets">${streets}</span>` +
      gt
    );
  }

  function renderHypotheses() {
    const cands = candidates();
    dom.hypCount.textContent = String(cands.length);
    if (!cands.length) {
      const li = document.createElement("li");
      li.className = "hyp-empty";
      li.textContent =
        S.statusKey === "OUT_OF_MAP"
          ? "No hypotheses — the trajectory does not match the active region."
          : "No hypotheses returned.";
      dom.hypList.replaceChildren(li);
      return;
    }
    const nodes = cands.map((c) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      const sym = S.symRanks.has(c.rank);
      btn.type = "button";
      btn.className = `hcard${sym ? " sym" : ""}${c.rank === S.selectedRank ? " selected" : ""}`;
      btn.dataset.rank = String(c.rank);
      if (c.rank === S.selectedRank) btn.setAttribute("aria-current", "true");
      btn.setAttribute("aria-label", `Hypothesis ${c.rank}, ${fmtPct(c.confidence_pct)} confidence${sym ? ", symmetric mode" : ""}`);
      btn.innerHTML = hypCardHtml(c, sym);
      btn.addEventListener("click", () => selectCandidate(c.rank, true));
      li.appendChild(btn);
      return li;
    });
    dom.hypList.replaceChildren(...nodes);
  }

  function selectCandidate(rank, focus) {
    if (!S.result) return;
    S.selectedRank = rank;
    dom.hypList.querySelectorAll(".hcard").forEach((el) => {
      const on = Number(el.dataset.rank) === rank;
      el.classList.toggle("selected", on);
      if (on) el.setAttribute("aria-current", "true");
      else el.removeAttribute("aria-current");
    });
    if (isLive() && !S.revealed) {
      pause();
      seek(S.duration);
    }
    S.lastPoseKey = "";
    renderRoutes();
    applyLayerVisibility();
    frame(S.t, true);
    if (focus) fitCandidate(rank);
  }

  function errClass(m) {
    if (!isNum(m)) return "";
    const v = Number(m);
    if (v <= 50) return "v-good";
    if (v <= 150) return "v-warn";
    return "v-bad";
  }

  function renderScorecard() {
    const res = S.result;
    const ev = res.eval;
    if (!ev || !res.ground_truth) {
      dom.scorecard.classList.add("hidden");
      return;
    }
    dom.scorecard.classList.remove("hidden");
    dom.scSeed.textContent = isNum(res.seed) ? `seed ${res.seed}` : "seed —";

    dom.scEndpoint.textContent = fmtMeters(ev.top1_error_m);
    setValueClass(dom.scEndpoint, errClass(ev.top1_error_m) || null);
    dom.scSymmetric.textContent = fmtMeters(ev.top1_mean_route_error_m);
    setValueClass(dom.scSymmetric, errClass(ev.top1_mean_route_error_m) || null);
    dom.scOverlap.textContent = fmtPct(ev.top1_overlap_pct, 1);
    const ov = Number(ev.top1_overlap_pct);
    setValueClass(dom.scOverlap, isNum(ov) ? (ov >= 80 ? "v-good" : ov >= 50 ? "v-warn" : "v-bad") : null);
    dom.scRank.textContent = isNum(ev.matched_rank) ? `#${ev.matched_rank}` : "MISS";
    setValueClass(dom.scRank, ev.matched_rank === 1 ? "v-good" : isNum(ev.matched_rank) ? "v-warn" : "v-bad");
    dom.scPass.textContent = ev.top1_strict_pass ? "PASS" : "FAIL";
    setValueClass(dom.scPass, ev.top1_strict_pass ? "v-good" : "v-bad");
    dom.scTop3.textContent = fmtMeters(ev.best_top3_error_m);
    setValueClass(dom.scTop3, errClass(ev.best_top3_error_m) || null);

    const est = candidates()[0]?.est_speed_scale;
    const inj = res.ground_truth.injected_scale_error;
    if (isNum(est) && isNum(inj) && Number(inj) > 0) {
      dom.scScale.textContent = `${fmtFixed(est, 3)}× / ${(1 / Number(inj)).toFixed(3)}×`;
    } else {
      dom.scScale.textContent = isNum(est) ? `${fmtFixed(est, 3)}× / —` : "—";
    }
    dom.scScale.title = `Injected: scale ${fmtFixed(inj, 2)}×, yaw noise ${fmtFixed(res.ground_truth.injected_yaw_noise_deg, 1)} °/s · route ${fmtMeters(res.ground_truth.total_dist_m)}, ${fmtInt(res.ground_truth.turn_count)} turns`;
  }

  // Real-video ground-truth verification (reference clips via /api/benchmarks/run-sample).
  function renderVideoScorecard() {
    const res = S.result;
    const card = dom.videoScorecard;
    const ev = res && res.evaluation && typeof res.evaluation === "object" ? res.evaluation : null;
    const outside = Boolean(res) && res.gt_in_active_map === false;
    if (!res || S.kind === "bench" || (!ev && !outside)) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");

    const id = res.sample_drive_id ? String(res.sample_drive_id) : "";
    dom.vsDrive.textContent = id ? shortDriveId(id) : res.filename || "—";
    dom.vsDrive.title = [id, res.sample_region].filter(Boolean).join(" · ");

    dom.vsGrid.classList.toggle("hidden", outside);
    dom.vsNote.classList.toggle("hidden", !outside);
    if (outside) {
      const rejected = S.statusKey === "OUT_OF_MAP";
      dom.vsVerdict.textContent = rejected ? "Correctly rejected · OUT OF MAP" : `Expected OUT OF MAP · got ${finalMeta().label}`;
      setValueClass(dom.vsVerdict, rejected ? "v-good" : "v-warn");
      return;
    }

    dom.vsEndpoint.textContent = fmtMeters(ev.endpoint_error_m);
    setValueClass(dom.vsEndpoint, errClass(ev.endpoint_error_m) || null);
    dom.vsSymmetric.textContent = fmtMeters(ev.symmetric_route_error_m);
    setValueClass(dom.vsSymmetric, errClass(ev.symmetric_route_error_m) || null);
    dom.vsOverlap.textContent = fmtPct(ev.directed_overlap_pct, 1);
    const ov = Number(ev.directed_overlap_pct);
    setValueClass(dom.vsOverlap, isNum(ev.directed_overlap_pct) ? (ov >= 80 ? "v-good" : ov >= 50 ? "v-warn" : "v-bad") : null);
    const rank = ev.best_matching_rank;
    dom.vsRank.textContent = isNum(rank) ? `#${rank}` : "MISS";
    setValueClass(dom.vsRank, Number(rank) === 1 ? "v-good" : isNum(rank) ? "v-warn" : "v-bad");
    if (typeof ev.strict_pass === "boolean") {
      dom.vsPass.textContent = ev.strict_pass ? "PASS" : "FAIL";
      setValueClass(dom.vsPass, ev.strict_pass ? "v-good" : "v-bad");
    } else {
      dom.vsPass.textContent = "—";
      setValueClass(dom.vsPass, null);
    }
    dom.vsTop3.textContent = fmtMeters(ev.best_top3_mean_error_m);
    setValueClass(dom.vsTop3, errClass(ev.best_top3_mean_error_m) || null);
  }

  // Bring the synced (blurred) preview + GT card into view inside the left rail.
  function revealVideoResult() {
    const visible = (el) => !el.classList.contains("hidden");
    const first = visible(dom.videoPreview) ? dom.videoPreview : visible(dom.videoScorecard) ? dom.videoScorecard : null;
    if (!first) return;
    if (dom.paneVideo.classList.contains("hidden")) selectTab("video");
    const last = visible(dom.videoScorecard) ? dom.videoScorecard : first;
    requestAnimationFrame(() => {
      const rail = first.closest(".rail");
      if (!rail) return;
      const rr = rail.getBoundingClientRect();
      const a = first.getBoundingClientRect();
      const b = last.getBoundingClientRect();
      const margin = 10;
      if (a.top >= rr.top + margin && b.bottom <= rr.bottom - margin) return;
      const top = Math.max(0, rail.scrollTop + (a.top - rr.top) - margin);
      rail.scrollTo({ top, behavior: prefersReducedMotion() ? "auto" : "smooth" });
    });
  }

  function renderManeuvers() {
    const list = S.maneuvers;
    dom.maneuverCount.textContent = String(list.length);
    if (!list.length) {
      const tr = document.createElement("tr");
      tr.className = "empty";
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = S.result ? "No maneuvers above detection threshold." : "No trajectory loaded.";
      tr.appendChild(td);
      dom.maneuverList.replaceChildren(tr);
      return;
    }
    const rows = list.map((m, i) => {
      const tr = document.createElement("tr");
      tr.tabIndex = 0;
      tr.dataset.i = String(i);
      tr.title = `Seek to M${i + 1}`;
      tr.innerHTML =
        `<td>M${i + 1}</td>` +
        `<td>${fmtClock(m.t)}</td>` +
        `<td>${escapeHtml(MANEUVER_LABEL[m.kind] || m.kind)}</td>` +
        `<td class="num">${fmtSigned(m.angle, 0, "°")}</td>` +
        `<td>${escapeHtml(DIR_LABEL[m.dir] || m.dir || "—")}</td>`;
      const go = () => {
        pause();
        seek(Math.max(0, m.ta - 0.3));
      };
      tr.addEventListener("click", go);
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          go();
        }
      });
      return tr;
    });
    dom.maneuverList.replaceChildren(...rows);
  }

  function highlightManeuvers(t) {
    if (!S.maneuvers.length) return;
    let key = "";
    const states = S.maneuvers.map((m) => {
      const s = t >= m.ta - 0.3 && t <= m.tb + 0.3 ? "c" : t > m.tb + 0.3 ? "p" : "f";
      key += s;
      return s;
    });
    if (key === S.manState) return;
    S.manState = key;
    dom.maneuverList.querySelectorAll("tr[data-i]").forEach((tr) => {
      const s = states[Number(tr.dataset.i)];
      tr.classList.toggle("current", s === "c");
      tr.classList.toggle("passed", s === "p");
    });
  }

  function renderCutoff() {
    const res = S.result;
    if (!res) {
      dom.cutoffBadge.textContent = "—";
      setValueClass(dom.cutoffBadge, null);
      dom.cutoffSafe.style.width = "100%";
      dom.cutoffExposed.style.width = "0%";
      dom.cutoffPin.classList.add("hidden");
      dom.cutoffPlayhead.style.left = "0%";
      dom.cutoffCaption.textContent = `Posterior collapse time (spread ≤ ${CUTOFF_SPREAD_M} m).`;
      dom.cutoffCaption.title = `Time at which the posterior collapses to a unique location (spread ≤ ${CUTOFF_SPREAD_M} m).`;
      return;
    }
    const dur = Math.max(S.duration, 0.1);
    if (S.cutoffT === null) {
      dom.cutoffSafe.style.width = "100%";
      dom.cutoffExposed.style.width = "0%";
      dom.cutoffPin.classList.add("hidden");
      if (S.statusKey === "OUT_OF_MAP") {
        dom.cutoffBadge.textContent = "NO COLLAPSE";
        dom.cutoffCaption.textContent = "Out of map — no unique location on this region.";
        dom.cutoffCaption.title = "Out of map — no unique location was established on the active region.";
      } else {
        dom.cutoffBadge.textContent = "NOT REACHED";
        dom.cutoffCaption.textContent = `Spread never ≤ ${CUTOFF_SPREAD_M} m — whole clip stays anonymous.`;
        dom.cutoffCaption.title = `Spread never held below ${CUTOFF_SPREAD_M} m — the clip stayed geometrically ambiguous throughout.`;
      }
      setValueClass(dom.cutoffBadge, "v-good");
      return;
    }
    const pct = clamp((S.cutoffT / dur) * 100, 0, 100);
    dom.cutoffSafe.style.width = `${pct.toFixed(2)}%`;
    dom.cutoffExposed.style.width = `${(100 - pct).toFixed(2)}%`;
    dom.cutoffPin.style.left = `${pct.toFixed(2)}%`;
    dom.cutoffPin.classList.remove("hidden");
    const step = isNum(res.anonymity_cutoff_step) ? ` · STEP ${res.anonymity_cutoff_step}` : "";
    dom.cutoffBadge.textContent = `${fmtClock(S.cutoffT)}${step}`;
    setValueClass(dom.cutoffBadge, "v-warn");
    dom.cutoffCaption.textContent = `Unique after ${fmtClock(S.cutoffT)} (${pct.toFixed(0)}%) — earlier footage remains anonymous.`;
    dom.cutoffCaption.title = `Unique after ${fmtClock(S.cutoffT)} (${pct.toFixed(0)}% of clip). Footage before this instant does not single out a location at ≤ ${CUTOFF_SPREAD_M} m.`;
  }

  function renderTicks() {
    const dur = Math.max(S.duration, 0.1);
    const nodes = [];
    S.maneuvers.forEach((m) => {
      const el = document.createElement("span");
      el.className = "pb-tick";
      el.style.left = `${clamp((m.t / dur) * 100, 0, 100).toFixed(2)}%`;
      nodes.push(el);
    });
    if (S.cutoffT !== null) {
      const el = document.createElement("span");
      el.className = "pb-tick tk-cutoff";
      el.style.left = `${clamp((S.cutoffT / dur) * 100, 0, 100).toFixed(2)}%`;
      el.title = "Anonymity cutoff";
      nodes.push(el);
    }
    dom.scrubberTicks.replaceChildren(...nodes);
  }

  function renderReplaySourceControls() {
    const has = Boolean(S.result);
    const live = isLive();
    const hasTimed = candidates().some((c) => Array.isArray(c.timed_points) && c.timed_points.length);
    const mapBtn = dom.replaySourceGroup.querySelector('[data-source="map"]');
    const causalBtn = dom.replaySourceGroup.querySelector('[data-source="causal"]');
    mapBtn.disabled = !has || live || !hasTimed;
    mapBtn.title = live
      ? "Unavailable for LIVE runs — strict causality"
      : !hasTimed && has
      ? "No reconstructed route available"
      : "Final smoothed MAP reconstruction (uses the full clip)";
    causalBtn.disabled = !has;
    setSeg(dom.replaySourceGroup, "source", has ? effectiveSource() : "map");
  }

  // ------------------------------------------------------------------------
  // Playback
  // ------------------------------------------------------------------------
  function setSpeed(v) {
    S.speed = Number(v) || 1;
    setSeg(dom.speedGroup, "speed", String(S.speed));
    if (S.hasVideo) dom.syncedVideo.playbackRate = clamp(S.speed, 0.25, 16);
  }

  function setPlayIcon(playing) {
    dom.playIcon.setAttribute("href", playing ? "#i-pause" : "#i-play");
    dom.playBtn.classList.toggle("is-playing", playing);
    dom.playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
  }

  function play() {
    if (!S.result) return;
    if (S.t >= S.duration - 1e-3) seek(0);
    S.playing = true;
    S.lastTs = null;
    setPlayIcon(true);
    const v = dom.syncedVideo;
    if (S.hasVideo && v.getAttribute("src")) {
      v.playbackRate = clamp(S.speed, 0.25, 16);
      const vd = Number.isFinite(v.duration) ? v.duration : Infinity;
      if (S.t < vd - 0.05) v.play().catch(() => {});
    }
    cancelAnimationFrame(S.rafId);
    S.rafId = requestAnimationFrame(loop);
  }

  function pause() {
    S.playing = false;
    S.lastTs = null;
    cancelAnimationFrame(S.rafId);
    S.rafId = null;
    setPlayIcon(false);
    if (S.hasVideo && !dom.syncedVideo.paused) dom.syncedVideo.pause();
  }

  function togglePlay() {
    if (!S.result) return;
    if (S.playing) pause();
    else play();
  }

  function seek(t) {
    if (!S.result) return;
    S.t = clamp(Number(t) || 0, 0, S.duration);
    const v = dom.syncedVideo;
    if (S.hasVideo && v.readyState >= 1 && Number.isFinite(v.duration)) {
      try {
        v.currentTime = Math.min(S.t, v.duration);
      } catch {
        /* ignore */
      }
    }
    S.lastTs = null;
    frame(S.t, true);
  }

  function loop(ts) {
    if (!S.playing) return;
    const v = dom.syncedVideo;
    const videoDriving = S.hasVideo && !v.paused && !v.ended;
    if (videoDriving) {
      S.t = Math.min(v.currentTime, S.duration);
    } else if (S.lastTs !== null) {
      S.t = Math.min(S.duration, S.t + Math.min(0.1, (ts - S.lastTs) / 1000) * S.speed);
    }
    S.lastTs = ts;

    if (S.t >= S.duration - 1e-4) {
      S.t = S.duration;
      frame(S.t, true);
      pause();
      onPlaybackEnd();
      return;
    }
    frame(S.t, false);
    S.rafId = requestAnimationFrame(loop);
  }

  function onPlaybackEnd() {
    const c = selectedCandidate();
    if (c && Array.isArray(c.geojson_coords) && c.geojson_coords.length >= 2) fitCandidate(c.rank);
  }

  function snapIndexAt(t) {
    const ts = S.snapTimes;
    if (!ts.length || t < ts[0] - 1e-6) return -1;
    let lo = 0;
    let hi = ts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (ts[mid] <= t + 1e-6) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function stepSnapshot(dir) {
    if (!S.result) return;
    pause();
    const ts = S.snapTimes;
    if (!ts.length) {
      seek(S.t + dir * 1);
      return;
    }
    const idx = snapIndexAt(S.t);
    let target;
    if (dir > 0) {
      const next = ts.find((x) => x > S.t + 1e-3);
      target = next === undefined ? S.duration : next;
    } else {
      const cur = idx >= 0 ? ts[idx] : 0;
      target = S.t - cur > 0.05 ? cur : idx > 0 ? ts[idx - 1] : 0;
    }
    seek(target);
  }

  // Causal pose: STRICTLY from snapshot i (last snapshot with time_sec <= t). No look-ahead,
  // no interpolation toward snapshot i+1, never derived from retrospective timed_points.
  function causalPose(snap) {
    if (!snap || !isNum(snap.best_lat) || !isNum(snap.best_lon)) return null;
    return {
      lat: Number(snap.best_lat),
      lon: Number(snap.best_lon),
      hdg: isNum(snap.best_heading_deg) ? Number(snap.best_heading_deg) : null,
      street: snap.best_street || "",
      conf: snap.local_confidence_pct,
      spread: snap.spread_m,
      pinned: Boolean(snap.is_pinpointed),
      state: snap.is_pinpointed ? "lock" : "track",
    };
  }

  function causalTrail(idx) {
    if (idx === S.causalTrailIdx) return S.causalTrail;
    const out = [];
    for (let i = 0; i <= idx && i < S.snaps.length; i += 1) {
      const s = S.snaps[i];
      if (isNum(s.best_lat) && isNum(s.best_lon)) out.push([Number(s.best_lon), Number(s.best_lat)]);
    }
    S.causalTrailIdx = idx;
    S.causalTrail = out;
    return out;
  }

  // MAP pose: final reconstruction along the selected candidate (offline / fixed-lag only).
  function mapPose(t) {
    const c = selectedCandidate();
    const tp = c && Array.isArray(c.timed_points) ? c.timed_points : null;
    if (!tp || !tp.length) return null;
    const mk = (p, extra) => ({
      lat: Number(p.lat),
      lon: Number(p.lon),
      hdg: isNum(p.hdg) ? Number(p.hdg) : null,
      street: p.street || "",
      conf: c.confidence_pct,
      spread: null,
      pinned: false,
      state: finalMeta().beacon,
      ...extra,
    });
    const last = tp.length - 1;
    if (t <= tp[0].t) return { pose: mk(tp[0]), trail: [[tp[0].lon, tp[0].lat]] };
    if (t >= tp[last].t) return { pose: mk(tp[last]), trail: tp.map((p) => [p.lon, p.lat]) };
    let lo = 0;
    let hi = last;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (tp[mid].t <= t) lo = mid;
      else hi = mid;
    }
    const a = tp[lo];
    const b = tp[hi];
    const f = clamp((t - a.t) / Math.max(b.t - a.t, 1e-6), 0, 1);
    const lon = a.lon + (b.lon - a.lon) * f;
    const lat = a.lat + (b.lat - a.lat) * f;
    let hdg = null;
    if (isNum(a.hdg) && isNum(b.hdg)) {
      const dh = ((((b.hdg - a.hdg + 540) % 360) + 360) % 360) - 180;
      hdg = (((a.hdg + dh * f) % 360) + 360) % 360;
    }
    const trail = [];
    for (let i = 0; i <= lo; i += 1) trail.push([tp[i].lon, tp[i].lat]);
    trail.push([lon, lat]);
    return {
      pose: mk(a, { lat, lon, hdg, street: f < 0.5 ? a.street || b.street || "" : b.street || a.street || "" }),
      trail,
    };
  }

  function spreadClass(m) {
    if (!isNum(m)) return "";
    if (m <= CUTOFF_SPREAD_M) return "v-good";
    if (m <= 650) return "v-warn";
    return "";
  }

  function frame(t, force) {
    const res = S.result;
    if (!res) return;
    const dur = Math.max(S.duration, 0.1);
    const frac = clamp(t / dur, 0, 1);

    dom.scrubber.value = String(Math.round(frac * 1000));
    dom.playbackTime.textContent = `${fmtClock(t)} / ${fmtClock(dur)}`;
    dom.cutoffPlayhead.style.left = `${(frac * 100).toFixed(2)}%`;
    if (S.hasVideo) dom.videoTimestamp.textContent = fmtClock(t);

    const idx = snapIndexAt(t);
    const snap = idx >= 0 ? S.snaps[idx] : null;
    const nSteps = isNum(res.n_steps) ? res.n_steps : "—";
    dom.playbackStep.textContent = snap ? `STEP ${snap.step} / ${nSteps}` : `STEP — / ${nSteps}`;
    dom.pbSpread.textContent = snap ? fmtMeters(snap.spread_m) : "—";
    dom.pbSpread.className = `mono ${snap ? spreadClass(snap.spread_m) : ""}`.trim();
    dom.pbEss.textContent = snap && isNum(snap.ess) ? fmtInt(snap.ess) : "—";

    if (force || idx !== S.lastSnapIdx) {
      S.lastSnapIdx = idx;
      renderParticles(snap);
    }

    const revealed = !isLive() || t >= S.duration - 1e-3;
    if (revealed !== S.revealed) {
      S.revealed = revealed;
      S.lastPoseKey = "";
      renderRoutes();
      applyLayerVisibility();
      // LIVE: the answer may only be framed once playback has actually reached the end.
      if (revealed && !S.revealFitDone) {
        S.revealFitDone = true;
        fitResult(true);
      }
    }

    const source = effectiveSource();
    let pose = null;
    let trail = null;
    if (source === "causal") {
      pose = causalPose(snap);
      trail = causalTrail(idx);
    } else {
      const r = mapPose(t);
      if (r) {
        pose = r.pose;
        trail = r.trail;
      }
    }
    const atEndLive = isLive() && revealed;
    const beaconState = pose ? (atEndLive ? finalMeta().beacon : pose.state) : null;

    // Causal pose only changes at snapshot boundaries: skip redundant source updates.
    const poseKey = source === "causal" ? `c${idx}|${beaconState}|${S.selectedRank}` : "";
    if (force || !poseKey || poseKey !== S.lastPoseKey) {
      S.lastPoseKey = poseKey;
      renderBeacon(pose, beaconState, source);
      renderTrail(trail, source);
    }

    updateHud(t, pose, source, snap, atEndLive);
    followPose(pose);
    drawOdometry(t);
    highlightManeuvers(t);
  }

  function updateHud(t, pose, source, snap, atEndLive) {
    const res = S.result;
    const fm = finalMeta();
    let cls;
    let label;
    let conf;
    let srcLabel;
    if (source === "causal") {
      srcLabel = isLive()
        ? "LIVE · STRICT CAUSAL ESTIMATE"
        : S.mode === "fixed_lag"
        ? "FORWARD FILTER · FIXED-LAG RUN"
        : "FORWARD FILTER · OFFLINE RUN";
      if (atEndLive) {
        cls = fm.cls;
        label = fm.label;
        conf = S.statusKey === "OUT_OF_MAP" ? "—" : fmtPct(res.top_confidence_pct);
        srcLabel = "LIVE · FINAL CAUSAL POSTERIOR";
      } else if (!pose) {
        cls = "st-searching";
        label = "SEARCHING";
        conf = "—";
      } else if (pose.pinned) {
        cls = "st-lock";
        label = "CAUSAL LOCK";
        conf = fmtPct(pose.conf);
      } else {
        cls = "st-road";
        label = "TRACKING";
        conf = fmtPct(pose.conf);
      }
    } else {
      srcLabel = S.mode === "fixed_lag" ? "FIXED-LAG RECONSTRUCTION" : "FINAL MAP RECONSTRUCTION";
      cls = fm.cls;
      label = fm.label;
      const c = selectedCandidate();
      conf = c ? `#${c.rank} · ${fmtPct(c.confidence_pct)}` : "—";
    }
    setStateClass(dom.mapHud, cls);
    dom.hudState.textContent = label;
    dom.hudConf.textContent = conf;
    dom.hudSource.textContent = `${srcLabel} · t ${fmtClock(t)}`;
    dom.hudSource.classList.toggle("src-causal", source === "causal");

    if (pose) {
      const hdg = fmtHeading(pose.hdg);
      dom.hudCoords.textContent = hdg ? `${fmtLatLon(pose.lat, pose.lon)}  ${hdg}` : fmtLatLon(pose.lat, pose.lon);
      dom.hudStreet.textContent = pose.street || "Unnamed road";
    } else {
      dom.hudCoords.textContent = "No position estimate";
      dom.hudStreet.textContent =
        S.statusKey === "OUT_OF_MAP" && (source === "map" || atEndLive)
          ? "Trajectory not matched to the active map"
          : "Awaiting anchor maneuver";
    }
    if (source === "causal") {
      dom.hudSpread.textContent = snap
        ? `spread ${fmtMeters(snap.spread_m)} · ESS ${fmtInt(snap.ess)} · step ${snap.step}`
        : "before first filter snapshot";
    } else {
      dom.hudSpread.textContent = `filter spread ${snap ? fmtMeters(snap.spread_m) : "—"} · ${MODE_SHORT[S.mode]}`;
    }
  }

  function followPose(pose) {
    if (!pose || !dom.lyrFollow.checked || !S.mapReady || !S.playing) return;
    const now = performance.now();
    if (now - S.lastFollowTs < 250) return;
    S.lastFollowTs = now;
    S.map.easeTo({
      center: [pose.lon, pose.lat],
      zoom: Math.max(S.map.getZoom(), 15),
      duration: 300,
      essential: true,
    });
  }

  // ------------------------------------------------------------------------
  // Relative odometry canvas (local ENU, millimetre grid)
  // ------------------------------------------------------------------------
  function niceStep(raw) {
    if (!(raw > 0) || !Number.isFinite(raw)) return 10;
    const pow = Math.pow(10, Math.floor(Math.log10(raw)));
    const n = raw / pow;
    const m = n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10;
    return m * pow;
  }

  function ghostAt(t) {
    const g = S.ghost;
    if (!g.length) return null;
    if (t <= g[0].t) return { ...g[0], i: 0 };
    const last = g.length - 1;
    if (t >= g[last].t) return { ...g[last], i: last };
    let lo = 0;
    let hi = last;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (g[mid].t <= t) lo = mid;
      else hi = mid;
    }
    const a = g[lo];
    const b = g[hi];
    const f = clamp((t - a.t) / Math.max(b.t - a.t, 1e-6), 0, 1);
    return {
      t,
      x: a.x + (b.x - a.x) * f,
      y: a.y + (b.y - a.y) * f,
      v: a.v + (b.v - a.v) * f,
      w: a.w + (b.w - a.w) * f,
      s: a.s + (b.s - a.s) * f,
      i: lo,
    };
  }

  function ghostDir(t) {
    // LIVE: backward difference only (no look-ahead). Otherwise centred difference.
    const causal = isLive() && !S.revealed;
    const a = ghostAt(Math.max(0, t - (causal ? 1.0 : 0.5)));
    const b = ghostAt(causal ? t : Math.min(S.duration, t + 0.5));
    if (!a || !b) return null;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    if (Math.hypot(dx, dy) < 0.3) return null;
    return Math.atan2(dy, dx);
  }

  function resetOdoReadouts() {
    dom.odoSpeed.textContent = "—";
    dom.odoYaw.textContent = "—";
    dom.odoDist.textContent = "—";
    dom.odoHdg.textContent = "—";
  }

  function drawOdometry(t) {
    const cv = dom.odoCanvas;
    const stage = cv.parentElement;
    const w = stage.clientWidth;
    const h = stage.clientHeight;
    if (w < 20 || h < 20) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(w * dpr);
    const H = Math.round(h * dpr);
    if (cv.width !== W || cv.height !== H) {
      cv.width = W;
      cv.height = H;
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0D1014";
    ctx.fillRect(0, 0, w, h);

    const pts = S.ghost;
    const pad = 20;
    const padTop = 28; // room for the readout strip
    let scale = 1.5;
    let ox = w / 2;
    let oy = h / 2;
    if (pts.length >= 2 && S.ghostBounds) {
      const b = S.ghostBounds;
      const spanX = Math.max(b.maxX - b.minX, 25);
      const spanY = Math.max(b.maxY - b.minY, 25);
      scale = Math.max(0.005, Math.min((w - 2 * pad) / spanX, (h - pad - padTop) / spanY));
      const cx = (b.minX + b.maxX) / 2;
      const cy = (b.minY + b.maxY) / 2;
      ox = w / 2 - cx * scale;
      oy = padTop + (h - pad - padTop) / 2 + cy * scale;
    }
    const X = (x) => ox + x * scale;
    const Y = (y) => oy - y * scale;

    // Millimetre grid: minor = major / 5
    const major = niceStep(84 / scale);
    const minor = major / 5;
    const gridPass = (step, color) => {
      const x0 = Math.floor((0 - ox) / scale / step) * step;
      const x1 = (w - ox) / scale;
      const y0 = Math.floor((oy - h) / scale / step) * step;
      const y1 = oy / scale;
      ctx.beginPath();
      for (let gx = x0; gx <= x1; gx += step) {
        const px = Math.round(X(gx)) + 0.5;
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
      }
      for (let gy = y0; gy <= y1; gy += step) {
        const py = Math.round(Y(gy)) + 0.5;
        ctx.moveTo(0, py);
        ctx.lineTo(w, py);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.stroke();
    };
    if (minor * scale >= 5) gridPass(minor, "#131820");
    gridPass(major, "#1C232D");

    // Axes through local origin (clip start)
    const axX = Math.round(X(0)) + 0.5;
    const axY = Math.round(Y(0)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, axY);
    ctx.lineTo(w, axY);
    ctx.moveTo(axX, 0);
    ctx.lineTo(axX, h);
    ctx.strokeStyle = "#2A3341";
    ctx.stroke();

    ctx.font = '9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = "#4C5563";
    ctx.textBaseline = "alphabetic";
    if (axY > 10 && axY < h - 4) {
      ctx.textAlign = "right";
      ctx.fillText("E", w - 5, axY - 4);
    }
    if (axX > 4 && axX < w - 12) {
      ctx.textAlign = "left";
      ctx.fillText("N", axX + 4, padTop + 6);
    }
    ctx.textAlign = "right";
    ctx.fillText(`GRID ${fmtDist(major)}`, w - 6, h - 6);

    if (pts.length < 2) {
      ctx.fillStyle = "#4C5563";
      ctx.textAlign = "center";
      ctx.font = '10.5px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillText("NO TRAJECTORY", w / 2, h / 2 + 4);
      resetOdoReadouts();
      return;
    }

    // LIVE before end of clip: draw only motion observed up to t (no look-ahead).
    const causalOnly = isLive() && !S.revealed;

    // Full reconstructed path
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (!causalOnly) {
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(X(p.x), Y(p.y)) : ctx.moveTo(X(p.x), Y(p.y))));
      ctx.strokeStyle = "#3A4556";
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }

    // Traversed portion up to t
    const g = ghostAt(t);
    ctx.beginPath();
    for (let i = 0; i <= g.i; i += 1) {
      const p = pts[i];
      if (i) ctx.lineTo(X(p.x), Y(p.y));
      else ctx.moveTo(X(p.x), Y(p.y));
    }
    ctx.lineTo(X(g.x), Y(g.y));
    ctx.strokeStyle = COLOR.blue2;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Maneuver ticks
    const labelEvery = S.maneuvers.length > 14 ? 2 : 1;
    S.maneuvers.forEach((m, k) => {
      if (causalOnly && t < m.t) return;
      const p = ghostAt(m.t);
      if (!p) return;
      const dir = ghostDir(m.t);
      const nx = dir === null ? 0 : -Math.sin(dir);
      const ny = dir === null ? 1 : Math.cos(dir);
      const px = X(p.x);
      const py = Y(p.y);
      const passed = t >= m.t;
      ctx.beginPath();
      ctx.moveTo(px - nx * 5, py + ny * 5);
      ctx.lineTo(px + nx * 5, py - ny * 5);
      ctx.strokeStyle = passed ? COLOR.amber : "#4C5563";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      if (k % labelEvery === 0) {
        ctx.fillStyle = passed ? "#C7A04A" : "#4C5563";
        ctx.textAlign = "left";
        ctx.font = '9px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillText(`M${k + 1}`, px + nx * 7 + 2, py - ny * 7 + 3);
      }
    });

    // Anonymity cutoff location on path
    if (S.cutoffT !== null && !(causalOnly && t < S.cutoffT)) {
      const c = ghostAt(S.cutoffT);
      if (c) {
        ctx.beginPath();
        ctx.arc(X(c.x), Y(c.y), 4.5, 0, Math.PI * 2);
        ctx.strokeStyle = COLOR.amber;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      }
    }

    // Origin marker (hollow square)
    const sx = X(pts[0].x);
    const sy = Y(pts[0].y);
    ctx.strokeStyle = COLOR.text;
    ctx.lineWidth = 1.25;
    ctx.strokeRect(Math.round(sx) - 3.5, Math.round(sy) - 3.5, 7, 7);

    // Head marker + heading tick
    const dirNow = ghostDir(t);
    const hx = X(g.x);
    const hy = Y(g.y);
    if (dirNow !== null) {
      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.lineTo(hx + Math.cos(dirNow) * 11, hy - Math.sin(dirNow) * 11);
      ctx.strokeStyle = COLOR.text;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(hx, hy, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = COLOR.blue2;
    ctx.fill();
    ctx.strokeStyle = COLOR.ink;
    ctx.lineWidth = 1.25;
    ctx.stroke();

    // Scale bar
    const barM = niceStep(64 / scale);
    const barPx = barM * scale;
    const bx = 10;
    const by = h - 10;
    ctx.beginPath();
    ctx.moveTo(bx + 0.5, by - 4);
    ctx.lineTo(bx + 0.5, by + 0.5);
    ctx.lineTo(bx + barPx + 0.5, by + 0.5);
    ctx.lineTo(bx + barPx + 0.5, by - 4);
    ctx.strokeStyle = "#A4AEBB";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "#A4AEBB";
    ctx.textAlign = "left";
    ctx.font = '9.5px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(fmtDist(barM), bx + barPx + 6, by + 1);

    // Readouts
    dom.odoSpeed.textContent = `${g.v.toFixed(1)} m/s`;
    dom.odoYaw.textContent = fmtSigned(g.w, 1, " °/s");
    dom.odoDist.textContent = fmtMeters(g.s);
    if (dirNow !== null) {
      let rel = ((dirNow - S.heading0) * 180) / Math.PI;
      rel = ((((rel + 180) % 360) + 360) % 360) - 180;
      S.lastRelHdg = rel;
    }
    dom.odoHdg.textContent = fmtSigned(S.lastRelHdg, 0, "°");
  }

  // ------------------------------------------------------------------------
  // Map
  // ------------------------------------------------------------------------
  const fc = (features = []) => ({ type: "FeatureCollection", features });
  const pointF = (coords, props = {}) => ({ type: "Feature", geometry: { type: "Point", coordinates: coords }, properties: props });
  const lineF = (coords, props = {}) => ({ type: "Feature", geometry: { type: "LineString", coordinates: coords }, properties: props });

  function circleF(lat, lon, radiusM, props = {}, n = 72) {
    const dLat = radiusM / 111320;
    const dLon = radiusM / (111320 * Math.max(Math.cos((lat * Math.PI) / 180), 0.05));
    const ring = [];
    for (let i = 0; i <= n; i += 1) {
      const a = (2 * Math.PI * i) / n;
      ring.push([lon + dLon * Math.cos(a), clamp(lat + dLat * Math.sin(a), -89.9, 89.9)]);
    }
    return { type: "Feature", geometry: { type: "Polygon", coordinates: [ring] }, properties: props };
  }

  function setData(id, data) {
    if (!S.mapReady) return;
    const src = S.map.getSource(id);
    if (src) src.setData(data || fc());
  }

  function buildGraticule() {
    const features = [];
    for (let lon = -180; lon <= 180; lon += 10) {
      features.push(lineF([[lon, -85], [lon, 0], [lon, 85]], { major: lon % 30 === 0 }));
    }
    for (let lat = -80; lat <= 80; lat += 10) {
      const coords = [];
      for (let lon = -180; lon <= 180; lon += 30) coords.push([lon, lat]);
      features.push(lineF(coords, { major: lat % 30 === 0 }));
    }
    return fc(features);
  }

  // Offline-tolerant fallback: Esri Dark Gray Canvas raster over a local graticule.
  function buildFallbackStyle() {
    return {
      version: 8,
      sources: {
        graticule: { type: "geojson", data: buildGraticule() },
        "esri-dark": {
          type: "raster",
          tiles: [BASEMAP.darkBase],
          tileSize: 256,
          maxzoom: 16,
          attribution: BASEMAP.darkAttribution,
        },
        "esri-dark-ref": { type: "raster", tiles: [BASEMAP.darkRef], tileSize: 256, maxzoom: 16 },
      },
      layers: [
        { id: "bg", type: "background", paint: { "background-color": COLOR.ink } },
        {
          id: "graticule-minor",
          type: "line",
          source: "graticule",
          filter: ["!=", ["get", "major"], true],
          paint: { "line-color": "#171C23", "line-width": 1 },
        },
        {
          id: "graticule-major",
          type: "line",
          source: "graticule",
          filter: ["==", ["get", "major"], true],
          paint: { "line-color": "#262D38", "line-width": 1 },
        },
        { id: "esri-dark", type: "raster", source: "esri-dark", paint: { "raster-fade-duration": 0 } },
        { id: "esri-dark-ref", type: "raster", source: "esri-dark-ref", paint: { "raster-fade-duration": 0 } },
      ],
    };
  }

  function vehicleImage(fill) {
    const s = 48;
    const c = document.createElement("canvas");
    c.width = s;
    c.height = s;
    const ctx = c.getContext("2d");
    ctx.translate(s / 2, s / 2);
    ctx.beginPath();
    ctx.moveTo(0, -17);
    ctx.lineTo(12, 14);
    ctx.lineTo(0, 7);
    ctx.lineTo(-12, 14);
    ctx.closePath();
    ctx.lineJoin = "round";
    ctx.lineWidth = 4;
    ctx.strokeStyle = COLOR.ink;
    ctx.stroke();
    ctx.fillStyle = fill;
    ctx.fill();
    return ctx.getImageData(0, 0, s, s);
  }

  // Satellite raster sits directly BELOW the DRIFTGEIST overlays, so Dark/Sat is a pure
  // visibility flip — no setStyle(), GeoJSON sources and layers are never torn down.
  function ensureSatLayer(map) {
    if (!map.getSource("sat")) {
      map.addSource("sat", {
        type: "raster",
        tiles: [BASEMAP.imagery],
        tileSize: 256,
        maxzoom: 19,
        attribution: BASEMAP.imageryAttribution,
      });
    }
    if (!map.getLayer("sat")) {
      map.addLayer(
        {
          id: "sat",
          type: "raster",
          source: "sat",
          layout: { visibility: S.basemap === "sat" ? "visible" : "none" },
          paint: { "raster-fade-duration": 0 },
        },
        map.getLayer("area-fill") ? "area-fill" : undefined
      );
    }
  }

  // Idempotent: safe on every style (re)load — OpenFreeMap vector, Esri raster fallback, or both.
  function ensureOverlayLayers(map) {
    ensureSatLayer(map);

    Object.entries(STATE_COLOR).forEach(([k, color]) => {
      const id = `veh-${k}`;
      if (!map.hasImage(id)) map.addImage(id, vehicleImage(color), { pixelRatio: 2 });
    });

    OVERLAY_SOURCES.forEach((id) => {
      if (!map.getSource(id)) map.addSource(id, { type: "geojson", data: fc() });
    });

    const round = { "line-cap": "round", "line-join": "round" };
    const stateColor = [
      "match",
      ["get", "state"],
      "lock",
      STATE_COLOR.lock,
      "sym",
      STATE_COLOR.sym,
      "out",
      STATE_COLOR.out,
      "search",
      STATE_COLOR.search,
      STATE_COLOR.track,
    ];

    const layers = [
      { id: "area-fill", type: "fill", source: "area", paint: { "fill-color": COLOR.blue, "fill-opacity": 0.035 } },
      {
        id: "area-line",
        type: "line",
        source: "area",
        paint: { "line-color": COLOR.blue2, "line-opacity": 0.6, "line-width": 1, "line-dasharray": [3, 2] },
      },
      {
        id: "pick-fill",
        type: "fill",
        source: "pick",
        filter: ["==", ["get", "kind"], "radius"],
        paint: { "fill-color": COLOR.amber, "fill-opacity": 0.06 },
      },
      {
        id: "pick-line",
        type: "line",
        source: "pick",
        filter: ["==", ["get", "kind"], "radius"],
        paint: { "line-color": COLOR.amber, "line-opacity": 0.85, "line-width": 1, "line-dasharray": [2, 2] },
      },
      {
        id: "alt-line",
        type: "line",
        source: "alt",
        filter: ["!=", ["get", "sym"], true],
        layout: round,
        paint: { "line-color": "#7D8AA0", "line-width": 2, "line-opacity": 0.8 },
      },
      {
        id: "alt-sym",
        type: "line",
        source: "alt",
        filter: ["==", ["get", "sym"], true],
        layout: round,
        paint: { "line-color": COLOR.amber, "line-width": 2.5, "line-opacity": 0.95 },
      },
      {
        id: "gt-line",
        type: "line",
        source: "gt",
        filter: ["==", ["geometry-type"], "LineString"],
        layout: { "line-join": "round" },
        paint: { "line-color": COLOR.gt, "line-width": 2, "line-opacity": 0.9, "line-dasharray": [2, 1.5] },
      },
      {
        id: "sel-casing",
        type: "line",
        source: "sel",
        layout: round,
        paint: { "line-color": COLOR.ink, "line-width": 6.5, "line-opacity": 0.85 },
      },
      {
        id: "sel-line",
        type: "line",
        source: "sel",
        layout: round,
        paint: { "line-color": COLOR.blue2, "line-width": 3, "line-opacity": 0.6 },
      },
      {
        id: "particles",
        type: "circle",
        source: "particles",
        paint: {
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 4, 1.2, 12, 2, 16, 3],
          "circle-color": COLOR.blue2,
          "circle-opacity": 0.6,
        },
      },
      { id: "unc-fill", type: "fill", source: "unc", paint: { "fill-color": stateColor, "fill-opacity": 0.07 } },
      {
        id: "unc-line",
        type: "line",
        source: "unc",
        paint: { "line-color": stateColor, "line-opacity": 0.75, "line-width": 1, "line-dasharray": [2, 2] },
      },
      {
        id: "trail-map",
        type: "line",
        source: "trail",
        filter: ["==", ["get", "kind"], "map"],
        layout: round,
        paint: { "line-color": COLOR.blue2, "line-width": 4 },
      },
      {
        id: "trail-causal",
        type: "line",
        source: "trail",
        filter: ["==", ["get", "kind"], "causal"],
        layout: round,
        paint: { "line-color": COLOR.text, "line-width": 1.25, "line-opacity": 0.75 },
      },
      {
        id: "trail-causal-pts",
        type: "circle",
        source: "trail",
        filter: ["==", ["get", "kind"], "causal-pt"],
        paint: { "circle-radius": 2, "circle-color": COLOR.text, "circle-opacity": 0.85 },
      },
      {
        id: "gt-end",
        type: "circle",
        source: "gt",
        filter: ["==", ["geometry-type"], "Point"],
        paint: { "circle-radius": 4.5, "circle-color": COLOR.gt, "circle-stroke-color": COLOR.ink, "circle-stroke-width": 1.5 },
      },
      {
        id: "markers",
        type: "circle",
        source: "markers",
        paint: {
          "circle-radius": 4.5,
          "circle-color": ["case", ["==", ["get", "kind"], "start"], COLOR.ink, ["coalesce", ["get", "color"], COLOR.blue2]],
          "circle-stroke-color": ["case", ["==", ["get", "kind"], "start"], COLOR.text, COLOR.ink],
          "circle-stroke-width": 1.5,
        },
      },
      {
        id: "pick-pt",
        type: "circle",
        source: "pick",
        filter: ["==", ["get", "kind"], "pin"],
        paint: { "circle-radius": 5, "circle-color": COLOR.ink, "circle-stroke-color": COLOR.amber, "circle-stroke-width": 2 },
      },
      {
        id: "beacon",
        type: "symbol",
        source: "beacon",
        layout: {
          "icon-image": ["concat", "veh-", ["get", "state"]],
          "icon-rotate": ["get", "heading"],
          "icon-rotation-alignment": "map",
          "icon-allow-overlap": true,
          "icon-ignore-placement": true,
        },
      },
    ];
    layers.forEach((l) => {
      if (!map.getLayer(l.id)) map.addLayer(l);
    });
  }

  function initMap() {
    if (typeof maplibregl === "undefined") {
      showBasemapNote("Map library failed to load — viewport unavailable");
      return;
    }
    S.basemap = loadBasemapPref();
    setSeg(dom.basemapGroup, "basemap", S.basemap);

    const map = new maplibregl.Map({
      container: dom.mapEl,
      style: BASEMAP.vectorStyle,
      center: WORLD_VIEW.center,
      zoom: WORLD_VIEW.zoom,
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
      touchPitch: false,
      maxPitch: 0,
      fadeDuration: 0,
    });
    S.map = map;
    map.touchZoomRotate.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-left");
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 96, unit: "metric" }), "bottom-left");
    map.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-right");

    // Overlays are (re)attached on every style load, so they survive the Esri fallback swap.
    map.on("style.load", () => onStyleReady(map));
    map.on("load", () => onStyleReady(map));
    map.on("error", onMapError);

    map.on("data", (e) => {
      if (e.dataType !== "source" || !e.tile || !e.sourceId) return;
      if (e.sourceId === "sat") {
        S.satOk = true;
        if (dom.basemapNote.dataset.kind === "sat") hideBasemapNote();
        return;
      }
      if (!S.basemapOk && !NON_BASEMAP_SOURCES.has(e.sourceId)) {
        S.basemapOk = true;
        if (dom.basemapNote.dataset.kind !== "sat") hideBasemapNote();
      }
    });

    map.on("click", onMapClick);
    map.on("mousemove", (e) => updateCursor(e.lngLat));
    map.on("mouseout", () => updateCursor(null));
    map.on("zoomend", () => updateCursor(null, true));

    S.styleTimer = setTimeout(() => {
      if (!S.styleSeen) switchToFallbackBasemap("style timeout");
    }, BASEMAP.styleTimeoutMs);
    armBasemapNoteTimer();
  }

  function onStyleReady(map) {
    S.styleSeen = true;
    clearTimeout(S.styleTimer);
    try {
      ensureOverlayLayers(map);
    } catch (err) {
      console.warn("[map] overlay setup failed", err);
      return;
    }
    S.mapReady = true;
    renderArea();
    renderPick();
    if (S.result) {
      renderRoutes();
      S.lastSnapIdx = -2;
      S.lastPoseKey = "";
      frame(S.t, true);
    }
    applyLayerVisibility();
    applyBasemapMode();
    if (!S.initialFitDone) {
      S.initialFitDone = true;
      if (S.result) fitView();
      else if (S.activeMap) fitActiveMap(false);
    }
    updateCursor(null);
  }

  function onMapError(e) {
    const err = (e && e.error) || {};
    const blob = `${err.message || ""} ${err.url || ""}`;
    // Anything failing before the first style.load is the OpenFreeMap style itself.
    if (!S.styleSeen && S.basemapKind === "vector") {
      switchToFallbackBasemap(err.message || "style error");
      return;
    }
    const sid = e && e.sourceId;
    if (sid === "sat" || /World_Imagery/.test(blob)) {
      S.satErrors += 1;
      if (S.basemap === "sat" && !S.satOk && S.satErrors >= 3) showBasemapNote("Satellite imagery unreachable", "sat");
      return;
    }
    if ((sid && !NON_BASEMAP_SOURCES.has(sid)) || /openfreemap|arcgisonline/.test(blob)) {
      S.basemapErrors += 1;
      if (S.basemapOk) return;
      if (S.basemapKind === "vector" && S.basemapErrors >= 6) switchToFallbackBasemap("vector tiles unreachable");
      else if (S.basemapKind === "raster" && S.basemapErrors >= 3) showBasemapNote("Basemap tiles unreachable — graticule fallback");
      return;
    }
    if (err.message) console.warn("[map]", err.message);
  }

  function switchToFallbackBasemap(reason) {
    if (!S.map || S.basemapKind === "raster") return;
    console.warn(`[map] OpenFreeMap basemap unavailable (${reason}); falling back to Esri Dark Gray Canvas.`);
    S.basemapKind = "raster";
    S.basemapOk = false;
    S.basemapErrors = 0;
    clearTimeout(S.styleTimer);
    // Full swap; style.load -> onStyleReady() re-attaches every DRIFTGEIST source/layer from state.
    S.map.setStyle(buildFallbackStyle(), { diff: false });
    armBasemapNoteTimer();
  }

  function armBasemapNoteTimer() {
    clearTimeout(S.noteTimer);
    S.noteTimer = setTimeout(() => {
      if (S.basemapOk) return;
      if (S.basemapKind === "vector") switchToFallbackBasemap("no vector tiles");
      else showBasemapNote("Basemap tiles unreachable — graticule fallback");
    }, 9000);
  }

  function showBasemapNote(text, kind = "base") {
    dom.basemapNote.textContent = text;
    dom.basemapNote.dataset.kind = kind;
    dom.basemapNote.classList.remove("hidden");
  }

  function hideBasemapNote() {
    dom.basemapNote.classList.add("hidden");
    delete dom.basemapNote.dataset.kind;
  }

  function loadBasemapPref() {
    try {
      return window.localStorage.getItem(BASEMAP_PREF_KEY) === "sat" ? "sat" : "dark";
    } catch {
      return "dark";
    }
  }

  function setBasemap(mode) {
    S.basemap = mode === "sat" ? "sat" : "dark";
    try {
      window.localStorage.setItem(BASEMAP_PREF_KEY, S.basemap);
    } catch {
      /* storage unavailable — preference is session-only */
    }
    applyBasemapMode();
  }

  function applyBasemapMode() {
    setSeg(dom.basemapGroup, "basemap", S.basemap);
    if (S.basemap === "dark" && dom.basemapNote.dataset.kind === "sat") hideBasemapNote();
    if (!S.mapReady || !S.map || !S.map.getLayer("sat")) return;
    S.map.setLayoutProperty("sat", "visibility", S.basemap === "sat" ? "visible" : "none");
  }

  let lastCursorLL = null;
  function updateCursor(ll, keep) {
    if (!S.map) return;
    if (ll) lastCursorLL = ll;
    else if (!keep) lastCursorLL = null;
    const z = `z ${S.map.getZoom().toFixed(1)}`;
    if (lastCursorLL) {
      const w = lastCursorLL.wrap ? lastCursorLL.wrap() : lastCursorLL;
      dom.cursorReadout.textContent = `${fmtLatLon(w.lat, w.lng)} · ${z}`;
    } else {
      dom.cursorReadout.textContent = z;
    }
  }

  function validBbox(bb) {
    return (
      Array.isArray(bb) &&
      bb.length === 4 &&
      bb.every((v) => isNum(v)) &&
      !(Number(bb[0]) === 0 && Number(bb[1]) === 0 && Number(bb[2]) === 0 && Number(bb[3]) === 0) &&
      Number(bb[2]) >= Number(bb[0]) &&
      Number(bb[3]) >= Number(bb[1])
    );
  }

  function renderArea() {
    if (!S.mapReady) return;
    const bb = S.activeMap?.bbox;
    if (!validBbox(bb)) {
      setData("area", fc());
      return;
    }
    const [s, w, n, e] = bb.map(Number);
    setData(
      "area",
      fc([
        {
          type: "Feature",
          geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
          properties: { name: S.activeMap.name || "" },
        },
      ])
    );
  }

  function renderPick() {
    if (!S.mapReady) return;
    if (!S.pick) {
      setData("pick", fc());
      return;
    }
    const { lat, lon } = S.pick;
    setData("pick", fc([circleF(lat, lon, currentRadius() * 1000, { kind: "radius" }), pointF([lon, lat], { kind: "pin" })]));
  }

  function routeColor(sel) {
    if (!sel) return COLOR.blue2;
    if (S.symRanks.has(sel.rank)) return COLOR.amber;
    if (S.statusKey === "PINPOINT_LOCK") return COLOR.green;
    if (S.statusKey === "OUT_OF_MAP") return COLOR.red;
    return COLOR.blue2;
  }

  function renderRoutes() {
    if (!S.mapReady) return;
    const res = S.result;
    if (!res) {
      ["alt", "sel", "markers", "gt"].forEach((id) => setData(id, fc()));
      return;
    }
    const cands = candidates();
    const sel = selectedCandidate();
    const alt = cands
      .filter((c) => c !== sel && Array.isArray(c.geojson_coords) && c.geojson_coords.length >= 2)
      .map((c) => lineF(c.geojson_coords, { rank: c.rank, sym: S.symRanks.has(c.rank) }));
    setData("alt", fc(alt));

    const color = routeColor(sel);
    if (S.map.getLayer("sel-line")) S.map.setPaintProperty("sel-line", "line-color", color);
    if (S.map.getLayer("trail-map")) S.map.setPaintProperty("trail-map", "line-color", color);

    if (sel && Array.isArray(sel.geojson_coords) && sel.geojson_coords.length >= 2) {
      const coords = sel.geojson_coords;
      setData("sel", fc([lineF(coords, { rank: sel.rank })]));
      setData(
        "markers",
        fc([pointF(coords[0], { kind: "start" }), pointF(coords[coords.length - 1], { kind: "end", color })])
      );
    } else {
      setData("sel", fc());
      setData("markers", fc());
    }

    if (hasGT()) {
      const g = S.gt;
      setData("gt", fc([lineF(g, { kind: "gt" }), pointF(g[g.length - 1], { kind: "gt_end" })]));
    } else {
      setData("gt", fc());
    }
  }

  function renderParticles(snap) {
    if (!S.mapReady) return;
    if (!snap || !Array.isArray(snap.points) || !snap.points.length) {
      setData("particles", fc());
      return;
    }
    setData(
      "particles",
      fc(
        snap.points
          .filter((p) => Array.isArray(p) && p.length >= 2)
          .map((p) => ({ type: "Feature", geometry: { type: "Point", coordinates: p }, properties: {} }))
      )
    );
  }

  function renderBeacon(pose, state, source) {
    if (!S.mapReady) return;
    if (!pose) {
      setData("beacon", fc());
      setData("unc", fc());
      return;
    }
    setData("beacon", fc([pointF([pose.lon, pose.lat], { state, heading: isNum(pose.hdg) ? pose.hdg : 0 })]));
    if (source === "causal" && isNum(pose.spread)) {
      setData("unc", fc([circleF(pose.lat, pose.lon, clamp(Number(pose.spread), 5, 25000), { state }, 64)]));
    } else {
      setData("unc", fc());
    }
  }

  function renderTrail(trail, source) {
    if (!S.mapReady) return;
    if (!trail || !trail.length) {
      setData("trail", fc());
      return;
    }
    const features = [];
    if (source === "causal") {
      if (trail.length >= 2) features.push(lineF(trail, { kind: "causal" }));
      trail.forEach((c) => features.push(pointF(c, { kind: "causal-pt" })));
    } else if (trail.length >= 2) {
      features.push(lineF(trail, { kind: "map" }));
    }
    setData("trail", fc(features));
  }

  function applyLayerVisibility() {
    if (!S.mapReady) return;
    const m = S.map;
    const vis = (ids, on) =>
      ids.forEach((id) => {
        if (m.getLayer(id)) m.setLayoutProperty(id, "visibility", on ? "visible" : "none");
      });
    const has = Boolean(S.result);
    const rev = has && S.revealed;
    vis(["particles"], has && dom.lyrParticles.checked);
    vis(["beacon", "unc-fill", "unc-line", "trail-map", "trail-causal", "trail-causal-pts"], has && dom.lyrBeacon.checked);
    vis(["alt-line", "alt-sym"], rev && dom.lyrTop5.checked);
    vis(["sel-casing", "sel-line", "markers"], rev);
    vis(["gt-line", "gt-end"], hasGT() && dom.lyrGroundTruth.checked);
    vis(["area-fill", "area-line"], dom.lyrBbox.checked);
    vis(["pick-fill", "pick-line", "pick-pt"], dom.lyrPin.checked);
  }

  // pad: uniform padding (px) for result framing; omitted -> legacy area-framing padding.
  function fitPadding(pad) {
    const el = dom.mapEl;
    const w = el.clientWidth || 800;
    const h = el.clientHeight || 500;
    const hudOn = !dom.mapHud.classList.contains("hidden");
    const side = isNum(pad) ? (w > 3 * pad ? pad : 16) : 36;
    const vert = isNum(pad) ? (h > 3 * pad ? pad : 16) : h > 260 ? 44 : 16;
    const p = { top: vert, bottom: vert, left: side, right: side };
    // Keep the route clear of the top-left HUD card: beside it on wide maps, below it on narrow ones.
    if (hudOn) {
      if (w > 700) {
        p.left = Math.max(side, 296);
      } else if (isNum(pad)) {
        const clearTop = dom.mapHud.offsetTop + dom.mapHud.offsetHeight + 12;
        if (h - clearTop - vert >= 160) p.top = Math.max(vert, clearTop);
      }
    }
    return p;
  }

  function fitLngLatBounds(minLon, minLat, maxLon, maxLat, opts = {}) {
    if (!S.mapReady) return;
    if (![minLon, minLat, maxLon, maxLat].every(Number.isFinite)) return;
    const duration = opts.animate === false ? 0 : isNum(opts.duration) ? Number(opts.duration) : 750;
    if (Math.abs(maxLon - minLon) < 1e-6 && Math.abs(maxLat - minLat) < 1e-6) {
      S.map.easeTo({ center: [minLon, minLat], zoom: opts.maxZoom || 15, duration });
      return;
    }
    try {
      S.map.fitBounds(
        [
          [minLon, minLat],
          [maxLon, maxLat],
        ],
        { padding: fitPadding(opts.pad), maxZoom: opts.maxZoom || 16, duration }
      );
    } catch (err) {
      console.warn("[map] fitBounds failed", err);
    }
  }

  function fitCoordList(coords, opts) {
    let minLon = Infinity;
    let minLat = Infinity;
    let maxLon = -Infinity;
    let maxLat = -Infinity;
    coords.forEach((c) => {
      if (!Array.isArray(c) || !isNum(c[0]) || !isNum(c[1])) return;
      minLon = Math.min(minLon, c[0]);
      maxLon = Math.max(maxLon, c[0]);
      minLat = Math.min(minLat, c[1]);
      maxLat = Math.max(maxLat, c[1]);
    });
    if (Number.isFinite(minLon)) fitLngLatBounds(minLon, minLat, maxLon, maxLat, opts);
  }

  function fitActiveMap(animate) {
    const bb = S.activeMap?.bbox;
    if (!validBbox(bb)) {
      if (!S.activeMap) worldView(animate);
      return;
    }
    const [s, w, n, e] = bb.map(Number);
    fitLngLatBounds(w, s, e, n, { maxZoom: 14.5, animate });
  }

  function fitPick() {
    if (!S.pick) return;
    const r = currentRadius() * 1000 * 1.15;
    const dLat = r / 111320;
    const dLon = r / (111320 * Math.max(Math.cos((S.pick.lat * Math.PI) / 180), 0.05));
    fitLngLatBounds(S.pick.lon - dLon, S.pick.lat - dLat, S.pick.lon + dLon, S.pick.lat + dLat, { maxZoom: 15 });
  }

  const routeCoords = (c) => (c && Array.isArray(c.geojson_coords) && c.geojson_coords.length >= 2 ? c.geojson_coords : null);

  function fitCandidate(rank) {
    const route = routeCoords(candidates().find((x) => x.rank === rank));
    if (!route) return;
    fitCoordList(hasGT() ? route.concat(S.gt) : route, { maxZoom: 16.5, pad: RESULT_FIT_PAD, duration: 600 });
  }

  // What a solved result should be framed on; null -> stay on the active map bbox.
  //  · OUT_OF_MAP / no candidates      -> null
  //  · MULTI_MODAL_SYMMETRY (rank #1)  -> every symmetric corridor (+ GT)
  //  · otherwise                       -> selected (default rank #1) route (+ GT when on this map)
  function resultFrame() {
    const cands = candidates();
    if (!S.result || !cands.length || S.statusKey === "OUT_OF_MAP") return null;
    const sel = selectedCandidate();
    const gt = hasGT() ? S.gt : [];
    if (S.statusKey === "MULTI_MODAL_SYMMETRY" && sel && sel.rank === cands[0].rank && S.symRanks.size) {
      const coords = [];
      cands.forEach((c) => {
        const r = S.symRanks.has(c.rank) ? routeCoords(c) : null;
        if (r) coords.push(...r);
      });
      if (coords.length >= 2) return { coords: coords.concat(gt), maxZoom: 16 };
    }
    const route = routeCoords(sel) || cands.map(routeCoords).find(Boolean);
    return route ? { coords: route.concat(gt), maxZoom: 16.5 } : null;
  }

  function fitResult(animate = true) {
    const f = resultFrame();
    if (!f) {
      fitActiveMap(animate);
      return;
    }
    fitCoordList(f.coords, { maxZoom: f.maxZoom, pad: RESULT_FIT_PAD, duration: 600, animate });
  }

  function fitForNewResult() {
    // LIVE: frame the search area only until playback reaches the end — framing the final
    // answer up-front would leak future information. frame() re-fits on reveal.
    if (isLive() && !S.revealed) {
      fitActiveMap(true);
      return;
    }
    fitResult(true);
  }

  function fitView() {
    if (S.result && S.revealed) {
      fitResult(true);
    } else if (S.activeMap) {
      fitActiveMap(true);
    } else if (S.pick) {
      fitPick();
    } else {
      worldView(true);
    }
  }

  function worldView(animate = true) {
    if (!S.map) return;
    S.map.flyTo({ center: WORLD_VIEW.center, zoom: WORLD_VIEW.zoom, duration: animate ? 800 : 0, essential: true });
  }

  // ------------------------------------------------------------------------
  // Tabs, panel, events
  // ------------------------------------------------------------------------
  function selectTab(which, focus) {
    const video = which === "video";
    dom.tabVideo.setAttribute("aria-selected", String(video));
    dom.tabBenchmark.setAttribute("aria-selected", String(!video));
    dom.tabVideo.tabIndex = video ? 0 : -1;
    dom.tabBenchmark.tabIndex = video ? -1 : 0;
    dom.paneVideo.classList.toggle("hidden", !video);
    dom.paneBenchmark.classList.toggle("hidden", video);
    if (focus) (video ? dom.tabVideo : dom.tabBenchmark).focus();
  }

  function setHypCollapsed(collapsed) {
    dom.workspace.classList.toggle("hyp-collapsed", collapsed);
    dom.hypToggleBtn.setAttribute("aria-expanded", String(!collapsed));
    dom.hypToggleIcon.setAttribute("href", collapsed ? "#i-chevron-left" : "#i-chevron-right");
    const label = collapsed ? "Expand hypotheses panel" : "Collapse hypotheses panel";
    dom.hypToggleBtn.title = label;
    dom.hypToggleBtn.setAttribute("aria-label", label);
    requestAnimationFrame(() => {
      if (S.map) S.map.resize();
      drawOdometry(S.t);
    });
  }

  function wireEvents() {
    // Clues
    dom.clueForm.addEventListener("submit", (e) => {
      e.preventDefault();
      runClueSearch(dom.clueInput.value, { explicit: true });
    });
    dom.clueInput.addEventListener("input", () => scheduleClueSearch(650));
    dom.pickOnMapBtn.addEventListener("click", () => setPickArmed(!S.pickArmed));

    bindSeg(dom.drivingSideGroup, "side", (side) => {
      S.drivingSide = side;
      if (dom.clueInput.value.trim()) runClueSearch(dom.clueInput.value, { explicit: false, fly: false });
    });

    dom.radiusSlider.addEventListener("input", () => {
      dom.radiusValue.textContent = `${currentRadius().toFixed(1)} km`;
      renderPick();
    });
    dom.radiusSlider.addEventListener("change", () => {
      if (S.clue.last && S.clue.last.city_option && dom.clueInput.value.trim()) {
        clearTimeout(S.clue.timer);
        S.clue.timer = setTimeout(() => runClueSearch(dom.clueInput.value, { explicit: false, fly: false }), 200);
      }
    });

    // Storage
    dom.pruneBtn.addEventListener("click", pruneCache);

    // Tabs
    dom.tabVideo.addEventListener("click", () => selectTab("video"));
    dom.tabBenchmark.addEventListener("click", () => selectTab("bench"));
    [dom.tabVideo, dom.tabBenchmark].forEach((tab) => {
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "Home" || e.key === "End") {
          e.preventDefault();
          const toVideo = e.key === "Home" ? true : e.key === "End" ? false : tab === dom.tabBenchmark;
          selectTab(toVideo ? "video" : "bench", true);
        }
      });
    });

    // Video input
    dom.videoDropzone.addEventListener("click", (e) => {
      if (e.target.closest("#videoClearBtn")) return;
      dom.videoFileInput.click();
    });
    dom.videoDropzone.addEventListener("keydown", (e) => {
      if (e.target !== dom.videoDropzone) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.videoFileInput.click();
      }
    });
    dom.videoFileInput.addEventListener("change", () => {
      const f = dom.videoFileInput.files && dom.videoFileInput.files[0];
      if (f) handleFile(f);
    });
    ["dragenter", "dragover"].forEach((ev) =>
      dom.videoDropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dom.videoDropzone.classList.add("drag-over");
      })
    );
    ["dragleave", "dragend"].forEach((ev) =>
      dom.videoDropzone.addEventListener(ev, () => dom.videoDropzone.classList.remove("drag-over"))
    );
    dom.videoDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dom.videoDropzone.classList.remove("drag-over");
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) handleFile(f);
    });
    dom.videoClearBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      clearFile();
    });
    dom.privacyToggle.addEventListener("change", syncPrivacyUi);
    dom.runVideoBtn.addEventListener("click", runVideo);

    dom.syncedVideo.addEventListener("click", togglePlay);
    dom.syncedVideo.addEventListener("error", () => {
      if (!S.hasVideo || !dom.syncedVideo.getAttribute("src")) return;
      const privacy = Boolean(S.result && S.result.privacy_blur);
      showNotice(
        dom.videoNotice,
        privacy
          ? "Blurred preview unavailable (fail-closed). The server never falls back to the raw upload. Map playback continues without video."
          : "Preview could not be decoded by the browser. Map playback continues without video.",
        "warn"
      );
      S.hasVideo = false;
      dom.videoPreview.classList.add("hidden");
    });

    // Benchmark
    [dom.scaleErrorSlider, dom.yawNoiseSlider, dom.minTurnsSlider].forEach((el) =>
      el.addEventListener("input", syncBenchLabels)
    );
    bindSeg(dom.benchModeGroup, "mode", (mode) => {
      S.benchMode = mode;
    });
    dom.benchSeed.addEventListener("input", () => {
      dom.benchSeed.value = dom.benchSeed.value.replace(/[^0-9]/g, "");
    });
    dom.runBenchBtn.addEventListener("click", runBenchmark);

    // Layers
    dom.lyrParticles.addEventListener("change", applyLayerVisibility);
    dom.lyrBeacon.addEventListener("change", applyLayerVisibility);
    dom.lyrTop5.addEventListener("change", applyLayerVisibility);
    dom.lyrGroundTruth.addEventListener("change", applyLayerVisibility);
    dom.lyrBbox.addEventListener("change", applyLayerVisibility);
    dom.lyrPin.addEventListener("change", applyLayerVisibility);
    dom.lyrFollow.addEventListener("change", () => {
      if (dom.lyrFollow.checked && S.result && S.mapReady) {
        const src = effectiveSource();
        const pose = src === "causal" ? causalPose(S.snaps[snapIndexAt(S.t)] || null) : mapPose(S.t)?.pose;
        if (pose) S.map.easeTo({ center: [pose.lon, pose.lat], zoom: Math.max(S.map.getZoom(), 15), duration: 400 });
      }
    });
    bindSeg(dom.basemapGroup, "basemap", setBasemap);
    dom.btnFitView.addEventListener("click", fitView);
    dom.btnWorldView.addEventListener("click", () => worldView(true));

    // Playback
    dom.playBtn.addEventListener("click", togglePlay);
    dom.stepBackBtn.addEventListener("click", () => stepSnapshot(-1));
    dom.stepFwdBtn.addEventListener("click", () => stepSnapshot(1));
    dom.scrubber.addEventListener("input", () => {
      if (!S.result) return;
      if (S.playing) pause();
      seek((Number(dom.scrubber.value) / 1000) * S.duration);
    });
    bindSeg(dom.speedGroup, "speed", (v) => setSpeed(Number(v)));
    bindSeg(dom.replaySourceGroup, "source", (src) => {
      if (isLive()) {
        setSeg(dom.replaySourceGroup, "source", "causal");
        return;
      }
      S.replaySource = src;
      S.lastPoseKey = "";
      frame(S.t, true);
    });

    // Hypotheses panel
    dom.hypToggleBtn.addEventListener("click", () => {
      setHypCollapsed(!dom.workspace.classList.contains("hyp-collapsed"));
    });

    // Keyboard
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && S.pickArmed) {
        setPickArmed(false);
        return;
      }
      const el = document.activeElement;
      const tag = el ? el.tagName : "";
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || (el && el.isContentEditable)) return;
      if (!S.result || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.code === "Space") {
        if (tag === "BUTTON" || tag === "SUMMARY" || tag === "TR" || tag === "VIDEO") return;
        e.preventDefault();
        togglePlay();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        if (tag === "BUTTON" || dom.mapEl.contains(el)) return;
        e.preventDefault();
        stepSnapshot(e.key === "ArrowRight" ? 1 : -1);
      }
    });

    // Resizing
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => drawOdometry(S.t));
      ro.observe(dom.odoCanvas.parentElement);
      const mro = new ResizeObserver(() => {
        if (S.map) S.map.resize();
      });
      mro.observe(dom.mapEl.parentElement);
    } else {
      window.addEventListener("resize", () => drawOdometry(S.t));
    }
  }

  function verifyDom() {
    const missing = Object.entries(dom)
      .filter(([, el]) => !el)
      .map(([k]) => k);
    if (missing.length) console.error("[driftgeist] missing DOM elements:", missing.join(", "));
    return missing.length === 0;
  }

  // ------------------------------------------------------------------------
  // Boot
  // ------------------------------------------------------------------------
  function boot() {
    if (!verifyDom()) return;
    wireEvents();
    selectTab("video");
    syncPrivacyUi();
    syncBenchLabels();
    dom.radiusValue.textContent = `${currentRadius().toFixed(1)} km`;
    setSpeed(1);
    setHypCollapsed(window.innerWidth < 1240);
    initMap();
    clearResult();
    resetClueResults();
    syncActionStates();
    refreshStatus({ fit: true });
    loadRefClips();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
