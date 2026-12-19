/* ==========================================================================
   DRIFTGEIST — Interactive Tactical Map, Particle Collapse & Telemetry Engine
   ========================================================================== */

(() => {
  "use strict";

  // --------------------------------------------------------------------------
  // Application State
  // --------------------------------------------------------------------------
  const appState = {
    map: null,
    mapReady: false,
    activeMap: null,
    cachedMaps: [],
    currentResult: null,
    selectedCandidateRank: 1,
    selectedVideoFile: null,

    // Playback engine
    isPlaying: false,
    playbackTimeSec: 0,
    durationSec: 0,
    playbackSpeed: 1.0,
    lastRafTs: null,
    rafId: null,
    lastRenderedSnapIdx: -1,
    lastFollowPanTs: 0,
    hasSyncedVideo: false,
  };

  // --------------------------------------------------------------------------
  // DOM References
  // --------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  const dom = {
    // Top bar
    activeCityName: $("activeCityName"),
    activeCityMeta: $("activeCityMeta"),
    cityStatusDot: $("cityStatusDot"),
    chipLabel: $("chipLabel"),
    solveTimeBadge: $("solveTimeBadge"),
    lockStatusPill: $("lockStatusPill"),
    lockStatusText: $("lockStatusText"),
    lockConfText: $("lockConfText"),

    // Map selector
    cachedCountBadge: $("cachedCountBadge"),
    quickCityPills: $("quickCityPills"),
    mapLoadForm: $("mapLoadForm"),
    cityQueryInput: $("cityQueryInput"),
    loadMapBtn: $("loadMapBtn"),
    loadMapBtnText: $("loadMapBtnText"),
    radiusSlider: $("radiusSlider"),
    radiusValue: $("radiusValue"),
    mapNotice: $("mapNotice"),

    // Mode tabs
    tabVideoBtn: $("tabVideoBtn"),
    tabStressBtn: $("tabStressBtn"),
    paneVideo: $("paneVideo"),
    paneStress: $("paneStress"),

    // Video mode
    videoDropzone: $("videoDropzone"),
    videoFileInput: $("videoFileInput"),
    dropzoneTitle: $("dropzoneTitle"),
    dropzoneSub: $("dropzoneSub"),
    privacyToggleCard: $("privacyToggleCard"),
    privacyBlurToggle: $("privacyBlurToggle"),
    fovSelect: $("fovSelect"),
    maxDurSelect: $("maxDurSelect"),
    locateVideoBtn: $("locateVideoBtn"),
    locateVideoBtnText: $("locateVideoBtnText"),
    videoNotice: $("videoNotice"),
    videoPlayerCard: $("videoPlayerCard"),
    syncedVideo: $("syncedVideo"),
    videoBlurStamp: $("videoBlurStamp"),
    videoTimeStamp: $("videoTimeStamp"),
    videoMetaStrip: $("videoMetaStrip"),

    // Stress test mode
    scaleErrorSlider: $("scaleErrorSlider"),
    scaleErrorValue: $("scaleErrorValue"),
    yawNoiseSlider: $("yawNoiseSlider"),
    yawNoiseValue: $("yawNoiseValue"),
    minTurnsSlider: $("minTurnsSlider"),
    minTurnsValue: $("minTurnsValue"),
    preferRoundaboutCheck: $("preferRoundaboutCheck"),
    roundaboutHint: $("roundaboutHint"),
    runStressBtn: $("runStressBtn"),
    runStressBtnText: $("runStressBtnText"),
    stressNotice: $("stressNotice"),
    stressEvalCard: $("stressEvalCard"),
    evalTop1Err: $("evalTop1Err"),
    evalMeanErr: $("evalMeanErr"),
    evalRank: $("evalRank"),
    evalScale: $("evalScale"),

    // Telemetry HUD
    telemetryDistBadge: $("telemetryDistBadge"),
    ghostCanvas: $("ghostCanvas"),
    ghostSpeedReadout: $("ghostSpeedReadout"),
    ghostAnchorReadout: $("ghostAnchorReadout"),
    ghostScaleBar: $("ghostScaleBar"),
    compassNeedleGroup: $("compassNeedleGroup"),
    compassYawVal: $("compassYawVal"),
    compassHdgVal: $("compassHdgVal"),
    turnsCountBadge: $("turnsCountBadge"),
    turnBadgesList: $("turnBadgesList"),
    anonymityBadge: $("anonymityBadge"),
    anonymitySafeZone: $("anonymitySafeZone"),
    anonymityExposedZone: $("anonymityExposedZone"),
    anonymityCutoffPin: $("anonymityCutoffPin"),
    anonymityPlayhead: $("anonymityPlayhead"),
    anonymityCaption: $("anonymityCaption"),

    // Map overlays
    mapBusyOverlay: $("mapBusyOverlay"),
    mapBusyText: $("mapBusyText"),
    toggleParticles: $("toggleParticles"),
    togglePinpoint: $("togglePinpoint"),
    toggleFollowCam: $("toggleFollowCam"),
    toggleAltRoutes: $("toggleAltRoutes"),
    gtToggleWrap: $("gtToggleWrap"),
    toggleGroundTruth: $("toggleGroundTruth"),
    livePinpointHud: $("livePinpointHud"),
    pinpointStateText: $("pinpointStateText"),
    pinpointConfText: $("pinpointConfText"),
    pinpointStreetText: $("pinpointStreetText"),
    pinpointCoordsText: $("pinpointCoordsText"),
    candidatesDrawer: $("candidatesDrawer"),
    candidatesDrawerHeader: $("candidatesDrawerHeader"),
    candidatesCount: $("candidatesCount"),
    candidatesList: $("candidatesList"),

    // Playback bar
    playPauseBtn: $("playPauseBtn"),
    playPauseIcon: $("playPauseIcon"),
    playbackTimeText: $("playbackTimeText"),
    playbackStepText: $("playbackStepText"),
    scrubberMarkers: $("scrubberMarkers"),
    timelineScrubber: $("timelineScrubber"),
    playbackSpreadText: $("playbackSpreadText"),
    playbackEssText: $("playbackEssText"),
  };

  // --------------------------------------------------------------------------
  // Formatting & Math Utilities
  // --------------------------------------------------------------------------
  function formatClock(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    const whole = Math.floor(rem);
    const tenths = Math.floor((rem - whole) * 10);
    return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
  }

  function formatShortClock(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const mins = Math.floor(s / 60);
    const rem = s % 60;
    return `${mins}:${String(rem).padStart(2, "0")}`;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let idx = 0;
    let val = bytes;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
  }

  function formatMeters(m) {
    if (m === null || m === undefined || !Number.isFinite(Number(m))) return "--";
    const v = Number(m);
    if (v >= 1000) return `${(v / 1000).toFixed(2)} km`;
    if (v >= 100) return `${Math.round(v)} m`;
    return `${v.toFixed(1)} m`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function emptyFeatureCollection() {
    return { type: "FeatureCollection", features: [] };
  }

  function showNotice(el, message, type = "info") {
    if (!el) return;
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      el.classList.remove("notice-error", "notice-info");
      return;
    }
    el.textContent = message;
    el.classList.remove("hidden", "notice-error", "notice-info");
    el.classList.add(type === "error" ? "notice-error" : "notice-info");
  }

  function setMapBusy(busy, text = "SOLVING ROAD GRAPH…") {
    dom.mapBusyText.textContent = text;
    dom.mapBusyOverlay.classList.toggle("hidden", !busy);
  }

  function setButtonLoading(btn, textEl, isLoading, busyLabel, idleLabel) {
    btn.classList.toggle("loading", isLoading);
    btn.disabled = isLoading;
    if (textEl) textEl.textContent = isLoading ? busyLabel : idleLabel;
  }

  // --------------------------------------------------------------------------
  // MapLibre GL JS v4 Initialization (100% Free OpenFreeMap Dark Vector Style)
  // --------------------------------------------------------------------------
  function initMap() {
    const map = new maplibregl.Map({
      container: "map",
      style: "https://tiles.openfreemap.org/styles/dark",
      center: [-9.1393, 38.7223],
      zoom: 12.6,
      pitch: 0,
      antialias: true,
    });

    map.addControl(
      new maplibregl.NavigationControl({ showCompass: true, visualizePitch: false }),
      "bottom-left"
    );

    map.on("load", () => {
      appState.mapReady = true;
      setupMapSourcesAndLayers(map);
      if (appState.activeMap) {
        renderCityBounds(appState.activeMap, true);
      }
      if (appState.currentResult) {
        renderFullMatchOnMap();
      }
    });

    appState.map = map;
  }

  function createVehicleArrowImage(fillColor, strokeColor) {
    const size = 64;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, size, size);
    ctx.save();
    ctx.translate(size / 2, size / 2);
    ctx.shadowColor = fillColor;
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.moveTo(0, -22);
    ctx.lineTo(15, 16);
    ctx.lineTo(0, 8);
    ctx.lineTo(-15, 16);
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.lineWidth = 2.6;
    ctx.strokeStyle = strokeColor;
    ctx.stroke();
    ctx.restore();
    return ctx.getImageData(0, 0, size, size);
  }

  function setupMapSourcesAndLayers(map) {
    if (!map.hasImage("vehicle-arrow-locked")) {
      map.addImage("vehicle-arrow-locked", createVehicleArrowImage("#10b981", "#ecfdf5"), {
        pixelRatio: 2,
      });
    }
    if (!map.hasImage("vehicle-arrow-converging")) {
      map.addImage("vehicle-arrow-converging", createVehicleArrowImage("#f59e0b", "#fffbeb"), {
        pixelRatio: 2,
      });
    }

    // 1. Loaded OSM City Search Bounding Box
    map.addSource("city-bbox", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "city-bbox-fill",
      type: "fill",
      source: "city-bbox",
      paint: {
        "fill-color": "#22d3ee",
        "fill-opacity": 0.025,
      },
    });
    map.addLayer({
      id: "city-bbox-line",
      type: "line",
      source: "city-bbox",
      paint: {
        "line-color": "#22d3ee",
        "line-opacity": 0.32,
        "line-width": 1.3,
        "line-dasharray": [4, 4],
      },
    });

    // 2. Alternate Ranked Candidates (#2 - #5)
    map.addSource("alt-routes", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "alt-routes-line",
      type: "line",
      source: "alt-routes",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#818cf8",
        "line-width": 3,
        "line-opacity": 0.42,
      },
    });

    // 3. Ground Truth Route (Dashed Amber)
    map.addSource("gt-route", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "gt-route-glow",
      type: "line",
      source: "gt-route",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#f59e0b",
        "line-width": 8,
        "line-opacity": 0.2,
        "line-blur": 4,
      },
    });
    map.addLayer({
      id: "gt-route-line",
      type: "line",
      source: "gt-route",
      layout: { "line-cap": "butt", "line-join": "round" },
      paint: {
        "line-color": "#f59e0b",
        "line-width": 3.4,
        "line-opacity": 0.95,
        "line-dasharray": [2.2, 1.6],
      },
    });

    // 4. Selected / Winning Candidate Route (Glowing Neon Emerald)
    map.addSource("winner-route", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "winner-route-bloom",
      type: "line",
      source: "winner-route",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#10b981",
        "line-width": 13,
        "line-opacity": 0.28,
        "line-blur": 7,
      },
    });
    map.addLayer({
      id: "winner-route-core",
      type: "line",
      source: "winner-route",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#10b981",
        "line-width": 4.2,
        "line-opacity": 0.96,
      },
    });
    map.addLayer({
      id: "winner-route-highlight",
      type: "line",
      source: "winner-route",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#a7f3d0",
        "line-width": 1.3,
        "line-opacity": 0.85,
      },
    });

    // 5. Particle Cloud (Glowing Cyan Blips)
    map.addSource("particles", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "particles-halo",
      type: "circle",
      source: "particles",
      paint: {
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 10, 5.5, 14, 9.5, 17, 13],
        "circle-color": "#22d3ee",
        "circle-opacity": 0.24,
        "circle-blur": 0.85,
      },
    });
    map.addLayer({
      id: "particles-core",
      type: "circle",
      source: "particles",
      paint: {
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 10, 2.0, 14, 3.2, 17, 4.5],
        "circle-color": "#67e8f9",
        "circle-opacity": 0.92,
        "circle-stroke-width": 0.6,
        "circle-stroke-color": "#ecfeff",
      },
    });

    // 6. Route Start & End Beacons
    map.addSource("route-markers", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "route-markers-halo",
      type: "circle",
      source: "route-markers",
      paint: {
        "circle-radius": 13,
        "circle-color": [
          "match",
          ["get", "kind"],
          "end",
          "#10b981",
          "gt_end",
          "#f59e0b",
          "#22d3ee",
        ],
        "circle-opacity": 0.28,
        "circle-blur": 0.5,
      },
    });
    map.addLayer({
      id: "route-markers-dot",
      type: "circle",
      source: "route-markers",
      paint: {
        "circle-radius": 5.5,
        "circle-color": [
          "match",
          ["get", "kind"],
          "end",
          "#10b981",
          "gt_end",
          "#f59e0b",
          "#22d3ee",
        ],
        "circle-stroke-width": 2,
        "circle-stroke-color": "#070b12",
      },
    });

    // 7. Progressive Traveled Trail (illuminates behind the live pinpointed vehicle)
    map.addSource("winner-progress", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "winner-progress-glow",
      type: "line",
      source: "winner-progress",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#34d399",
        "line-width": 12,
        "line-opacity": 0.34,
        "line-blur": 6,
      },
    });
    map.addLayer({
      id: "winner-progress-core",
      type: "line",
      source: "winner-progress",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: {
        "line-color": "#34d399",
        "line-width": 4.8,
        "line-opacity": 0.98,
      },
    });

    // 8. Live Per-Second Confident Vehicle Pinpoint Beacon (Pulsing Ring + Heading Arrow)
    map.addSource("live-pinpoint", { type: "geojson", data: emptyFeatureCollection() });
    map.addLayer({
      id: "live-pinpoint-pulse",
      type: "circle",
      source: "live-pinpoint",
      paint: {
        "circle-radius": 20,
        "circle-color": [
          "match",
          ["get", "state"],
          "locked",
          "#10b981",
          "#f59e0b",
        ],
        "circle-opacity": 0.28,
        "circle-stroke-width": 1.6,
        "circle-stroke-color": [
          "match",
          ["get", "state"],
          "locked",
          "#6ee7b7",
          "#fde68a",
        ],
        "circle-stroke-opacity": 0.72,
      },
    });
    map.addLayer({
      id: "live-pinpoint-arrow",
      type: "symbol",
      source: "live-pinpoint",
      layout: {
        "icon-image": [
          "match",
          ["get", "state"],
          "locked",
          "vehicle-arrow-locked",
          "vehicle-arrow-converging",
        ],
        "icon-size": 0.88,
        "icon-rotate": ["get", "heading"],
        "icon-rotation-alignment": "map",
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
      },
    });
  }

  function renderCityBounds(summary, shouldFit = true) {
    if (!appState.mapReady || !summary || !summary.bbox) return;
    const [south, west, north, east] = summary.bbox;
    const bboxPoly = {
      type: "FeatureCollection",
      features: [
        {
          type: "Feature",
          geometry: {
            type: "Polygon",
            coordinates: [
              [
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
              ],
            ],
          },
          properties: { name: summary.name },
        },
      ],
    };
    const src = appState.map.getSource("city-bbox");
    if (src) src.setData(bboxPoly);

    if (shouldFit) {
      appState.map.fitBounds(
        [
          [west, south],
          [east, north],
        ],
        { padding: { top: 44, bottom: 96, left: 44, right: 330 }, duration: 900, maxZoom: 14.2 }
      );
    }
  }

  function clearMatchLayers() {
    if (!appState.mapReady) return;
    for (const id of [
      "alt-routes",
      "gt-route",
      "winner-route",
      "winner-progress",
      "particles",
      "route-markers",
      "live-pinpoint",
    ]) {
      const src = appState.map.getSource(id);
      if (src) src.setData(emptyFeatureCollection());
    }
  }

  function applyLayerVisibility() {
    if (!appState.mapReady) return;
    const m = appState.map;
    const setVis = (ids, visible) => {
      const v = visible ? "visible" : "none";
      for (const id of ids) {
        if (m.getLayer(id)) m.setLayoutProperty(id, "visibility", v);
      }
    };
    setVis(["particles-halo", "particles-core"], dom.toggleParticles.checked);
    setVis(
      ["live-pinpoint-pulse", "live-pinpoint-arrow", "winner-progress-glow", "winner-progress-core"],
      dom.togglePinpoint.checked
    );
    setVis(["alt-routes-line"], dom.toggleAltRoutes.checked);
    setVis(
      ["gt-route-glow", "gt-route-line"],
      Boolean(appState.currentResult?.ground_truth) && dom.toggleGroundTruth.checked
    );
  }

  function fitCoords(coords, extraPaddingRight = 335) {
    if (!appState.mapReady || !coords || coords.length < 2) return;
    let minLon = Infinity;
    let maxLon = -Infinity;
    let minLat = Infinity;
    let maxLat = -Infinity;
    for (const pt of coords) {
      if (pt[0] < minLon) minLon = pt[0];
      if (pt[0] > maxLon) maxLon = pt[0];
      if (pt[1] < minLat) minLat = pt[1];
      if (pt[1] > maxLat) maxLat = pt[1];
    }
    if (!Number.isFinite(minLon)) return;
    appState.map.fitBounds(
      [
        [minLon, minLat],
        [maxLon, maxLat],
      ],
      {
        padding: { top: 68, bottom: 112, left: 68, right: extraPaddingRight },
        duration: 850,
        maxZoom: 16.2,
      }
    );
  }

  // --------------------------------------------------------------------------
  // API Helpers & Initial Bootstrap
  // --------------------------------------------------------------------------
  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { detail: text || `HTTP ${resp.status}` };
    }
    if (!resp.ok) {
      throw new Error(data.detail || `Request failed (${resp.status})`);
    }
    return data;
  }

  async function bootstrapStatus() {
    try {
      const status = await apiJson("/api/status");
      if (status.chip) {
        dom.chipLabel.textContent = status.chip;
      }
      if (Array.isArray(status.fov_presets) && status.fov_presets.length > 0) {
        populateFovPresets(status.fov_presets);
      }
      appState.cachedMaps = status.cached_maps || [];
      updateCachedMapIndicators();

      if (status.map_summary) {
        setActiveMapSummary(status.map_summary, true);
      } else {
        dom.activeCityName.textContent = "No map loaded";
        dom.activeCityMeta.textContent = "Select a city to load";
      }
    } catch (err) {
      dom.activeCityName.textContent = "Server offline";
      dom.activeCityMeta.textContent = err.message;
    }
  }

  function populateFovPresets(presets) {
    dom.fovSelect.innerHTML = "";
    for (const item of presets) {
      const opt = document.createElement("option");
      if (typeof item === "string") {
        opt.value = item;
        opt.textContent = item;
      } else {
        opt.value = item.id ?? "auto";
        opt.textContent = item.label ?? item.id ?? "Auto";
      }
      dom.fovSelect.appendChild(opt);
    }
  }

  function setActiveMapSummary(summary, fitMap = true) {
    appState.activeMap = summary;
    dom.activeCityName.textContent = summary.name;
    dom.activeCityMeta.textContent = `${summary.total_road_km} km · ${summary.num_edges.toLocaleString()} edges · ${summary.radius_km} km`;
    dom.roundaboutHint.textContent =
      summary.roundabout_edges > 0
        ? `${summary.roundabout_edges} rb edges`
        : "none in area";
    dom.cityQueryInput.value = "";
    dom.radiusSlider.value = String(Math.min(6, Math.max(1.5, summary.radius_km || 3)));
    dom.radiusValue.textContent = `${Number(dom.radiusSlider.value).toFixed(1)} km`;

    updateCachedMapIndicators();
    renderCityBounds(summary, fitMap);
  }

  function updateCachedMapIndicators() {
    dom.cachedCountBadge.textContent = `${appState.cachedMaps.length} CACHED`;
    const activeNameLower = (appState.activeMap?.name || "").toLowerCase();
    const cachedNamesLower = appState.cachedMaps.map((m) => (m.name || "").toLowerCase());

    dom.quickCityPills.querySelectorAll(".city-pill").forEach((pill) => {
      const city = (pill.dataset.city || "").toLowerCase();
      const normalized = city.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
      const isActive =
        activeNameLower.includes(city) ||
        activeNameLower.normalize("NFD").replace(/[\u0300-\u036f]/g, "").includes(normalized);
      const isCached = cachedNamesLower.some(
        (n) =>
          n.includes(city) ||
          n.normalize("NFD").replace(/[\u0300-\u036f]/g, "").includes(normalized)
      );
      pill.classList.toggle("active", isActive);
      pill.classList.toggle("cached", isCached);
    });
  }

  // --------------------------------------------------------------------------
  // Map Loading
  // --------------------------------------------------------------------------
  async function loadCityMap(query, radiusKm) {
    const clean = (query || "").trim();
    if (!clean) return;
    showNotice(dom.mapNotice, `Loading OSM road graph for "${clean}" (${radiusKm.toFixed(1)} km)…`, "info");
    setButtonLoading(dom.loadMapBtn, dom.loadMapBtnText, true, "Loading", "Load");
    setMapBusy(true, `FETCHING OSM ROADS: ${clean.toUpperCase()}…`);

    try {
      const data = await apiJson("/api/map/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: clean, radius_km: radiusKm }),
      });
      if (Array.isArray(data.cached_maps)) {
        appState.cachedMaps = data.cached_maps;
      }
      const summary = data.map_summary || data;
      // Clear previous match overlays from the old city
      stopPlayback();
      appState.currentResult = null;
      clearMatchLayers();
      resetTelemetryToStandby();
      setActiveMapSummary(summary, true);
      showNotice(dom.mapNotice, "");
    } catch (err) {
      showNotice(dom.mapNotice, err.message, "error");
    } finally {
      setButtonLoading(dom.loadMapBtn, dom.loadMapBtnText, false, "Loading", "Load");
      setMapBusy(false);
    }
  }

  // --------------------------------------------------------------------------
  // Stress Test & Video Geolocation Execution
  // --------------------------------------------------------------------------
  async function runStressTest() {
    showNotice(dom.stressNotice, "");
    setButtonLoading(dom.runStressBtn, dom.runStressBtnText, true, "Solving…", "Run Hidden Route Test");
    setMapBusy(true, "RUNNING TURN-ANCHORED BEAM SEARCH…");

    try {
      const payload = {
        scale_error: Number(dom.scaleErrorSlider.value),
        yaw_noise_deg: Number(dom.yawNoiseSlider.value),
        min_turns: Number(dom.minTurnsSlider.value),
        prefer_roundabout: Boolean(dom.preferRoundaboutCheck.checked),
      };
      const result = await apiJson("/api/stress-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (result.map_summary && (!appState.activeMap || appState.activeMap.cache_key !== result.map_summary.cache_key)) {
        setActiveMapSummary(result.map_summary, false);
      }
      ingestMatchResult(result);
    } catch (err) {
      showNotice(dom.stressNotice, err.message, "error");
    } finally {
      setButtonLoading(dom.runStressBtn, dom.runStressBtnText, false, "Solving…", "Run Hidden Route Test");
      setMapBusy(false);
    }
  }

  async function runVideoGeolocation() {
    if (!appState.selectedVideoFile) {
      showNotice(dom.videoNotice, "Please drop or select a video file first.", "error");
      return;
    }

    const blurOn = Boolean(dom.privacyBlurToggle.checked);
    showNotice(
      dom.videoNotice,
      blurOn
        ? "Applying 35px privacy blur, extracting optical-flow odometry & solving OSM graph…"
        : "Extracting monocular visual odometry & solving OSM road graph…",
      "info"
    );
    setButtonLoading(dom.locateVideoBtn, dom.locateVideoBtnText, true, "Extracting & Solving…", "Locate Video on OSM");
    setMapBusy(true, blurOn ? "BLURRING CLIP + EXTRACTING MOTION…" : "EXTRACTING VIDEO MOTION + SOLVING…");

    try {
      const fd = new FormData();
      fd.append("video", appState.selectedVideoFile);
      fd.append("privacy_blur", String(blurOn));
      fd.append("blur_ksize", "35");
      fd.append("fov_preset", dom.fovSelect.value || "auto");
      fd.append("max_duration_sec", dom.maxDurSelect.value || "90");

      const result = await apiJson("/api/locate-video", {
        method: "POST",
        body: fd,
      });

      if (result.map_summary && (!appState.activeMap || appState.activeMap.cache_key !== result.map_summary.cache_key)) {
        setActiveMapSummary(result.map_summary, false);
      }
      showNotice(dom.videoNotice, "");
      ingestMatchResult(result);
    } catch (err) {
      showNotice(dom.videoNotice, err.message, "error");
    } finally {
      setButtonLoading(dom.locateVideoBtn, dom.locateVideoBtnText, false, "Extracting & Solving…", "Locate Video on OSM");
      dom.locateVideoBtn.disabled = !appState.selectedVideoFile;
      setMapBusy(false);
    }
  }

  // --------------------------------------------------------------------------
  // Match Result Ingestion & UI Population
  // --------------------------------------------------------------------------
  function ingestMatchResult(result) {
    stopPlayback();
    appState.currentResult = result;
    appState.selectedCandidateRank = result.candidates?.[0]?.rank ?? 1;
    appState.lastRenderedSnapIdx = -1;

    const motion = result.motion_summary || {};
    const snaps = result.snapshots || [];
    const lastSnapTime = snaps.length ? Number(snaps[snaps.length - 1].time_sec) : 0;
    appState.durationSec = Math.max(Number(motion.duration_sec) || 0, lastSnapTime, 0.1);
    appState.playbackTimeSec = 0;

    // 1. Update Top Bar Status Pill & Solve Latency
    updateLockPill(result.lock_status, result.top_confidence_pct);
    const ms = result.pf_ms ?? result.total_ms;
    dom.solveTimeBadge.textContent = ms !== undefined ? `${Math.round(ms)} ms` : "DONE";

    // 2. Update Stress Test Eval Card (if stress test mode)
    if (result.eval && result.ground_truth) {
      dom.stressEvalCard.classList.remove("hidden");
      const top1Err = result.eval.top1_error_m;
      const meanErr = result.eval.top1_mean_route_error_m;
      const rank = result.eval.matched_rank;
      const estScale = result.candidates?.[0]?.est_speed_scale;
      const injScale = result.ground_truth.injected_scale_error;

      dom.evalTop1Err.textContent = formatMeters(top1Err);
      dom.evalTop1Err.className = `eval-v mono ${errorColorClass(top1Err)}`;

      dom.evalMeanErr.textContent = formatMeters(meanErr);
      dom.evalMeanErr.className = `eval-v mono ${errorColorClass(meanErr)}`;

      dom.evalRank.textContent = rank ? `#${rank}` : "MISS";
      dom.evalRank.className = `eval-v mono ${rank === 1 ? "val-emerald" : rank ? "val-amber" : "val-rose"}`;

      if (estScale && injScale) {
        const expectedScale = 1.0 / injScale;
        dom.evalScale.textContent = `${estScale.toFixed(2)}× (true ${expectedScale.toFixed(2)}×)`;
      } else {
        dom.evalScale.textContent = estScale ? `${estScale.toFixed(2)}×` : "--";
      }
    } else {
      dom.stressEvalCard.classList.add("hidden");
    }

    // 3. Setup Synced Video Player (if video mode)
    if (result.video_url) {
      appState.hasSyncedVideo = true;
      dom.videoPlayerCard.classList.remove("hidden");
      dom.syncedVideo.src = result.video_url;
      dom.syncedVideo.currentTime = 0;
      dom.syncedVideo.playbackRate = appState.playbackSpeed;
      dom.videoBlurStamp.classList.toggle("hidden", !result.privacy_blur);

      const voMeta = result.vo_meta || {};
      const parts = [];
      if (result.filename) parts.push(result.filename);
      const fpsVal = voMeta.sample_fps ?? voMeta.fps;
      if (fpsVal) parts.push(`${Number(fpsVal).toFixed(1)} fps`);
      if (voMeta.hfov_deg) parts.push(`FOV ${Math.round(voMeta.hfov_deg)}°`);
      const framesVal = voMeta.n_frames ?? voMeta.frames_processed;
      if (framesVal) parts.push(`${framesVal} frames`);
      if (voMeta.roundabout_detected) parts.push(`RB ${voMeta.roundabout_spin || "DETECTED"}`);
      if (voMeta.tunnel_detected) parts.push("TUNNEL");
      dom.videoMetaStrip.textContent = parts.join(" · ") || "Synced visual odometry preview";
    } else {
      appState.hasSyncedVideo = false;
      dom.syncedVideo.pause();
      dom.syncedVideo.removeAttribute("src");
      dom.videoPlayerCard.classList.add("hidden");
    }

    // 4. Update Telemetry Headers, Turn Badges, Anonymity Bar, Scrubber Ticks
    dom.telemetryDistBadge.textContent = `${Math.round(motion.total_dist_m || 0)} m · ${appState.durationSec.toFixed(1)} s`;
    dom.ghostAnchorReadout.textContent = `ANCHOR STEP ${result.anchor_step ?? 0} · ${(result.n_particles || 0).toLocaleString()} SEEDS`;

    renderTurnBadges(motion.detected_turns || []);
    renderAnonymityBar(result.anonymity_cutoff_sec, appState.durationSec);
    renderScrubberMarkers(motion.detected_turns || [], result.anonymity_cutoff_sec, appState.durationSec);
    renderCandidatesDrawer(result.candidates || []);

    // 5. Enable Playback Controls & Render Map
    dom.playPauseBtn.disabled = false;
    dom.timelineScrubber.disabled = false;
    dom.gtToggleWrap.classList.toggle("hidden", !result.ground_truth);

    renderFullMatchOnMap();
    // Zoom out slightly to city extent first so user watches the entire city particle cloud collapse!
    if (result.map_summary) {
      renderCityBounds(result.map_summary, true);
    }

    // Render frame 0 & immediately launch Particle Collapse animation!
    updateFrameAtTime(0, true);
    startPlayback();
  }

  function errorColorClass(errM) {
    if (errM === null || errM === undefined) return "";
    if (errM <= 55) return "val-emerald";
    if (errM <= 160) return "val-amber";
    return "val-rose";
  }

  function updateLockPill(status, confPct) {
    dom.lockStatusPill.classList.remove(
      "status-standby",
      "status-locked",
      "status-converging",
      "status-ambiguous"
    );
    if (!status) {
      dom.lockStatusPill.classList.add("status-standby");
      dom.lockStatusText.textContent = "STANDBY";
      dom.lockConfText.textContent = "";
      return;
    }
    const s = String(status).toUpperCase();
    dom.lockStatusText.textContent = s;
    dom.lockConfText.textContent = Number.isFinite(Number(confPct))
      ? `${Number(confPct).toFixed(1)}%`
      : "";
    if (s === "LOCKED") dom.lockStatusPill.classList.add("status-locked");
    else if (s === "CONVERGING") dom.lockStatusPill.classList.add("status-converging");
    else dom.lockStatusPill.classList.add("status-ambiguous");
  }

  function resetTelemetryToStandby() {
    updateLockPill(null, null);
    dom.solveTimeBadge.textContent = "IDLE";
    dom.stressEvalCard.classList.add("hidden");
    dom.gtToggleWrap.classList.add("hidden");
    dom.telemetryDistBadge.textContent = "0 m · 0.0 s";
    dom.ghostSpeedReadout.textContent = "0.0 m/s";
    dom.ghostAnchorReadout.textContent = "NO TRAJECTORY";
    dom.compassNeedleGroup.setAttribute("transform", "rotate(0 44 44)");
    dom.compassYawVal.textContent = "0.0°/s";
    dom.compassHdgVal.textContent = "ΔHDG 0°";
    dom.turnsCountBadge.textContent = "0";
    dom.turnBadgesList.innerHTML =
      '<div class="empty-hint mono">Run a test or upload video to detect turns.</div>';
    dom.anonymityBadge.textContent = "--";
    dom.anonymitySafeZone.style.width = "100%";
    dom.anonymityExposedZone.style.width = "0%";
    dom.anonymityCutoffPin.classList.add("hidden");
    dom.anonymityPlayhead.style.left = "0%";
    dom.anonymityCaption.textContent =
      "Measures the exact second turn geometry collapses to <260 m unique on the road graph.";

    dom.candidatesCount.textContent = "0";
    dom.candidatesList.innerHTML = `
      <div class="drawer-empty">
        <div class="drawer-empty-icon">◎</div>
        <div class="drawer-empty-title">Ready to Geolocate</div>
        <div class="drawer-empty-sub">
          Click <strong>Run Hidden Route Test</strong> for a 1-click live demo on any city, or upload a driving clip.
        </div>
      </div>`;

    dom.playPauseBtn.disabled = true;
    dom.timelineScrubber.disabled = true;
    dom.timelineScrubber.value = "0";
    dom.scrubberMarkers.innerHTML = "";
    dom.playbackTimeText.textContent = "0:00.0 / 0:00.0";
    dom.playbackStepText.textContent = "STEP 0 / 0";
    dom.playbackSpreadText.textContent = "-- m";
    dom.playbackEssText.textContent = "--";
    dom.livePinpointHud.classList.add("hidden");
    drawGhostCanvas([], 0, []);
  }

  // --------------------------------------------------------------------------
  // Turn Badges, Anonymity Bar, Scrubber Ticks & Candidates Drawer
  // --------------------------------------------------------------------------
  function renderTurnBadges(turns) {
    dom.turnsCountBadge.textContent = String(turns.length);
    if (!turns.length) {
      dom.turnBadgesList.innerHTML =
        '<div class="empty-hint mono">No sharp turns (&gt;26°) detected.</div>';
      return;
    }
    dom.turnBadgesList.innerHTML = "";
    turns.forEach((tr, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "turn-badge";
      btn.dataset.time = String(tr.time_sec);
      const deg = Math.round(Number(tr.angle_deg) || 0);
      const sign = deg > 0 ? "+" : "";
      const dir = tr.direction || (deg >= 0 ? "LEFT" : "RIGHT");
      btn.textContent = `T${idx + 1}: ${sign}${deg}° ${dir} @ ${Number(tr.time_sec).toFixed(1)}s`;
      btn.title = "Jump playback to this turn";
      btn.addEventListener("click", () => {
        seekToTime(Number(tr.time_sec));
      });
      dom.turnBadgesList.appendChild(btn);
    });
  }

  function updateTurnBadgesHighlight(curTime) {
    const badges = dom.turnBadgesList.querySelectorAll(".turn-badge");
    badges.forEach((b) => {
      const t = Number(b.dataset.time);
      const isCurrent = Math.abs(curTime - t) <= 1.3;
      const isPassed = curTime >= t - 0.15;
      b.classList.toggle("current", isCurrent);
      b.classList.toggle("passed", isPassed && !isCurrent);
    });
  }

  function renderAnonymityBar(cutoffSec, durationSec) {
    if (cutoffSec === null || cutoffSec === undefined || !Number.isFinite(Number(cutoffSec))) {
      dom.anonymityBadge.textContent = "AMBIGUOUS (>260 m)";
      dom.anonymityBadge.className = "anonymity-badge mono val-cyan";
      dom.anonymitySafeZone.style.width = "100%";
      dom.anonymityExposedZone.style.width = "0%";
      dom.anonymityCutoffPin.classList.add("hidden");
      dom.anonymityCaption.textContent =
        "Spread never dropped below 260 m — clip remained geometrically ambiguous across multiple streets.";
      return;
    }

    const pct = Math.max(0, Math.min(100, (Number(cutoffSec) / Math.max(durationSec, 0.1)) * 100));
    dom.anonymityBadge.textContent = `UNIQUE @ ${formatShortClock(cutoffSec)}`;
    dom.anonymityBadge.className = "anonymity-badge mono val-amber";
    dom.anonymitySafeZone.style.width = `${pct.toFixed(1)}%`;
    dom.anonymityExposedZone.style.width = `${(100 - pct).toFixed(1)}%`;
    dom.anonymityCutoffPin.style.left = `${pct.toFixed(1)}%`;
    dom.anonymityCutoffPin.classList.remove("hidden");
    dom.anonymityCaption.innerHTML = `Unique at <strong class="mono val-amber">${formatShortClock(
      cutoffSec
    )}</strong> — trim clip earlier to stay anonymous (&lt;260 m spread).`;
  }

  function renderScrubberMarkers(turns, cutoffSec, durationSec) {
    dom.scrubberMarkers.innerHTML = "";
    const dur = Math.max(durationSec, 0.1);
    for (const tr of turns) {
      const pct = Math.max(0, Math.min(100, (Number(tr.time_sec) / dur) * 100));
      const tick = document.createElement("div");
      tick.className = "scrubber-tick tick-turn";
      tick.style.left = `${pct.toFixed(2)}%`;
      dom.scrubberMarkers.appendChild(tick);
    }
    if (cutoffSec !== null && cutoffSec !== undefined && Number.isFinite(Number(cutoffSec))) {
      const pct = Math.max(0, Math.min(100, (Number(cutoffSec) / dur) * 100));
      const tick = document.createElement("div");
      tick.className = "scrubber-tick tick-cutoff";
      tick.style.left = `${pct.toFixed(2)}%`;
      dom.scrubberMarkers.appendChild(tick);
    }
  }

  function renderCandidatesDrawer(candidates) {
    dom.candidatesCount.textContent = String(candidates.length);
    if (!candidates.length) {
      dom.candidatesList.innerHTML = `
        <div class="drawer-empty">
          <div class="drawer-empty-title">No Candidates Found</div>
          <div class="drawer-empty-sub">Try a larger map radius or lower yaw noise.</div>
        </div>`;
      return;
    }

    dom.candidatesList.innerHTML = "";
    candidates.forEach((cand) => {
      const card = document.createElement("div");
      card.className = `cand-card${cand.rank === appState.selectedCandidateRank ? " selected" : ""}`;
      card.dataset.rank = String(cand.rank);

      const streets =
        cand.street_names && cand.street_names.length
          ? cand.street_names.join(" → ")
          : "Unnamed road segments";

      let errHtml = "";
      if (cand.endpoint_error_m !== undefined && cand.endpoint_error_m !== null) {
        const errCls =
          cand.endpoint_error_m <= 55
            ? "err-good"
            : cand.endpoint_error_m <= 160
            ? "err-mid"
            : "err-bad";
        errHtml = `<span class="cand-err-pill mono ${errCls}">Err ${formatMeters(
          cand.endpoint_error_m
        )}</span>`;
      }

      const confPct = Math.max(0, Math.min(100, Number(cand.confidence_pct) || 0));

      card.innerHTML = `
        <div class="cand-top">
          <div class="cand-rank-conf">
            <span class="cand-rank mono${cand.rank === 1 ? " rank-1" : ""}">#${cand.rank}</span>
            <span class="cand-conf mono">${confPct.toFixed(1)}%</span>
          </div>
          ${errHtml}
        </div>
        <div class="cand-bar-track">
          <div class="cand-bar-fill" style="width:${Math.max(4, confPct)}%"></div>
        </div>
        <div class="cand-streets" title="${escapeHtml(streets)}">${escapeHtml(streets)}</div>
        <div class="cand-meta mono">
          <span>Scale ${Number(cand.est_speed_scale || 1).toFixed(2)}×</span>
          <span>${Math.round(cand.matched_dist_m || 0)} m</span>
          <span>${cand.particle_count ?? 0} beams</span>
        </div>
      `;

      card.addEventListener("click", () => {
        selectCandidate(cand.rank, true);
      });
      dom.candidatesList.appendChild(card);
    });
  }

  function selectCandidate(rank, flyTo = true) {
    if (!appState.currentResult) return;
    appState.selectedCandidateRank = rank;

    dom.candidatesList.querySelectorAll(".cand-card").forEach((el) => {
      el.classList.toggle("selected", Number(el.dataset.rank) === rank);
    });

    renderSelectedAndAltRoutes();
    updateFrameAtTime(appState.playbackTimeSec, true);

    if (flyTo) {
      const cand = (appState.currentResult.candidates || []).find((c) => c.rank === rank);
      if (cand && cand.geojson_coords && cand.geojson_coords.length >= 2) {
        fitCoords(cand.geojson_coords);
      }
    }
  }

  // --------------------------------------------------------------------------
  // Map GeoJSON Rendering (Routes, Ground Truth, Animated Particle Cloud)
  // --------------------------------------------------------------------------
  function renderFullMatchOnMap() {
    if (!appState.mapReady || !appState.currentResult) return;
    const res = appState.currentResult;

    // Ground Truth Line
    const gtSrc = appState.map.getSource("gt-route");
    if (gtSrc) {
      if (res.ground_truth?.geojson_coords?.length >= 2) {
        gtSrc.setData({
          type: "FeatureCollection",
          features: [
            {
              type: "Feature",
              geometry: {
                type: "LineString",
                coordinates: res.ground_truth.geojson_coords,
              },
              properties: {},
            },
          ],
        });
      } else {
        gtSrc.setData(emptyFeatureCollection());
      }
    }

    renderSelectedAndAltRoutes();
    applyLayerVisibility();
  }

  function renderSelectedAndAltRoutes() {
    if (!appState.mapReady || !appState.currentResult) return;
    const res = appState.currentResult;
    const candidates = res.candidates || [];
    const selected =
      candidates.find((c) => c.rank === appState.selectedCandidateRank) || candidates[0];

    const altFeatures = [];
    for (const c of candidates) {
      if (selected && c.rank === selected.rank) continue;
      if (c.geojson_coords && c.geojson_coords.length >= 2) {
        altFeatures.push({
          type: "Feature",
          geometry: { type: "LineString", coordinates: c.geojson_coords },
          properties: { rank: c.rank },
        });
      }
    }
    const altSrc = appState.map.getSource("alt-routes");
    if (altSrc) altSrc.setData({ type: "FeatureCollection", features: altFeatures });

    const winSrc = appState.map.getSource("winner-route");
    const markerFeatures = [];
    if (selected && selected.geojson_coords && selected.geojson_coords.length >= 2) {
      if (winSrc) {
        winSrc.setData({
          type: "FeatureCollection",
          features: [
            {
              type: "Feature",
              geometry: { type: "LineString", coordinates: selected.geojson_coords },
              properties: { rank: selected.rank },
            },
          ],
        });
      }
      markerFeatures.push({
        type: "Feature",
        geometry: { type: "Point", coordinates: selected.geojson_coords[0] },
        properties: { kind: "start" },
      });
      markerFeatures.push({
        type: "Feature",
        geometry: {
          type: "Point",
          coordinates: selected.geojson_coords[selected.geojson_coords.length - 1],
        },
        properties: { kind: "end" },
      });
    } else if (winSrc) {
      winSrc.setData(emptyFeatureCollection());
    }

    if (res.ground_truth?.geojson_coords?.length >= 2 && dom.toggleGroundTruth.checked) {
      const gtCoords = res.ground_truth.geojson_coords;
      markerFeatures.push({
        type: "Feature",
        geometry: { type: "Point", coordinates: gtCoords[gtCoords.length - 1] },
        properties: { kind: "gt_end" },
      });
    }

    const mkSrc = appState.map.getSource("route-markers");
    if (mkSrc) mkSrc.setData({ type: "FeatureCollection", features: markerFeatures });
  }

  function renderParticleSnapshot(snap) {
    if (!appState.mapReady) return;
    const src = appState.map.getSource("particles");
    if (!src) return;
    if (!snap || !snap.points || !snap.points.length) {
      src.setData(emptyFeatureCollection());
      return;
    }
    const features = snap.points.map((pt) => ({
      type: "Feature",
      geometry: { type: "Point", coordinates: pt },
      properties: {},
    }));
    src.setData({ type: "FeatureCollection", features });
  }

  // --------------------------------------------------------------------------
  // Synchronized Playback Engine (Particles + Ghost Snake + Compass + Video)
  // --------------------------------------------------------------------------
  function startPlayback() {
    if (!appState.currentResult) return;
    if (appState.playbackTimeSec >= appState.durationSec - 0.05) {
      appState.playbackTimeSec = 0;
      if (appState.hasSyncedVideo) {
        try {
          dom.syncedVideo.currentTime = 0;
        } catch {}
      }
    }
    appState.isPlaying = true;
    appState.lastRafTs = null;
    dom.playPauseIcon.textContent = "❚❚";

    if (appState.hasSyncedVideo) {
      dom.syncedVideo.playbackRate = appState.playbackSpeed;
      dom.syncedVideo.play().catch(() => {});
    }

    if (appState.rafId !== null) cancelAnimationFrame(appState.rafId);
    appState.rafId = requestAnimationFrame(playbackLoop);
  }

  function stopPlayback() {
    appState.isPlaying = false;
    appState.lastRafTs = null;
    dom.playPauseIcon.textContent = "▶";
    if (appState.rafId !== null) {
      cancelAnimationFrame(appState.rafId);
      appState.rafId = null;
    }
    if (appState.hasSyncedVideo && !dom.syncedVideo.paused) {
      dom.syncedVideo.pause();
    }
  }

  function togglePlayback() {
    if (!appState.currentResult) return;
    if (appState.isPlaying) stopPlayback();
    else startPlayback();
  }

  function seekToTime(targetSec) {
    if (!appState.currentResult) return;
    const clamped = Math.max(0, Math.min(appState.durationSec, targetSec));
    appState.playbackTimeSec = clamped;
    if (appState.hasSyncedVideo && Number.isFinite(dom.syncedVideo.duration)) {
      try {
        dom.syncedVideo.currentTime = Math.min(clamped, dom.syncedVideo.duration);
      } catch {}
    }
    updateFrameAtTime(clamped, true);
  }

  function playbackLoop(ts) {
    if (!appState.isPlaying) return;

    if (appState.hasSyncedVideo && !dom.syncedVideo.paused && !dom.syncedVideo.ended) {
      appState.playbackTimeSec = Math.min(dom.syncedVideo.currentTime, appState.durationSec);
    } else {
      if (appState.lastRafTs !== null) {
        const dt = Math.min(0.12, (ts - appState.lastRafTs) / 1000);
        // Pace nicely so a 60s route animates smoothly in real time scaled by speed,
        // with a crisp minimum speed factor for Stress Test (no video) so collapse feels electric
        const baseScale = appState.hasSyncedVideo ? 1.0 : 3.2;
        appState.playbackTimeSec += dt * appState.playbackSpeed * baseScale;
      }
      appState.lastRafTs = ts;
    }

    if (appState.playbackTimeSec >= appState.durationSec) {
      appState.playbackTimeSec = appState.durationSec;
      updateFrameAtTime(appState.playbackTimeSec, true);
      stopPlayback();
      // Gently fly into the locked winner route once particle collapse finishes!
      const winner = (appState.currentResult?.candidates || []).find(
        (c) => c.rank === appState.selectedCandidateRank
      );
      if (winner?.geojson_coords?.length >= 2) {
        fitCoords(winner.geojson_coords);
      }
      return;
    }

    updateFrameAtTime(appState.playbackTimeSec, false);
    appState.rafId = requestAnimationFrame(playbackLoop);
  }

  function findSnapshotIndexForTime(snapshots, tSec) {
    if (!snapshots || !snapshots.length) return -1;
    let best = 0;
    for (let i = 0; i < snapshots.length; i += 1) {
      if (Number(snapshots[i].time_sec) <= tSec + 0.05) {
        best = i;
      } else {
        break;
      }
    }
    return best;
  }

  function updateFrameAtTime(tSec, forceSnap = false) {
    const res = appState.currentResult;
    if (!res) return;

    const dur = Math.max(appState.durationSec, 0.1);
    const frac = Math.max(0, Math.min(1, tSec / dur));

    // Scrubber & time display
    dom.timelineScrubber.value = String(Math.round(frac * 1000));
    dom.playbackTimeText.textContent = `${formatClock(tSec)} / ${formatClock(dur)}`;
    dom.anonymityPlayhead.style.left = `${(frac * 100).toFixed(2)}%`;
    if (appState.hasSyncedVideo) {
      dom.videoTimeStamp.textContent = formatClock(tSec);
    }

    // Active snapshot (particle cloud + spread + ESS)
    const snaps = res.snapshots || [];
    const snapIdx = findSnapshotIndexForTime(snaps, tSec);
    let activeSnap = null;
    if (snapIdx >= 0) {
      activeSnap = snaps[snapIdx];
      dom.playbackStepText.textContent = `STEP ${activeSnap.step} / ${res.n_steps ?? 0}`;

      const spread = Number(activeSnap.spread_m);
      dom.playbackSpreadText.textContent = formatMeters(spread);
      dom.playbackSpreadText.className = `spread-val ${
        spread <= 260 ? "val-emerald" : spread <= 650 ? "val-amber" : "val-cyan"
      }`;
      dom.playbackEssText.textContent =
        activeSnap.ess !== undefined ? Math.round(activeSnap.ess).toLocaleString() : "--";

      if (forceSnap || snapIdx !== appState.lastRenderedSnapIdx) {
        appState.lastRenderedSnapIdx = snapIdx;
        renderParticleSnapshot(activeSnap);
      }
    }

    // Live Per-Second Confident Pinpoint Beacon + Progressive Trail + HUD
    updateLivePinpoint(tSec, activeSnap);

    // Ghost trajectory canvas + live yaw compass + turn highlights
    const motion = res.motion_summary || {};
    const ghostPts = motion.ghost_points || [];
    const turns = motion.detected_turns || [];
    drawGhostCanvas(ghostPts, tSec, turns);
    updateYawCompass(ghostPts, tSec);
    updateTurnBadgesHighlight(tSec);
  }

  function formatCompassCardinal(deg) {
    const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    const norm = ((Number(deg) || 0) % 360 + 360) % 360;
    const idx = Math.round(norm / 45) % 8;
    return `${String(Math.round(norm)).padStart(3, "0")}° ${dirs[idx]}`;
  }

  function formatLatLon(lat, lon) {
    const la = Number(lat);
    const lo = Number(lon);
    if (!Number.isFinite(la) || !Number.isFinite(lo)) return "--";
    const ns = la >= 0 ? "N" : "S";
    const ew = lo >= 0 ? "E" : "W";
    return `${Math.abs(la).toFixed(5)}° ${ns}, ${Math.abs(lo).toFixed(5)}° ${ew}`;
  }

  function approxMetersBetween(lat1, lon1, lat2, lon2) {
    const dLat = (lat2 - lat1) * 111320;
    const dLon = (lon2 - lon1) * 111320 * Math.cos((lat1 * Math.PI) / 180);
    return Math.hypot(dLat, dLon);
  }

  function interpolateTimedPoint(timedPoints, tSec) {
    if (!Array.isArray(timedPoints) || !timedPoints.length) return null;
    if (tSec <= timedPoints[0].t) {
      return { pt: timedPoints[0], trail: [[timedPoints[0].lon, timedPoints[0].lat]] };
    }
    const trail = [[timedPoints[0].lon, timedPoints[0].lat]];
    for (let i = 1; i < timedPoints.length; i += 1) {
      const p1 = timedPoints[i];
      if (p1.t < tSec) {
        trail.push([p1.lon, p1.lat]);
        continue;
      }
      const p0 = timedPoints[i - 1];
      const dt = Math.max(p1.t - p0.t, 1e-4);
      const a = Math.max(0, Math.min(1, (tSec - p0.t) / dt));
      const lon = p0.lon + (p1.lon - p0.lon) * a;
      const lat = p0.lat + (p1.lat - p0.lat) * a;
      // Shortest-arc heading interpolation
      let dh = ((p1.hdg - p0.hdg + 540) % 360) - 180;
      const hdg = (((p0.hdg + dh * a) % 360) + 360) % 360;
      const street = a < 0.5 ? p0.street || p1.street : p1.street || p0.street;
      trail.push([lon, lat]);
      return { pt: { t: tSec, lon, lat, hdg, street }, trail };
    }
    const last = timedPoints[timedPoints.length - 1];
    return { pt: last, trail };
  }

  function updateLivePinpoint(tSec, snap) {
    const res = appState.currentResult;
    if (!res) {
      dom.livePinpointHud.classList.add("hidden");
      return;
    }

    dom.livePinpointHud.classList.remove("hidden", "state-locked", "state-converging", "state-searching");

    const candidates = res.candidates || [];
    const selected =
      candidates.find((c) => c.rank === appState.selectedCandidateRank) || candidates[0];
    const interp = selected?.timed_points?.length
      ? interpolateTimedPoint(selected.timed_points, tSec)
      : null;

    const localConf = Number(snap?.local_confidence_pct ?? 0);
    const spreadM = Number(snap?.spread_m ?? 9999);
    const isCausalLock = Boolean(snap?.is_pinpointed);
    const cutoffSec =
      res.anonymity_cutoff_sec !== null && res.anonymity_cutoff_sec !== undefined
        ? Number(res.anonymity_cutoff_sec)
        : null;
    const isPostCutoffLock =
      cutoffSec !== null && tSec >= cutoffSec - 0.1 && (res.lock_status === "LOCKED" || localConf >= 45);
    const hasAnchorPassed = snap && snap.best_lat !== null && snap.best_lat !== undefined;

    let mode = "searching";
    if (isCausalLock || isPostCutoffLock) {
      mode = "locked";
    } else if (
      hasAnchorPassed &&
      (localConf >= 20 || spreadM <= 950 || appState.selectedCandidateRank > 1)
    ) {
      mode = "converging";
    }

    // Choose exact live vehicle coordinates: smooth 60fps timed_points along matched road
    // when aligned with the active candidate, falling back to live snapshot leader otherwise.
    let livePose = null;
    if (mode !== "searching") {
      if (interp && interp.pt) {
        if (
          appState.selectedCandidateRank === 1 &&
          hasAnchorPassed &&
          approxMetersBetween(interp.pt.lat, interp.pt.lon, snap.best_lat, snap.best_lon) > 350 &&
          isCausalLock
        ) {
          livePose = {
            lon: snap.best_lon,
            lat: snap.best_lat,
            hdg: snap.best_heading_deg ?? interp.pt.hdg,
            street: snap.best_street || interp.pt.street || "Unnamed road",
          };
        } else {
          livePose = interp.pt;
        }
      } else if (hasAnchorPassed) {
        livePose = {
          lon: snap.best_lon,
          lat: snap.best_lat,
          hdg: snap.best_heading_deg ?? 0,
          street: snap.best_street || "Unnamed road",
        };
      }
    }

    // 1. Update Live Pinpoint Telemetry HUD card
    if (mode === "locked" && livePose) {
      dom.livePinpointHud.classList.add("state-locked");
      dom.pinpointStateText.textContent = "PINPOINT LOCK";
      const displayConf = Math.max(localConf, Number(selected?.confidence_pct || 0));
      dom.pinpointConfText.textContent = `${displayConf.toFixed(1)}% · ${formatShortClock(tSec)}`;
      dom.pinpointStreetText.textContent = livePose.street || "Unnamed road segment";
      dom.pinpointCoordsText.textContent = `${formatLatLon(livePose.lat, livePose.lon)} · ${formatCompassCardinal(
        livePose.hdg
      )}`;
    } else if (mode === "converging" && livePose) {
      dom.livePinpointHud.classList.add("state-converging");
      dom.pinpointStateText.textContent = `TRACKING #${selected?.rank ?? 1}`;
      dom.pinpointConfText.textContent =
        localConf > 0 ? `${localConf.toFixed(1)}% · ${formatShortClock(tSec)}` : formatShortClock(tSec);
      dom.pinpointStreetText.textContent = livePose.street || "Narrowing candidate streets…";
      dom.pinpointCoordsText.textContent = `${formatLatLon(livePose.lat, livePose.lon)} · ${formatCompassCardinal(
        livePose.hdg
      )}`;
    } else {
      dom.livePinpointHud.classList.add("state-searching");
      dom.pinpointStateText.textContent = "SEARCHING";
      dom.pinpointConfText.textContent = `SPREAD ${formatMeters(spreadM)}`;
      dom.pinpointStreetText.textContent = "Not yet confident — awaiting unique turns";
      dom.pinpointCoordsText.textContent = `t = ${formatClock(tSec)} · hiding unverified pinpoint`;
    }

    if (!appState.mapReady) return;
    const pinSrc = appState.map.getSource("live-pinpoint");
    const progSrc = appState.map.getSource("winner-progress");

    if (livePose && dom.togglePinpoint.checked) {
      if (pinSrc) {
        pinSrc.setData({
          type: "FeatureCollection",
          features: [
            {
              type: "Feature",
              geometry: { type: "Point", coordinates: [livePose.lon, livePose.lat] },
              properties: {
                state: mode,
                heading: Number(livePose.hdg) || 0,
              },
            },
          ],
        });
      }

      // Smooth pulsing radar ring animation synced to RAF
      const pulsePhase = 0.5 + 0.5 * Math.sin(performance.now() * 0.006);
      if (appState.map.getLayer("live-pinpoint-pulse")) {
        const baseR = mode === "locked" ? 16 : 13;
        appState.map.setPaintProperty("live-pinpoint-pulse", "circle-radius", baseR + pulsePhase * 11);
        appState.map.setPaintProperty(
          "live-pinpoint-pulse",
          "circle-opacity",
          (mode === "locked" ? 0.34 : 0.22) * (1.0 - 0.55 * pulsePhase)
        );
      }

      if (progSrc) {
        if (interp && interp.trail && interp.trail.length >= 2) {
          progSrc.setData({
            type: "FeatureCollection",
            features: [
              {
                type: "Feature",
                geometry: { type: "LineString", coordinates: interp.trail },
                properties: {},
              },
            ],
          });
        } else {
          progSrc.setData(emptyFeatureCollection());
        }
      }

      // Optional Follow-Cam smooth tracking when checked by user
      if (dom.toggleFollowCam.checked && appState.isPlaying) {
        const nowTs = performance.now();
        if (nowTs - appState.lastFollowPanTs >= 180) {
          appState.lastFollowPanTs = nowTs;
          appState.map.easeTo({
            center: [livePose.lon, livePose.lat],
            zoom: Math.max(appState.map.getZoom(), 15.0),
            duration: 240,
            essential: true,
          });
        }
      }
    } else {
      if (pinSrc) pinSrc.setData(emptyFeatureCollection());
      if (progSrc) progSrc.setData(emptyFeatureCollection());
    }
  }

  // --------------------------------------------------------------------------
  // 2D Ghost Trajectory Canvas & Yaw Compass
  // --------------------------------------------------------------------------
  function drawGhostCanvas(ghostPts, curTime, turns) {
    const canvas = dom.ghostCanvas;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(120, Math.round(rect.width || 380));
    const cssH = Math.max(100, Math.round(rect.height || 175));
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    // Tactical subtle grid
    ctx.strokeStyle = "rgba(34, 211, 238, 0.065)";
    ctx.lineWidth = 1;
    const gridStep = 28;
    for (let x = gridStep; x < cssW; x += gridStep) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, cssH);
      ctx.stroke();
    }
    for (let y = gridStep; y < cssH; y += gridStep) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(cssW, y + 0.5);
      ctx.stroke();
    }

    // Center reticle
    ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
    ctx.beginPath();
    ctx.moveTo(cssW / 2, 16);
    ctx.lineTo(cssW / 2, cssH - 16);
    ctx.moveTo(16, cssH / 2);
    ctx.lineTo(cssW - 16, cssH / 2);
    ctx.stroke();

    if (!ghostPts || ghostPts.length < 2) {
      ctx.fillStyle = "rgba(100, 116, 139, 0.6)";
      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText("AWAITING TURN GEOMETRY", cssW / 2, cssH / 2 + 4);
      ctx.restore();
      return;
    }

    // Compute bounding box in metric ghost coordinates
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of ghostPts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const spanX = Math.max(maxX - minX, 30);
    const spanY = Math.max(maxY - minY, 30);
    const padX = 32;
    const padY = 28;
    const scale = Math.min((cssW - padX * 2) / spanX, (cssH - padY * 2) / spanY);
    const midX = (minX + maxX) * 0.5;
    const midY = (minY + maxY) * 0.5;

    const toPx = (gx, gy) => [
      cssW * 0.5 + (gx - midX) * scale,
      cssH * 0.5 - (gy - midY) * scale,
    ];

    // Update metric scale bar (~48px bar)
    const barMeters = 48 / Math.max(scale, 1e-4);
    const niceM = barMeters >= 200 ? Math.round(barMeters / 50) * 50 : Math.max(10, Math.round(barMeters / 10) * 10);
    dom.ghostScaleBar.textContent = `${niceM} m`;

    // 1. Dim full ghost skeleton
    ctx.beginPath();
    ghostPts.forEach((p, i) => {
      const [px, py] = toPx(p.x, p.y);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = "rgba(34, 211, 238, 0.2)";
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();

    // 2. Active illuminated trail up to curTime
    let headPt = ghostPts[0];
    let prevPt = ghostPts[0];
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ghostPts.length; i += 1) {
      const p = ghostPts[i];
      if (p.t <= curTime + 0.01) {
        const [px, py] = toPx(p.x, p.y);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
        prevPt = headPt;
        headPt = p;
      } else {
        // Interpolate partial segment to exact curTime
        if (i > 0) {
          const p0 = ghostPts[i - 1];
          const dt = Math.max(p.t - p0.t, 1e-4);
          const a = Math.max(0, Math.min(1, (curTime - p0.t) / dt));
          const ix = p0.x + (p.x - p0.x) * a;
          const iy = p0.y + (p.y - p0.y) * a;
          const [px, py] = toPx(ix, iy);
          if (started) ctx.lineTo(px, py);
          prevPt = p0;
          headPt = {
            t: curTime,
            x: ix,
            y: iy,
            speed: p0.speed + (p.speed - p0.speed) * a,
            yaw_deg_s: p0.yaw_deg_s + (p.yaw_deg_s - p0.yaw_deg_s) * a,
          };
        }
        break;
      }
    }

    ctx.save();
    ctx.shadowColor = "#22d3ee";
    ctx.shadowBlur = 10;
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.6;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.restore();

    // 3. Turn event markers along the ghost snake
    if (turns && turns.length) {
      turns.forEach((tr, idx) => {
        const pt = sampleGhostAtTime(ghostPts, Number(tr.time_sec));
        if (!pt) return;
        const [tx, ty] = toPx(pt.x, pt.y);
        const passed = curTime >= Number(tr.time_sec) - 0.15;
        ctx.beginPath();
        ctx.arc(tx, ty, passed ? 3.8 : 2.6, 0, Math.PI * 2);
        ctx.fillStyle = passed ? "#f59e0b" : "rgba(245, 158, 11, 0.35)";
        ctx.fill();
        if (passed) {
          ctx.fillStyle = "rgba(253, 230, 138, 0.92)";
          ctx.font = '9px "JetBrains Mono", monospace';
          ctx.textAlign = "left";
          ctx.fillText(`T${idx + 1}`, tx + 5, ty - 4);
        }
      });
    }

    // 4. Start dot & glowing live vehicle head
    const [sx, sy] = toPx(ghostPts[0].x, ghostPts[0].y);
    ctx.beginPath();
    ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = "#94a3b8";
    ctx.fill();

    const [hx, hy] = toPx(headPt.x, headPt.y);
    ctx.beginPath();
    ctx.arc(hx, hy, 8, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(16, 185, 129, 0.25)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(hx, hy, 4, 0, Math.PI * 2);
    ctx.fillStyle = "#10b981";
    ctx.strokeStyle = "#ecfdf5";
    ctx.lineWidth = 1.3;
    ctx.fill();
    ctx.stroke();

    dom.ghostSpeedReadout.textContent = `${Number(headPt.speed || 0).toFixed(1)} m/s`;
    ctx.restore();
  }

  function sampleGhostAtTime(ghostPts, tSec) {
    if (!ghostPts || !ghostPts.length) return null;
    if (tSec <= ghostPts[0].t) return ghostPts[0];
    for (let i = 1; i < ghostPts.length; i += 1) {
      if (ghostPts[i].t >= tSec) {
        const p0 = ghostPts[i - 1];
        const p1 = ghostPts[i];
        const dt = Math.max(p1.t - p0.t, 1e-4);
        const a = Math.max(0, Math.min(1, (tSec - p0.t) / dt));
        return {
          t: tSec,
          x: p0.x + (p1.x - p0.x) * a,
          y: p0.y + (p1.y - p0.y) * a,
          speed: p0.speed + (p1.speed - p0.speed) * a,
          yaw_deg_s: p0.yaw_deg_s + (p1.yaw_deg_s - p0.yaw_deg_s) * a,
        };
      }
    }
    return ghostPts[ghostPts.length - 1];
  }

  function updateYawCompass(ghostPts, curTime) {
    if (!ghostPts || ghostPts.length < 2) return;
    const pt = sampleGhostAtTime(ghostPts, curTime);
    const ptNext = sampleGhostAtTime(ghostPts, Math.min(curTime + 0.5, appState.durationSec));
    const ptPrev = sampleGhostAtTime(ghostPts, Math.max(0, curTime - 0.5));

    let relHdgDeg = 0;
    if (ptPrev && ptNext) {
      const dx = ptNext.x - ptPrev.x;
      const dy = ptNext.y - ptPrev.y;
      if (Math.hypot(dx, dy) > 0.25) {
        // Initial ghost heading is +pi/2 (North/Up); convert math angle -> CSS clockwise rotation
        const mathAngle = Math.atan2(dy, dx);
        const deltaRad = mathAngle - Math.PI * 0.5;
        // Positive deltaRad = LEFT (CCW), CSS rotate() is CW, so negate!
        relHdgDeg = (-deltaRad * 180) / Math.PI;
      }
    }

    // Wrap into [-180, 180]
    let wrapped = ((relHdgDeg + 180) % 360 + 360) % 360 - 180;
    dom.compassNeedleGroup.setAttribute("transform", `rotate(${wrapped.toFixed(1)} 44 44)`);

    const yawRate = Number(pt?.yaw_deg_s || 0);
    const yawSign = yawRate > 0.5 ? "+" : "";
    dom.compassYawVal.textContent = `${yawSign}${yawRate.toFixed(1)}°/s`;
    dom.compassYawVal.className = `compass-yaw ${Math.abs(yawRate) >= 12 ? "val-amber" : "val-cyan"}`;

    // Display relative heading in standard signed turn convention (+LEFT / -RIGHT)
    const displayHdg = Math.round(-wrapped);
    const hdgSign = displayHdg > 0 ? "+" : "";
    dom.compassHdgVal.textContent = `ΔHDG ${hdgSign}${displayHdg}°`;
  }

  // --------------------------------------------------------------------------
  // Mode Switching & Event Wiring
  // --------------------------------------------------------------------------
  function switchMode(mode) {
    const isVideo = mode === "video";
    dom.tabVideoBtn.classList.toggle("active", isVideo);
    dom.tabVideoBtn.setAttribute("aria-selected", String(isVideo));
    dom.tabStressBtn.classList.toggle("active", !isVideo);
    dom.tabStressBtn.setAttribute("aria-selected", String(!isVideo));
    dom.paneVideo.classList.toggle("hidden", !isVideo);
    dom.paneStress.classList.toggle("hidden", isVideo);
  }

  function handleSelectedVideoFile(file) {
    if (!file) return;
    appState.selectedVideoFile = file;
    dom.videoDropzone.classList.add("has-file");
    dom.dropzoneTitle.textContent = file.name;
    dom.dropzoneSub.textContent = `${formatBytes(file.size)} · ready to geolocate`;
    dom.locateVideoBtn.disabled = false;
    showNotice(dom.videoNotice, "");
  }

  function wireEvents() {
    // Mode tabs
    dom.tabVideoBtn.addEventListener("click", () => switchMode("video"));
    dom.tabStressBtn.addEventListener("click", () => switchMode("stress"));

    // Quick city pills
    dom.quickCityPills.addEventListener("click", (e) => {
      const btn = e.target.closest(".city-pill");
      if (!btn) return;
      const city = btn.dataset.city;
      if (city) {
        dom.cityQueryInput.value = city;
        loadCityMap(city, Number(dom.radiusSlider.value));
      }
    });

    // Search form
    dom.mapLoadForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = dom.cityQueryInput.value.trim() || appState.activeMap?.name || "Lisbon";
      loadCityMap(q, Number(dom.radiusSlider.value));
    });

    dom.radiusSlider.addEventListener("input", () => {
      dom.radiusValue.textContent = `${Number(dom.radiusSlider.value).toFixed(1)} km`;
    });

    // Stress test sliders
    const updateScaleLabel = () => {
      const v = Number(dom.scaleErrorSlider.value);
      const pct = Math.round((v - 1.0) * 100);
      const sign = pct >= 0 ? "+" : "";
      dom.scaleErrorValue.textContent = `${v.toFixed(2)}× (${sign}${pct}%)`;
    };
    dom.scaleErrorSlider.addEventListener("input", updateScaleLabel);
    updateScaleLabel();

    dom.yawNoiseSlider.addEventListener("input", () => {
      dom.yawNoiseValue.textContent = `${Number(dom.yawNoiseSlider.value).toFixed(1)}°/s`;
    });

    dom.minTurnsSlider.addEventListener("input", () => {
      const n = Number(dom.minTurnsSlider.value);
      dom.minTurnsValue.textContent = `${n} turns`;
    });

    dom.runStressBtn.addEventListener("click", runStressTest);

    // Video upload dropzone
    dom.videoDropzone.addEventListener("click", () => dom.videoFileInput.click());
    dom.videoDropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        dom.videoFileInput.click();
      }
    });
    dom.videoFileInput.addEventListener("change", () => {
      if (dom.videoFileInput.files && dom.videoFileInput.files[0]) {
        handleSelectedVideoFile(dom.videoFileInput.files[0]);
      }
    });
    dom.videoDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dom.videoDropzone.classList.add("drag-over");
    });
    dom.videoDropzone.addEventListener("dragleave", () => {
      dom.videoDropzone.classList.remove("drag-over");
    });
    dom.videoDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dom.videoDropzone.classList.remove("drag-over");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleSelectedVideoFile(file);
    });

    dom.privacyBlurToggle.addEventListener("change", () => {
      dom.privacyToggleCard.classList.toggle("armed", dom.privacyBlurToggle.checked);
    });

    dom.locateVideoBtn.addEventListener("click", runVideoGeolocation);

    // Map layer toggles
    dom.toggleParticles.addEventListener("change", applyLayerVisibility);
    dom.togglePinpoint.addEventListener("change", () => {
      applyLayerVisibility();
      if (appState.currentResult) updateFrameAtTime(appState.playbackTimeSec, true);
    });
    dom.toggleAltRoutes.addEventListener("change", applyLayerVisibility);
    dom.toggleGroundTruth.addEventListener("change", () => {
      renderSelectedAndAltRoutes();
      applyLayerVisibility();
    });

    // Candidates drawer collapse toggle
    dom.candidatesDrawerHeader.addEventListener("click", () => {
      dom.candidatesDrawer.classList.toggle("collapsed");
    });

    // Playback bar controls
    dom.playPauseBtn.addEventListener("click", togglePlayback);

    dom.timelineScrubber.addEventListener("input", () => {
      if (!appState.currentResult) return;
      const frac = Number(dom.timelineScrubber.value) / 1000;
      seekToTime(frac * appState.durationSec);
    });

    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const spd = Number(btn.dataset.speed) || 1;
        appState.playbackSpeed = spd;
        document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (appState.hasSyncedVideo) {
          dom.syncedVideo.playbackRate = spd;
        }
      });
    });

    // Keep synced <video> click / ended aligned
    dom.syncedVideo.addEventListener("click", togglePlayback);
    dom.syncedVideo.addEventListener("ended", () => {
      if (appState.isPlaying) {
        appState.playbackTimeSec = appState.durationSec;
        updateFrameAtTime(appState.durationSec, true);
        stopPlayback();
      }
    });

    // Spacebar toggles playback when not typing in an input
    window.addEventListener("keydown", (e) => {
      if (e.code !== "Space" || !appState.currentResult) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
      e.preventDefault();
      togglePlayback();
    });

    // Redraw high-DPI ghost canvas cleanly on window resize
    window.addEventListener("resize", () => {
      if (appState.currentResult) {
        const m = appState.currentResult.motion_summary || {};
        drawGhostCanvas(m.ghost_points || [], appState.playbackTimeSec, m.detected_turns || []);
      } else {
        drawGhostCanvas([], 0, []);
      }
    });
  }

  // --------------------------------------------------------------------------
  // Boot
  // --------------------------------------------------------------------------
  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    initMap();
    drawGhostCanvas([], 0, []);
    bootstrapStatus();
  });
})();
