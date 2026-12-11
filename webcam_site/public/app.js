"use strict";

const byId = id => document.getElementById(id);
const pages = ["workspace", "pilot", "archive", "sources"];
const pilotCards = new Map();
const pageLinks = [...document.querySelectorAll("[data-page]")];
let catalog = [], filtered = [], selectedId = "";
let filterMode = "region", visibleRows = 40, map, clusters;
let backendStatus = null;
let statusUnavailable = false, statusTimer, statusPending = false;
let continuingJob = null, continuationErrorJob = null;
const markers = new Map();
const directorySnapshots = new Map();
let directorySnapshotTimer;
const snapshotTime = new Intl.DateTimeFormat("en-US", {timeZone: "America/New_York",
  hour: "numeric", minute: "2-digit", second: "2-digit", timeZoneName: "short"});
const receiptDateTime = new Intl.DateTimeFormat("en-US", {timeZone: "America/New_York",
  month: "short", day: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit", timeZoneName: "short"});
const cameraSVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 10 6-3v10l-6-3"/></svg>';

function duration(seconds) {
  return Math.floor(seconds / 60) + "m " + String(seconds % 60).padStart(2, "0") + "s";
}
function markerIcon(selected = false) {
  return L.divIcon({className: "camera-pin" + (selected ? " selected-pin" : ""),
    html: '<span></span>', iconSize: [16, 16], iconAnchor: [8, 8]});
}
function fitCameras() {
  if (!map) return;
  if (filtered.length) map.fitBounds(filtered.map(camera => [camera.latitude, camera.longitude]), {padding: [44, 54], maxZoom: 13});
  else map.setView([39.05, -77.1], 7);
}
function initializeMap() {
  if (!window.L || !L.markerClusterGroup) {
    byId("map-warning").hidden = false;
    byId("map-warning").textContent = "Map unavailable. Camera locations remain available in the directory.";
    byId("reset-map").disabled = true;
    return;
  }
  map = L.map("camera-map", {zoomControl: false, scrollWheelZoom: false, minZoom: 5, maxZoom: 18}).setView([39.05, -77.1], 7);
  L.control.zoom({position: "bottomright"}).addTo(map);
  map.attributionControl.setPrefix(false);
  const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    // Cerra sets no-referrer on the page; OSM requires the genuine site origin.
    // Scope this to tile images and avoid disclosing page paths or query strings.
    referrerPolicy: "strict-origin-when-cross-origin",
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
  }).addTo(map);
  let tileFailed = false;
  tiles.on("tileerror", () => {
    tileFailed = true;
    byId("map-warning").textContent = "Some map tiles could not load. Camera coordinates and the directory are still available.";
    byId("map-warning").hidden = false;
  });
  tiles.on("loading", () => {tileFailed = false;});
  tiles.on("load", () => {if (!tileFailed) byId("map-warning").hidden = true;});
  clusters = L.markerClusterGroup({maxClusterRadius: 34, showCoverageOnHover: false, animate: false,
    iconCreateFunction: cluster => L.divIcon({className: "camera-cluster", html: '<span>' + cluster.getChildCount() + '</span>', iconSize: [38, 38]})
  }).addTo(map);
}
function showCamera(camera, focusMap = false) {
  const previous = catalog.find(item => item.id === selectedId);
  if (previous && markers.has(previous.id)) markers.get(previous.id).setIcon(markerIcon());
  selectedId = camera?.id || "";
  byId("cam-role").hidden = !camera;
  if (camera) byId("cam-role").textContent = camera.kind === "freeway" ? "Freeway" : "Intersection";
  byId("cam-name").textContent = camera?.name || "No matching cameras";
  byId("cam-meta").textContent = camera ? camera.route + " · " + camera.regions.join(" / ") : "Try another road or clear the filters.";
  byId("cam-coords").textContent = camera ? camera.latitude.toFixed(5) + "° N · " + Math.abs(camera.longitude).toFixed(5) + "° W" : "";
  byId("selected-snapshot").dataset.snapshotCamera = selectedId;
  byId("mobile-camera-choice").dataset.snapshotCamera = selectedId;
  byId("mobile-camera").value = selectedId;
  for (const button of byId("camera-list").querySelectorAll("[data-camera]")) {
    button.setAttribute("aria-pressed", String(button.dataset.camera === selectedId));
  }
  const marker = markers.get(selectedId);
  if (marker) {
    marker.setIcon(markerIcon(true));
    marker.setZIndexOffset(1000);
    if (focusMap) clusters.zoomToShowLayer(marker, () => {marker.openTooltip();});
  }
  showAnalysisStatus();
}
function cameraButton(camera) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "camera-option";
  button.dataset.camera = camera.id;
  button.setAttribute("aria-pressed", String(camera.id === selectedId));
  button.dataset.snapshotCamera = camera.id;
  const preview = document.createElement("img");
  preview.alt = "";
  preview.hidden = true;
  preview.dataset.snapshotImage = "";
  const placeholder = document.createElement("span");
  placeholder.className = "list-camera-icon";
  placeholder.dataset.snapshotPlaceholder = "";
  placeholder.innerHTML = cameraSVG;
  const label = document.createElement("span");
  const name = document.createElement("strong"); name.textContent = camera.name;
  const note = document.createElement("small");
  note.textContent = camera.route + " · " + (camera.kind === "freeway" ? "Freeway" : "Intersection");
  const caption = document.createElement("small");
  caption.dataset.snapshotCaption = "";
  label.append(name, note, caption);
  button.append(placeholder, preview, label);
  button.addEventListener("click", () => showCamera(camera, true));
  return button;
}
function renderList() {
  const list = byId("camera-list");
  list.replaceChildren(...filtered.slice(0, visibleRows).map(cameraButton));
  if (filtered.length > visibleRows) {
    const more = document.createElement("button"); more.type = "button"; more.className = "load-more";
    more.textContent = "Show more cameras (" + (filtered.length - visibleRows) + " remaining)";
    more.addEventListener("click", () => {
      const firstNew = visibleRows;
      const scroll = list.scrollTop;
      visibleRows += 40; renderList();
      list.querySelectorAll("[data-camera]")[firstNew]?.focus({preventScroll: true});
      list.scrollTop = scroll;
    });
    list.append(more);
  }
}
function setFilterMode(mode) {
  filterMode = mode;
  for (const button of document.querySelectorAll("[data-filter-mode]")) {
    button.setAttribute("aria-pressed", String(button.dataset.filterMode === mode));
  }
  byId("filter-label").textContent = mode === "region" ? "Region" : "Route";
  const values = [...new Set(catalog.flatMap(camera => mode === "region" ? camera.regions : [camera.route]))].sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
  byId("camera-filter").replaceChildren(new Option(mode === "region" ? "All regions" : "All routes", "all"), ...values.map(value => new Option(value, value)));
  applyFilters();
}
function applyFilters() {
  const query = byId("camera-search").value.toLowerCase().trim();
  const value = byId("camera-filter").value;
  filtered = catalog.filter(camera =>
    (value === "all" || (filterMode === "region" ? camera.regions.includes(value) : camera.route === value)) &&
    (!query || (camera.name + " " + camera.route + " " + camera.regions.join(" ")).toLowerCase().includes(query)));
  visibleRows = 40;
  byId("clear-filters").hidden = !query && value === "all";
  byId("directory-count").textContent = filtered.length;
  byId("n-cameras").textContent = filtered.length;
  byId("n-regions").textContent = new Set(filtered.flatMap(camera => camera.regions)).size;
  byId("n-freeways").textContent = filtered.filter(camera => camera.kind === "freeway").length;
  byId("n-intersections").textContent = filtered.filter(camera => camera.kind === "intersection").length;
  byId("directory-message").textContent = filtered.length ? "" : (catalog.length ? "No cameras match these filters." : "No pilot cameras are enabled.");
  byId("directory-message").hidden = !!filtered.length;
  byId("mobile-camera").replaceChildren(...filtered.map(camera => new Option(camera.name, camera.id)));
  byId("mobile-camera").disabled = !filtered.length;
  renderList();
  byId("camera-list").scrollTop = 0;
  if (clusters) {
    clusters.clearLayers(); markers.clear();
    for (const camera of filtered) {
      const label = document.createElement("span"); label.textContent = camera.name;
      const marker = L.marker([camera.latitude, camera.longitude], {icon: markerIcon(), keyboard: false, title: camera.name}).bindTooltip(label);
      marker.on("click", () => {
        const index = filtered.findIndex(item => item.id === camera.id);
        if (index >= visibleRows) {visibleRows = index + 1; renderList();}
        showCamera(camera);
        const selected = byId("camera-list").querySelector('[data-camera="' + camera.id + '"]');
        if (selected && getComputedStyle(byId("camera-list")).display !== "none") byId("camera-list").scrollTop = selected.offsetTop - byId("camera-list").offsetTop;
      });
      markers.set(camera.id, marker);
    }
    clusters.addLayers([...markers.values()]);
  }
  showCamera(filtered.find(camera => camera.id === selectedId) || filtered[0]);
  fitCameras();
}
function showPage() {
  const requested = window.location.hash.slice(1);
  const page = pages.includes(requested) ? requested : "workspace";
  for (const name of pages) byId(name + "-view").hidden = page !== name;
  for (const link of pageLinks) {
    if (link.dataset.page === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const controlPage = page === "pilot" ? "pilot" : "workspace";
  byId(controlPage + "-round").append(byId("round-controls"));
  byId(controlPage + "-summary").append(byId("analysis-summary"));
  if (page !== "archive") byId("pilot-video").pause();
  showAnalysisStatus();
  if (page === "workspace" && map) requestAnimationFrame(() => {map.invalidateSize();});
  document.title = pageLinks.find(link => link.dataset.page === page).textContent + " · Maryland Traffic Observatory · CERRA";
}
async function loadCatalog() {
  try {
    const response = await fetch("data/chart-cameras.json", {cache: "no-store"});
    if (!response.ok) throw new Error("Directory unavailable");
    const snapshot = await response.json();
    if (!Array.isArray(snapshot.cameras) || !snapshot.cameras.every(camera => ["freeway", "intersection"].includes(camera.kind))) throw new Error("Invalid pilot catalog");
    catalog = snapshot.cameras;
    const date = new Date(snapshot.fetchedAt);
    byId("catalog-date").textContent = date.toLocaleDateString("en-US", {month: "short", day: "numeric", year: "numeric", timeZone: "America/New_York"});
    byId("catalog-date").dateTime = snapshot.fetchedAt;
    setFilterMode(filterMode);
  } catch (error) {
    byId("catalog-date").textContent = "Unavailable";
    byId("directory-message").hidden = false;
    byId("directory-message").textContent = "The directory could not load. Reload the page to try again.";
    byId("cam-name").textContent = "Directory unavailable";
    for (const id of ["camera-search", "camera-filter", "mobile-camera", "reset-map"]) byId(id).disabled = true;
    for (const button of document.querySelectorAll("[data-filter-mode]")) button.disabled = true;
  }
}
for (const button of document.querySelectorAll("[data-filter-mode]")) button.addEventListener("click", () => setFilterMode(button.dataset.filterMode));
let searchTimer;
byId("camera-search").addEventListener("input", () => {clearTimeout(searchTimer); searchTimer = setTimeout(applyFilters, 140);});
byId("camera-filter").addEventListener("change", applyFilters);
byId("clear-filters").addEventListener("click", () => {
  byId("camera-search").value = ""; byId("camera-filter").value = "all"; applyFilters();
});
byId("mobile-camera").addEventListener("change", event => showCamera(catalog.find(camera => camera.id === event.target.value), true));
byId("reset-map").addEventListener("click", fitCameras);
window.addEventListener("hashchange", () => {
  showPage();
  if (pages.includes(window.location.hash.slice(1))) {window.scrollTo(0, 0); byId("main").focus({preventScroll: true});}
});
showPage();
initializeMap();
loadCatalog();

function secondsSince(timestamp) {
  const time = Date.parse(timestamp);
  return Number.isFinite(time) ? Math.max(0, Math.floor((Date.now() - time) / 1000)) : null;
}

function ageText(seconds) {
  if (seconds < 60) return seconds + "s ago";
  if (seconds < 3600) return Math.floor(seconds / 60) + "m ago";
  if (seconds < 86400) return Math.floor(seconds / 3600) + "h ago";
  return Math.floor(seconds / 86400) + "d ago";
}

function displayDirectorySnapshot(target, entry) {
  const image = target.querySelector("[data-snapshot-image]");
  const ready = entry?.url && performance.now() < entry.expires;
  if (ready) {
    if (image.getAttribute("src") !== entry.url) image.src = entry.url;
    image.dataset.source = entry.source;
    image.dataset.receivedAt = entry.receivedAt;
    image.title = entry.caption;
  } else {
    image.removeAttribute("src");
    image.removeAttribute("title");
    delete image.dataset.source;
    delete image.dataset.receivedAt;
  }
  image.hidden = !ready;
  target.querySelector("[data-snapshot-placeholder]").hidden = Boolean(ready);
  const caption = target.querySelector("[data-snapshot-caption]");
  if (ready) caption.textContent = entry.caption;
  else if (!target.dataset.snapshotCamera) caption.textContent = "";
  else if (Number.isFinite(entry?.lastReceipt)) caption.textContent = "Live snapshot unavailable · Last received " + receiptDateTime.format(entry.lastReceipt);
  else caption.textContent = entry?.unavailable ? "Live snapshot unavailable" : "Waiting for live snapshot";
}

async function fetchDirectorySnapshot(entry) {
  entry.loading = true;
  let retrySeconds = 5;
  try {
    const query = entry.url ? "?since=" + encodeURIComponent(entry.receivedAt) : "";
    const response = await fetch(entry.source + query, {cache: "no-store", signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw new Error("Snapshot unavailable");
    const snapshot = await response.json();
    retrySeconds = Number(snapshot.retry_after_s) || 5;
    const timestamp = Date.parse(snapshot.received_at);
    if (Number.isFinite(timestamp)) entry.lastReceipt = timestamp;
    if (snapshot.status === "ready") {
      if (!Number.isFinite(timestamp) || !Number.isFinite(snapshot.age_s) || snapshot.age_s >= 45) {
        throw new Error("Expired snapshot");
      }
      if (snapshot.image_base64) entry.url = "data:image/jpeg;base64," + snapshot.image_base64;
      else if (!entry.url || entry.receivedAt !== snapshot.received_at) throw new Error("Missing image");
      entry.receivedAt = snapshot.received_at;
      entry.caption = "Live snapshot · Received " + snapshotTime.format(timestamp);
      entry.expires = performance.now() + (45 - snapshot.age_s) * 1000;
      entry.unavailable = false;
    } else {
      entry.unavailable = snapshot.status !== "loading";
      entry.url = null;
    }
  } catch {
    entry.unavailable = true;
    entry.url = null;
  } finally {
    entry.loading = false;
    entry.next = performance.now() + 1000 * Math.max(1, Math.min(20, retrySeconds));
    refreshDirectorySnapshots();
  }
}

function refreshDirectorySnapshots() {
  clearTimeout(directorySnapshotTimer);
  if (document.hidden || byId("workspace-view").hidden) return;
  let nextCheck = Infinity;
  for (const target of document.querySelectorAll("[data-snapshot-camera]")) {
    if (!target.getClientRects().length) continue;
    const id = target.dataset.snapshotCamera;
    const camera = backendStatus?.pilot_cameras?.find(pilot => pilot.id === id && pilot.enabled);
    if (!camera) {
      displayDirectorySnapshot(target, null);
      continue;
    }
    if (!directorySnapshots.has(id)) directorySnapshots.set(id, {
      source: "api/camera-snapshot/" + encodeURIComponent(camera.key), next: 0
    });
    const entry = directorySnapshots.get(id);
    displayDirectorySnapshot(target, entry);
    const now = performance.now();
    if (!entry.loading && now >= entry.next) fetchDirectorySnapshot(entry);
    if (!entry.loading) nextCheck = Math.min(nextCheck, entry.next);
    if (entry.url && entry.expires > now) nextCheck = Math.min(nextCheck, entry.expires);
  }
  if (Number.isFinite(nextCheck)) {
    directorySnapshotTimer = setTimeout(refreshDirectorySnapshots, Math.max(50, nextCheck - performance.now()));
  }
}

function showLivePreview(job, key, camera, preview = byId("live-preview"), name = byId("cam-name").textContent) {
  const image = preview.querySelector("img");
  const caption = preview.querySelector("figcaption");
  const version = camera?.preview_updated_at;
  const url = job && version ? "api/live-preview/" + encodeURIComponent(job.id) + "/" + encodeURIComponent(key) + ".jpg?v=" + encodeURIComponent(version) : "";
  if (!url) {
    preview.hidden = true;
    image.hidden = true;
    image.onload = image.onerror = null;
    image.removeAttribute("src");
    return;
  }
  if (image.getAttribute("src") === url) return;
  image.hidden = true;
  preview.hidden = true;
  image.onload = () => {
    if (image.getAttribute("src") !== url) return;
    image.alt = "Last analyzed video frame from " + name;
    const time = new Date(version).toLocaleTimeString("en-US", {timeZone: "America/New_York", timeZoneName: "short"});
    caption.textContent = "Last analyzed frame · Published " + time;
    image.hidden = preview.hidden = false;
  };
  image.onerror = () => {
    if (image.getAttribute("src") !== url) return;
    caption.textContent = "Analyzed frame unavailable";
    preview.hidden = false;
    image.removeAttribute("src");
  };
  image.src = url;
}

function finalCoverageIssue(camera) {
  if (camera?.source_status === "stalled") return "Feed stalled at round end";
  if (camera?.source_status === "reconnecting") return "Feed reconnecting at round end";
  if (camera?.last_error && (camera.last_error === camera.last_failure || camera.last_error.startsWith("YOLO"))) return "Segment processing failed at round end";
  return "";
}

function showLiveMetrics(job, camera, key, kind, prefix = "") {
  const field = id => byId(prefix + id);
  const hasCount = Number.isInteger(camera?.count);
  const isolatedFrames = !hasCount && camera?.sampled_frames > 0 && camera.observed_seconds === 0;
  const age = secondsSince(camera?.updated_at);
  const sourceAge = secondsSince(camera?.received_at);
  const terminal = {completed: "Monitoring finished", failed: "Monitoring failed", cancelled: "Monitoring stopped", interrupted: "Monitoring interrupted"};
  let state = terminal[job.state] || "Monitoring";
  const finalIssue = job.state === "completed" ? finalCoverageIssue(camera) : "";
  if (finalIssue) state = finalIssue;
  if (job.state === "running") {
    if (statusUnavailable) state = "Status unavailable";
    else if (camera?.source_status === "reconnecting") state = "Source reconnecting";
    else if (camera?.source_status === "stalled") state = "Source stalled";
    else if (isolatedFrames) state = "Awaiting continuous footage";
    else if (!hasCount) state = "Awaiting analyzed video";
    else if (age === null || sourceAge === null || age >= 60 || sourceAge >= 60) state = "Delayed results";
  }
  field("live-state").textContent = state;
  field("live-state").dataset.fresh = String(state === "Monitoring");
  field("live-count").textContent = hasCount ? camera.count.toLocaleString("en-US") : "—";
  const intersection = kind === "intersection";
  const noun = intersection ? (camera?.count === 1 ? "entry" : "entries") : (camera?.count === 1 ? "crossing" : "crossings");
  const session = job.live_session;
  field("live-title").textContent = session ? "Stream metrics · Round " + session.round : "Stream metrics";
  field("live-noun").textContent = "observed " + noun + (session ? " this round" : "");
  const sessionCount = field("live-session-count");
  sessionCount.hidden = !(session?.round > 1);
  if (!sessionCount.hidden) {
    const prior = session.prior_counts?.[key];
    const hasPrior = Number.isInteger(prior);
    const total = (hasPrior ? prior : 0) + (hasCount ? camera.count : 0);
    const label = intersection ? (total === 1 ? "entry" : "entries") : (total === 1 ? "crossing" : "crossings");
    sessionCount.textContent = hasPrior || hasCount
      ? "Session total · " + total.toLocaleString("en-US") + " observed " + label
      : "Session total · Awaiting observations";
  }
  const segments = camera?.completed_segments ?? 0;
  const coverage = camera?.observed_seconds;
  const elapsed = job.result?.elapsed_seconds;
  const span = Number.isFinite(elapsed) ? " over " + duration(Math.floor(elapsed)) + " of monitoring" : "";
  field("live-coverage").textContent = hasCount && Number.isFinite(coverage)
    ? coverage.toFixed(1) + " s of video analyzed" + span + " · " + segments + (segments === 1 ? " segment" : " segments")
    : job.state === "running" ? "No video analyzed yet" : "No validated footage in this round";
  if (isolatedFrames) {
    const n = camera.sampled_frames;
    field("live-coverage").textContent = n + (n === 1 ? " isolated frame analyzed" : " isolated frames analyzed") + " · 0 s of continuous footage. Counting needs consecutive frames.";
  }
  const gaps = camera?.gaps ?? 0;
  const skipped = camera?.skipped_segments ?? 0;
  field("live-gaps").textContent = gaps + (gaps === 1 ? " tracking gap" : " tracking gaps") + " · " + skipped + (skipped === 1 ? " segment skipped" : " segments skipped") + " · " + (camera?.rejected_segments ?? 0) + " rejected";
  const flow = field("live-flow"), types = field("live-types"), speed = field("live-speed");
  flow.hidden = types.hidden = speed.hidden = intersection || !hasCount;
  if (!flow.hidden) {
    flow.textContent = Number.isFinite(camera.flow_vehicles_per_minute) ? camera.flow_vehicles_per_minute.toFixed(1) + " crossings per observed minute" : "Flow unavailable";
    const classes = Object.entries(camera.vehicle_types || {}).filter(([, count]) => count > 0);
    types.textContent = classes.length ? "Vehicle types · " + classes.map(([label, count]) => count + " " + label.replaceAll("_", " ")).join(", ") : "No classified crossings";
    speed.textContent = camera.speed_sample_count > 0 && Number.isFinite(camera.mean_speed_mph)
      ? "Provisional mean speed · " + camera.mean_speed_mph.toFixed(1) + " mph (" + camera.speed_sample_count + (camera.speed_sample_count === 1 ? " sample)" : " samples)")
      : "Provisional speed · No qualifying tracks";
  }
  const timing = [];
  if (age !== null) timing.push((hasCount ? "Counts updated " : "Analysis updated ") + ageText(age));
  if (Number.isFinite(camera?.processing_delay_s)) timing.push(camera.processing_delay_s.toFixed(1) + (hasCount ? " s from HLS receipt to count" : " s from HLS receipt to result"));
  const source = [];
  if (camera?.last_error) source.push(camera.last_error);
  if (camera && (!hasCount || camera.last_error || finalIssue || state === "Delayed results")) {
    const received = Date.parse(camera.last_received_at);
    if (Number.isFinite(received)) source.push("Round’s last stream receipt · " + snapshotTime.format(received) + " (" + ageText(secondsSince(camera.last_received_at)) + ")");
    else source.push("No stream segment received in this round");
  }
  field("live-source").textContent = source.join(" · ");
  field("live-source").hidden = !source.length;
  field("live-timing").textContent = timing.join(" · ");
  field("live-timing").hidden = !timing.length;
}

function buildPilotCard(key) {
  const card = byId("pilot-card-template").content.firstElementChild.cloneNode(true);
  const metrics = byId("live-metrics").cloneNode(true);
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Additional metrics";
  details.append(summary);
  for (const id of ["live-gaps", "live-flow", "live-timing"]) {
    details.append(metrics.querySelector("#" + id));
  }
  metrics.append(details);
  const prefix = "pilot-" + key + "-";
  for (const node of [metrics, ...metrics.querySelectorAll("[id]")]) node.id = prefix + node.id;
  metrics.querySelector(".section-head h2").hidden = true;
  metrics.removeAttribute("aria-labelledby");
  metrics.className = "pilot-card-metrics";
  metrics.hidden = false;
  card.querySelector(".pilot-values").append(metrics);
  byId("pilot-cards").append(card);
  return card;
}

function showPilotResults() {
  const job = backendStatus?.job;
  const live = job?.mode === "live";
  const timestamp = live && (job.finished_at || job.started_at);
  const date = byId("pilot-datetime");
  date.hidden = !timestamp || !Number.isFinite(Date.parse(timestamp));
  if (!date.hidden) {
    const formatted = new Date(timestamp).toLocaleString("en-US", {timeZone: "America/New_York", timeZoneName: "short", year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});
    date.textContent = (job.finished_at ? "Round ended " : "Round started ") + formatted;
  }
  const cameras = (backendStatus?.pilot_cameras || []).filter(camera => camera.enabled);
  const message = byId("pilot-message");
  message.hidden = live && cameras.length > 0;
  if (!message.hidden) {
    if (statusUnavailable) message.textContent = "Camera results are unavailable. Retrying…";
    else if (!backendStatus) message.textContent = "Loading camera results…";
    else message.textContent = cameras.length ? "No live round to display." : "No pilot cameras enabled.";
  }
  for (const [key, card] of pilotCards) {
    if (!cameras.some(camera => camera.key === key)) {card.remove(); pilotCards.delete(key);}
  }
  for (const pilot of cameras) {
    if (!pilotCards.has(pilot.key)) pilotCards.set(pilot.key, buildPilotCard(pilot.key));
    const card = pilotCards.get(pilot.key);
    const directoryCamera = catalog.find(camera => camera.id === pilot.id);
    const name = directoryCamera?.name || pilot.key;
    card.querySelector(".pilot-name").textContent = name;
    card.querySelector(".pilot-kind").textContent = pilot.kind === "freeway" ? "Freeway" : "Intersection";
    const tracked = live && job.camera_keys.includes(pilot.key);
    const camera = tracked ? job.result?.cameras?.[pilot.key] : null;
    card.querySelector(".pilot-values").hidden = !tracked;
    const note = card.querySelector(".pilot-camera-note");
    note.hidden = tracked;
    if (!tracked) note.textContent = live ? "Outside this round" : "No live observation";
    showLivePreview(job, pilot.key, camera, card.querySelector("figure"), name);
    if (tracked) showLiveMetrics(job, camera, pilot.key, pilot.kind, "pilot-" + pilot.key + "-");
  }
}

function showAnalysisStatus() {
  if (!byId("pilot-view").hidden) {
    showPilotResults();
    return;
  }
  if (byId("workspace-view").hidden) return;
  refreshDirectorySnapshots();
  const output = byId("cam-analysis");
  output.hidden = true;
  const job = backendStatus?.job;
  const liveCamera = job?.mode === "live" && backendStatus.pilot_cameras?.find(camera => camera.id === selectedId && job.camera_keys.includes(camera.key));
  byId("live-metrics").hidden = !liveCamera;
  byId("camera-selection").classList.toggle("monitoring", !!liveCamera);
  if (liveCamera) {
    const camera = job.result?.cameras?.[liveCamera.key];
    showLiveMetrics(job, camera, liveCamera.key, liveCamera.kind);
    showLivePreview(job, liveCamera.key, camera);
    return;
  }
  showLivePreview(null);
  if (!job || job.mode !== "analysis") return;
  const result = Object.values(job.result?.cameras || {}).find(camera => camera.camera_id === selectedId);
  if (!result) return;
  output.hidden = false;
  if (job.state !== "completed") {
    output.textContent = job.state === "running" ? "Analysis in progress. Completed counts will appear here." : "Last analysis run was incomplete; counts are withheld.";
    return;
  }
  const recorded = new Date(job.finished_at).toLocaleString("en-US", {timeZone: "America/New_York", month: "short", day: "numeric", hour: "numeric", minute: "2-digit"});
  if (!Number.isInteger(result.count)) {
    output.textContent = "No sampled frames in this window.";
    return;
  }
  const intersection = result.kind === "intersection";
  const noun = intersection ? (result.count === 1 ? "entry" : "entries") : (result.count === 1 ? "crossing" : "crossings");
  output.textContent = `Processed window · ${recorded} ET · ${result.observed_seconds.toFixed(1)}s · ${result.count} ${noun}`;
  if (intersection || !result.count) return;
  const classes = Object.entries(result.vehicle_types || {}).map(([label, count]) => `${label.replaceAll("_", " ")} (${count})`);
  if (classes.length) output.append(document.createElement("br"), classes.join(", "));
  const speeds = (result.speeds_mph || []).filter(Number.isFinite);
  if (speeds.length) {
    const mean = speeds.reduce((sum, speed) => sum + speed, 0) / speeds.length;
    output.append(document.createElement("br"), `Provisional mean speed ${mean.toFixed(1)} mph (${speeds.length} of ${result.count} crossings)`);
  } else {
    output.append(document.createElement("br"), "Speed estimate unavailable for this window.");
  }
}

function showRoundControls() {
  const job = backendStatus?.job;
  const round = job?.mode === "live" && job.requested_seconds === 120 && job.live_session?.round;
  byId("round-controls").hidden = !round;
  if (!round) return;
  const states = {running: "2 minutes of monitoring", completed: "Complete · Monitoring paused", cancelled: "Stopped", failed: "Failed", interrupted: "Interrupted"};
  if (job.state === "completed" && Object.values(job.result?.cameras || {}).some(finalCoverageIssue)) {
    states.completed = "Complete · Partial coverage · Monitoring paused";
  }
  byId("round-label").textContent = "Round " + round + " · " + (states[job.state] || "Checking status");
  const error = byId("round-error");
  error.textContent = job.state === "failed" ? job.error || "This round failed." : "";
  error.hidden = !error.textContent;
  const button = byId("continue-live");
  const action = backendStatus.live_round_action;
  button.hidden = !["continue", "retry"].includes(action);
  button.textContent = action === "retry" ? "Retry for 2 minutes" : "Continue for 2 minutes";
  button.disabled = button.hidden || statusUnavailable || continuingJob === job.id;
  const feedback = byId("continue-feedback");
  let message = "";
  if (statusUnavailable) message = "Waiting for monitoring status.";
  else if (continuingJob === job.id) message = action === "retry" ? "Retrying this round…" : "Starting the next round…";
  else if (continuationErrorJob === job.id) message = "Could not confirm the request. Try again.";
  feedback.textContent = message;
  feedback.hidden = !message;
}

byId("continue-live").addEventListener("click", async () => {
  const job = backendStatus?.job;
  if (statusUnavailable || job?.mode !== "live" || !["continue", "retry"].includes(backendStatus.live_round_action) ||
      job.requested_seconds !== 120 || !job.live_session?.round || continuingJob === job.id) return;
  continuingJob = job.id;
  continuationErrorJob = null;
  showRoundControls();
  try {
    const response = await fetch("api/live/continue", {
      method: "POST", credentials: "omit", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({job_id: job.id}), signal: AbortSignal.timeout(10000)
    });
    if (!response.ok) throw new Error("Continuation unavailable");
  } catch (error) {
    continuingJob = null;
    continuationErrorJob = job.id;
  }
  showRoundControls();
  await refreshAnalysisStatus();
});

async function refreshAnalysisStatus() {
  clearTimeout(statusTimer);
  if (document.hidden || statusPending) return;
  statusPending = true;
  try {
    const response = await fetch("api/status", {cache: "no-store", signal: AbortSignal.timeout(8000)});
    if (!response.ok) throw new Error("Status unavailable");
    backendStatus = await response.json();
    statusUnavailable = false;
    const job = backendStatus.job;
    let label = "Ready for a pilot run";
    if (job?.mode === "live") {
      const states = {running: "Monitoring pilot streams", completed: "Monitoring finished", cancelled: "Monitoring stopped", interrupted: "Monitoring interrupted", failed: "Monitoring failed"};
      label = states[job.state] || "Checking monitoring status";
    }
    else if (backendStatus.analysis_state === "running") label = job?.mode === "capture_probe" ? "Checking camera source" : "Processing pilot cameras";
    else if (backendStatus.missing.includes("yolo_endpoint")) label = "Waiting for vehicle detector";
    else if (backendStatus.missing.includes("yolo_key")) label = "Waiting for vehicle detector credentials";
    else if (backendStatus.missing.length) label = "Waiting for model service configuration";
    byId("analysis-status").textContent = "Live analysis · " + label;
    byId("analysis-throughput").textContent = job?.mode === "live" && Number.isFinite(job.result?.frames_per_minute)
      ? " · " + job.result.frames + " frames processed · " + job.result.frames_per_minute.toFixed(1) + " frames/min across streams" : "";
  } catch (error) {
    statusUnavailable = true;
    byId("analysis-status").textContent = "Live analysis · Status unavailable";
    byId("analysis-throughput").textContent = "";
  } finally {
    statusPending = false;
    showRoundControls();
    showAnalysisStatus();
    if (!document.hidden) statusTimer = setTimeout(refreshAnalysisStatus, backendStatus?.job?.state === "running" ? 2000 : 5000);
  }
}
document.addEventListener("visibilitychange", refreshDirectorySnapshots);
document.addEventListener("visibilitychange", refreshAnalysisStatus);
refreshAnalysisStatus();
