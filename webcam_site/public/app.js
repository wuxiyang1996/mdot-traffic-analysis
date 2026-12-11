"use strict";

const byId = id => document.getElementById(id);
const pages = ["workspace", "pilot", "sources"];
const pageLinks = [...document.querySelectorAll("[data-page]")];
const archiveById = new Map(cameras.map(camera => [camera.cameraId, camera]));
let catalog = [], filtered = [], selectedId = cameras[0].cameraId;
let filterMode = "region", visibleRows = 40, map, clusters;
let backendStatus = null;
const markers = new Map();
const cameraSVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6" width="12" height="12" rx="2"/><path d="m15 10 6-3v10l-6-3"/></svg>';

function duration(seconds) {
  return Math.floor(seconds / 60) + "m " + String(seconds % 60).padStart(2, "0") + "s";
}
function markerIcon(camera, selected = false) {
  return L.divIcon({className: "camera-pin" + (archiveById.has(camera.id) ? " study-pin" : "") + (selected ? " selected-pin" : ""),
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
  if (previous && markers.has(previous.id)) markers.get(previous.id).setIcon(markerIcon(previous));
  selectedId = camera?.id || "";
  const archive = camera && archiveById.get(camera.id);
  byId("cam-role").hidden = !camera;
  if (camera) byId("cam-role").textContent = camera.kind === "freeway" ? "Freeway" : "Intersection";
  byId("cam-name").textContent = camera?.name || "No matching cameras";
  byId("cam-meta").textContent = camera ? camera.route + " · " + camera.regions.join(" / ") : "Try another road or clear the filters.";
  byId("cam-coords").textContent = camera ? camera.latitude.toFixed(5) + "° N · " + Math.abs(camera.longitude).toFixed(5) + "° W" : "";
  byId("cam-status").textContent = camera ? (archive ? "Archive · Dec 3, 2026 · " + archive.clips + " clips · " + duration(archive.seconds) : "Video preview pending") : "";
  const img = byId("cam-image");
  img.hidden = !archive;
  byId("cam-placeholder").hidden = !!archive;
  if (archive) {
    img.src = archive.image;
    img.alt = "Archived footage from December 3, 2026 at " + archive.name;
  } else img.removeAttribute("src");
  const action = byId("cam-action");
  action.hidden = !camera;
  if (camera) action.href = camera.url;
  const archiveAction = byId("cam-archive");
  archiveAction.hidden = !archive;
  if (archive) {
    archiveAction.href = archive.role === "pilot" ? "#pilot" : archive.sampleUrl;
    archiveAction.textContent = archive.role === "pilot" ? "View pilot footage" : "Open recorded clip";
    archiveAction.target = archive.role === "pilot" ? "_self" : "_blank";
    archiveAction.rel = "noopener noreferrer";
  }
  byId("mobile-camera").value = selectedId;
  for (const button of byId("camera-list").querySelectorAll("[data-camera]")) {
    button.setAttribute("aria-pressed", String(button.dataset.camera === selectedId));
  }
  const marker = markers.get(selectedId);
  if (marker) {
    marker.setIcon(markerIcon(camera, true));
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
  const archive = archiveById.get(camera.id);
  let preview;
  if (archive) {
    preview = document.createElement("img");
    preview.alt = ""; preview.src = archive.image; preview.loading = "lazy";
  } else {
    preview = document.createElement("span"); preview.className = "list-camera-icon";
    preview.innerHTML = cameraSVG;
  }
  const label = document.createElement("span");
  const name = document.createElement("strong"); name.textContent = camera.name;
  const note = document.createElement("small");
  note.textContent = camera.route + " · " + (camera.kind === "freeway" ? "Freeway" : "Intersection");
  label.append(name, note); button.append(preview, label);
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
  const archiveOnly = byId("archive-only").checked;
  filtered = catalog.filter(camera => (!archiveOnly || archiveById.has(camera.id)) &&
    (value === "all" || (filterMode === "region" ? camera.regions.includes(value) : camera.route === value)) &&
    (!query || (camera.name + " " + camera.route + " " + camera.regions.join(" ")).toLowerCase().includes(query)));
  visibleRows = 40;
  byId("clear-filters").hidden = !query && value === "all" && !archiveOnly;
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
      const marker = L.marker([camera.latitude, camera.longitude], {icon: markerIcon(camera), keyboard: false, title: camera.name}).bindTooltip(label);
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
  if (page !== "pilot") byId("pilot-video").pause();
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
    byId("archive-count").textContent = catalog.filter(camera => archiveById.has(camera.id)).length;
    const date = new Date(snapshot.fetchedAt);
    byId("catalog-date").textContent = date.toLocaleDateString("en-US", {month: "short", day: "numeric", year: "numeric", timeZone: "America/New_York"});
    byId("catalog-date").dateTime = snapshot.fetchedAt;
    setFilterMode(filterMode);
  } catch (error) {
    byId("catalog-date").textContent = "Unavailable";
    byId("directory-message").hidden = false;
    byId("directory-message").textContent = "The directory could not load. Reload the page to try again, or open the official CHART directory.";
    byId("cam-name").textContent = "Directory unavailable";
    byId("cam-action").hidden = false;
    byId("cam-action").textContent = "Open CHART directory";
    for (const id of ["camera-search", "camera-filter", "archive-only", "mobile-camera", "reset-map"]) byId(id).disabled = true;
    for (const button of document.querySelectorAll("[data-filter-mode]")) button.disabled = true;
  }
}
for (const button of document.querySelectorAll("[data-filter-mode]")) button.addEventListener("click", () => setFilterMode(button.dataset.filterMode));
let searchTimer;
byId("camera-search").addEventListener("input", () => {clearTimeout(searchTimer); searchTimer = setTimeout(applyFilters, 140);});
byId("camera-filter").addEventListener("change", applyFilters);
byId("archive-only").addEventListener("change", applyFilters);
byId("clear-filters").addEventListener("click", () => {
  byId("camera-search").value = ""; byId("camera-filter").value = "all"; byId("archive-only").checked = false; applyFilters();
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

function showAnalysisStatus() {
  const output = byId("cam-analysis");
  output.hidden = true;
  if (!backendStatus) return;
  const job = backendStatus.job;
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

async function refreshAnalysisStatus() {
  if (document.hidden) {setTimeout(refreshAnalysisStatus, 30000); return;}
  try {
    const response = await fetch("api/status", {cache: "no-store"});
    if (!response.ok) throw new Error("Status unavailable");
    backendStatus = await response.json();
    let label = "Ready for a pilot run";
    if (backendStatus.analysis_state === "running") label = backendStatus.job?.mode === "capture_probe" ? "Checking camera source" : "Processing pilot cameras";
    else if (backendStatus.missing.includes("yolo_endpoint")) label = "Waiting for vehicle detector";
    else if (backendStatus.missing.includes("yolo_key")) label = "Waiting for vehicle detector credentials";
    else if (backendStatus.missing.length) label = "Waiting for model service configuration";
    byId("analysis-status").textContent = "Live analysis · " + label;
    showAnalysisStatus();
  } catch (error) {
    byId("analysis-status").textContent = "Live analysis · Status unavailable";
  }
  setTimeout(refreshAnalysisStatus, backendStatus?.analysis_state === "running" ? 5000 : 30000);
}
refreshAnalysisStatus();
