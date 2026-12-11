# Maryland traffic observatory

Public site: https://test.sites.cerra.cloud/

This directory preserves the existing CERRA Maryland traffic study site and adds
a CHART camera directory, real camera coordinates, map clusters, region/route
filters, search, and selection shared between the map and camera list. The
December 3 archive, pilot video, counts, provisional speeds and methods pages
remain available. Only code, documentation and asset metadata are tracked in Git.

## Run locally

Python 3.12+, curl and the CPU dependencies in `requirements.txt` serve the site
and remote inference backend. No frontend build or local GPU model is required.
See [container operations](CONTAINER.md) for private configuration and model readiness.

```sh
pip install -r webcam_site/requirements.txt
python webcam_site/restore_assets.py
python webcam_site/refresh_catalog.py
DATA_DIR=.runtime/site-preview PORT=8080 python webcam_site/app.py
```

Open `http://localhost:8080`. `restore_assets.py` retrieves the previously hosted
images, font, video and CSVs into ignored paths, validating their original SHA-256
hashes from `assets-manifest.json`. It leaves matching files untouched. The
deployed site must remain reachable to bootstrap those existing assets.

`refresh_catalog.py` downloads the public CHART camera export, validates unique
camera IDs and Maryland-area coordinates, and atomically writes the ignored
`public/data/chart-cameras.json`. It records the actual retrieval time in UTC; the
UI displays the date in America/New_York. The snapshot is served locally and is
not refreshed on each browser request. Run the script and redeploy when updating
the directory. `--input` can normalize a previously downloaded CHART export.

## Data and UI boundaries

- The December 8, 2026 snapshot contained 554 cameras. This number can change.
- `public/cameras.js` contains the existing 13-camera study configuration. Its
  `cameraId` values join the directory by the exact CHART ID from the archive
  index, rather than guessing from coordinates. Thirteen study cameras and 100
  archived clips match the current directory.
- All four summary cards reflect the active filters. The separately labeled
  archived I-95 pilot card always refers to the December 3 study.
- Green pins represent directory cameras; amber pins indicate cameras with a
  study archive. These colors do not indicate live stream health.
- The selected card opens CHART's official viewer in another tab. Archive
  thumbnails are labeled with their recording date; other previews are explicit
  placeholders. No streaming proxy or browser access to GPU services is enabled.
- The frontend now reads container readiness and completed pilot-window counts.
  YOLO must be configured before analysis can start. Gemma is called through its
  remote endpoint; host GPU memory remains unavailable. Directory presence does
  not establish that a stream currently plays. No simulated results are shown.
- The server preserves HTTP byte ranges for the pilot MP4. The CPU container has
  public HTTP egress for CHART capture and the keyed model endpoints; it has no
  locally loaded GPU models.

## Map dependencies

Leaflet 1.9.4 and Leaflet.markercluster 1.5.3 are vendored under `public/vendor/`,
with their BSD-2-Clause and MIT license texts. Camera markers and clusters do not
need an API key. The browser loads the visible OpenStreetMap tile viewport and
uses its normal HTTP cache; no tile proxy, bulk download or prefetch exists.
OpenStreetMap attribution stays visible. Tile failures leave the camera list and
coordinates available and display a warning.

Cerra's page response currently sets `Referrer-Policy: no-referrer`. The tile
layer explicitly sets `referrerPolicy: "strict-origin-when-cross-origin"` on its
images so OSM receives the genuine site origin, as required by its usage policy.
This setting does not disclose page paths, query strings or credentials, and
does not change site visibility or Cerra's policy for other page resources.
When checking a deployment, inspect actual outgoing tile requests for
`Referer: https://test.sites.cerra.cloud/`; a successful response from one test
network alone does not establish compliance across clients.

For a larger public deployment, choose an appropriate tile provider or host your
own tiles under its usage terms; the current map is a preview. See the
[OSM tile usage policy](https://operations.osmfoundation.org/policies/tiles/).

## Deploy to the existing Cerra site

The site ID is `e113fb69-67ee-47df-9fc9-01543252c17e`. Preserve its existing
visibility and identity. Cerra now uses a Python 3.12 Dockerfile, health path
`/api/health` and `public-http` egress. This is Cerra hosting, not OpenAI Sites.
The [source assembler](prepare_source.py) includes the canonical CPU pipeline
modules; see [container deployment instructions](CONTAINER.md).

Use the site's source API with a site-scoped `read,deploy` credential:

1. Read `GET /api/v1/sites/{id}/source` at `https://sites.cerra.cloud`.
2. Compare local runtime/public files with the returned SHA-256 manifest.
3. PATCH the same path with `baseRevision`, `changes` entries containing `path`,
   `encoding: "utf8"` and `content`, and a descriptive `message`. Existing binary
   assets remain unchanged on the remote source. Handle revision conflicts by
   re-reading the source and reviewing concurrent changes.
4. POST `/api/v1/sites/{id}/source/builds` with the returned `revision` and a unique
   `idempotencyKey`. Poll `/source/builds/{jobId}` until a terminal state.
5. Verify the active deployment and public site, including the directory JSON,
   map, filters and preserved pilot video.

The generated camera JSON belongs in the Cerra source deployment but is ignored
by Git. Keep credentials in process memory, read via a hidden prompt and passed
to the transport over stdin. Never place a token in source, a shell command,
browser code, URLs, screenshots, logs or committed configuration. Deploy only
the runtime files and shared modules selected by `prepare_source.py`; local
credentials, access bundles and experiment data never belong in the source.

## Verification

Before deployment, check JavaScript/Python syntax, then exercise the actual site
in a browser at desktop and mobile widths. Confirm directory counts, marker
counts, region/route/search filters, study-only filtering, empty results, marker
selection, official viewer links, archive navigation, and MP4 range responses.
Also check the directory-unavailable and tile-unavailable states. No GPU or
live-stream performance claim is implied by these frontend checks.

Validated on December 8, 2026 at desktop (1512 × 1000) and mobile (390 × 844)
sizes. The deployed UI returned 554 directory cameras, 13 study cameras and 100
archived clips, with no JavaScript or HTTP errors during the live smoke check.
Live application, HTML and catalog hashes matched the local deployment inputs;
the pilot MP4 returned a correct 1,024-byte HTTP 206 range response. Region,
route, search, study-only, empty-result, marker/list selection, pagination,
navigation and unavailable-data states were exercised locally.

Follow-up map fix: verified that outgoing tile requests send the site origin
under Cerra's unchanged `no-referrer` page policy. The page and all observed tile
responses returned HTTP 200; all 554 camera locations loaded without JS errors.

The December 8 map fix used deployment `725da537-75f1-453a-86f8-063a4586c67d`.
The later CPU container deployment and verification are documented in
[CONTAINER.md](CONTAINER.md).
