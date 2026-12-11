# Cerra CPU container and remote model services

The app at https://test.sites.cerra.cloud/ keeps the camera map and study archive,
and adds a CPU backend for bounded pilot processing. GPU detection and Gemma
inference are separate host services; this image installs no model weights,
Torch, Ultralytics or CUDA runtime.

The [handoff for Bo](../traffic_analysis/multicam/CERRA_HANDOFF.md) includes the
exact YOLO11s checkpoint, detector parameters, volume estimates, proposed API
contract and an English reply draft. The draft has not been sent.

## What can run now

- Public `/api/health` reports application health, independent of model readiness.
- Public `/api/status` reports configured/verified model services, pilot cameras
  and the latest bounded run. It contains no keys, image payloads or raw errors.
- Protected configuration and probes can connect the existing Gemma endpoint.
- A capture probe retrieves and decodes 10–15 seconds from one enabled CHART
  camera without making any inference requests.
- Analysis is blocked while the YOLO URL, key or protocol is missing. It returns
  an explicit 503 readiness error and creates no zero-vehicle results.
- Once a compatible YOLO endpoint is configured, a bounded 10–60 second run
  captures enabled pilot cameras, samples at up to 10 FPS using source PTS,
  requests detection, maintains independent CPU tracking state and computes
  counts/provisional speeds. Freeway crossing crops go to Gemma serially;
  intersections only count entries.

The remote pipeline has not been validated against a real YOLO service yet.
`mdot-yolo-v1` is a proposed contract. Bo's URL/key alone are insufficient if his
request/response schema differs: update and test the adapter first. The previous
local-GPU benchmark is not a benchmark of these remote endpoints.

The website displays only completed analysis windows as counts; an unfinished
or failed run is labeled incomplete. Capture probes have `count: null` and do
not populate analysis counts. The map directory contains hundreds of positions,
but the worker only accepts the fixed, configured pilot cameras.

## Runtime

`cerra.json` uses `runtime: dockerfile`, health path `/api/health` and
`egress: public-http`. The Dockerfile uses Python 3.12, curl and pinned CPU
libraries. Cerra supplies `PORT=8080`, `DATA_DIR=/data`, UID/GID 10001 and its
outbound proxy; the application preserves those proxy settings. It accesses
models through their public HTTPS subdomains, not private host addresses.

Application state lives under `/data/traffic/jobs/`. The newest five runs are
retained, including their short captures, tracking evidence and results. A
restart marks a previously running job interrupted; it does not silently resume
or count across a source-time gap. There is one process, one active job and at
most 15 queued HLS segments. Persistent congestion fails explicitly.

GPU VRAM is `null` because the models run outside this container. Request latency
includes outbound network and service time; capture-to-result latency starts at
HLS receipt and excludes upstream camera/encoder buffering. Host-level GPU
telemetry and coexistence testing are still required for single-5090 sizing.

## Credentials and control routes

The following routes require a Cerra **site deploy token**, verified against the
control plane for this exact site. Cerra's content gateway removes caller-supplied
authentication headers, so the HTTPS request uses the JSON envelope
`{"auth":{"site_token":"<private token>"},"payload":{...}}`. The helper constructs
this envelope in memory; the server never logs or persists it. Anonymous site
visitors and spoofed identity headers cannot configure services or start jobs.
The Gemma API key is separate and is not a substitute for the site deploy token.

| Route | Purpose |
|---|---|
| `POST /api/admin/configure` | Update model credentials/configuration in process memory |
| `POST /api/admin/probe-gemma` | Read usage and optionally classify one supplied crop |
| `POST /api/admin/runs` | Start one bounded capture probe or analysis run |
| `POST /api/admin/cancel` | Signal cancellation of the current run |

No management token is embedded in source or persisted by the application.
Model credentials are read from operator-injected environment variables or a
protected configuration request, and remain in memory. They are never written
to `/data`, logs, source history or browser JavaScript. With memory-only
configuration, **re-run configuration after every deployment/restart**. For
persistent configuration, ask Bo to inject the following runtime secrets through
the host/platform's supported mechanism; do not bake them into a Dockerfile:

- `GEMMA_API_KEY`
- `YOLO_API_KEY`
- `YOLO_ENDPOINT` (the exact detection POST URL supplied by Bo)
- `YOLO_PROTOCOL=mdot-yolo-v1` only after confirming compatibility
- `YOLO_BATCH_SIZE` (default 1; maximum supported by this client is 16)

Gemma is fixed to `https://gemma.cerra.cloud/v1`, model `gemma4-12b`. Model URLs
must be HTTPS Cerra domains; redirects are rejected to prevent credential
forwarding. Every model operation uses the same inference lock. 429/503 retries
honor supported `Retry-After` delays, with a bounded retry budget. Authorization
errors and long/unknown retry delays fail rather than creating a retry storm.

## Configure and verify the deployed app

Cerra also requires the application origin on state-changing requests; the helper
sends the actual site origin and still requires the deploy-scoped credential.

The helper uses Python's standard library, prompts for the site token with input
hidden, and reads Gemma credentials directly from the zip in memory. Do not
extract `access.json` into the checkout or supply keys as command-line arguments.

```sh
python webcam_site/configure_container.py \
  --gemma-bundle /path/to/cerra-gemma-api-xiyang.zip \
  --probe-image /path/to/an-existing-vehicle-crop.jpg \
  --capture-smoke i95_403028
```

This configures Gemma, checks usage, sends one image inference request and runs a
10-second CPU capture check. Omit `--probe-image` for a usage-only check. It does
not invoke YOLO or start continuous monitoring.

After Bo provides and confirms the YOLO contract:

```sh
python webcam_site/configure_container.py \
  --configure-yolo --yolo-url https://YOLO-HOST.cerra.cloud/DETECTION-PATH \
  --yolo-batch 16

python webcam_site/configure_container.py \
  --run i95_403028 i495_md190 md193_md586 md355_cedar --seconds 30
```

The uppercase URL is a placeholder, not an existing endpoint. The helper prompts
separately for the YOLO key. Select the batch size Bo actually supports. A later
configuration request preserves already configured credentials for the other
model. There is no daily schedule or automatic startup workload.

## Build and publish source

The canonical capture/tracking/client modules live in `traffic_analysis/`, not
as duplicate copies inside this folder. Assemble a patch using a freshly read
Cerra source manifest:

```sh
python webcam_site/prepare_source.py \
  --manifest .runtime/cerra-current-manifest.json \
  --output .runtime/cerra-source-patch.json
```

The assembler packages the Docker runtime, frontend and the minimal shared CPU
pipeline. It omits access bundles, local model weights, virtual environments and
experimental data. Unchanged remote binary assets are retained. Review changed
files, PATCH `/source` with the captured base revision, start `/source/builds`
with a stable idempotency key, and poll to a terminal state. Preserve the existing
site ID and audience. Apply credentials only after the final build is active.

Local development needs the CPU dependencies from `requirements.txt` and the
existing ignored archive assets (restore with `restore_assets.py`). From the
repository root, in an isolated Python environment:

```sh
pip install -r webcam_site/requirements.txt
DATA_DIR=.runtime/site-preview PORT=8080 python webcam_site/app.py
python -m unittest traffic_analysis.multicam.test_engine \
  traffic_analysis.multicam.test_capture traffic_analysis.multicam.test_remote \
  traffic_analysis.multicam.test_remote_worker webcam_site.test_backend
```

Tests cover camera timing/counting, original-pixel detector responses, frame
identity, serialized Gemma calls, retry behavior, safe errors, credential-free
status, authorization scope and missing-service readiness. CPU integration tests
decode synthetic MPEG-TS and verify one freeway crossing triggers one Gemma
review, while an intersection entry triggers none. Mocked remote tests validate
the adapter contract; they do not replace a real YOLO endpoint test.

## Deployment verification — December 11, 2026

Active deployment: `38440faf-c541-4b01-b855-41873b6eb655`.
Source revision: `9e614f0f9c82c139b49b3e7bda37df9e27f30a2bc13cebda22cddc4218de230f`.
Cerra reported the build `deployed` and the site `ready`, with its existing
public, unlisted audience unchanged.

| Check | Observed result |
|---|---|
| Application health and public status | Both HTTP 200 |
| Gemma usage from inside the container | Authenticated; `daily_limit: 0` |
| One existing vehicle-crop image request | Valid schema response, `uncertain`, 6.142 seconds including network/service time |
| CHART capture from inside the container | I-95 camera `i95_403028`, 640 × 480, 300 decoded frames, 10.000 seconds of source video |
| Capture quality check | Usable; no detection performed; count and speed remain `null` |
| Anonymous control request with a spoofed identity header | HTTP 403 |
| Authenticated analysis request before YOLO is configured | HTTP 503; no new analysis job or fabricated count |
| Live browser check | 554 map cameras, 13 archive cameras, MP4 byte range HTTP 206, 390-pixel mobile layout, no JavaScript page errors |
| Automated checks | 29 tests passed across the five test modules listed above |

The capture retrieved existing live HLS segments; its 10 seconds describe source
video duration, not a required 10-second wall-clock wait. The one image request
is a connectivity smoke test, not an accuracy, throughput or tail-latency
benchmark. The prior local GPU measurements must not be substituted for a
shared-5090 endpoint benchmark. Host GPU memory remains unavailable.

Gemma is configured and image-verified in this running process. YOLO remains
unconfigured pending Bo's endpoint, key and confirmed schema. Credentials were
supplied in memory and must be reapplied after a deployment or restart unless
the operator injects them as runtime environment secrets.
