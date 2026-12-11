# Cerra CPU container and remote model services

The app at https://test.sites.cerra.cloud/ keeps the camera map and study archive,
and runs live monitoring and bounded pilot windows on a CPU backend. GPU detection and Gemma
inference are separate host services; this image installs no model weights,
Torch, Ultralytics or CUDA runtime.

The [CERRA service handoff](../traffic_analysis/multicam/CERRA_HANDOFF.md) includes
the confirmed YOLO API contract, workload estimates, Gemma aliases and Bo's host
measurements.

## What can run now

- Public `/api/health` reports application health, independent of model readiness.
- Public `/api/status` reports configured/verified model services, pilot cameras
  and the latest job, including in-progress live measurements. It contains no keys, image payloads or raw errors.
- Protected configuration and probes can connect the existing Gemma endpoint.
- A capture probe retrieves and decodes 10–15 seconds from one enabled CHART
  camera without making any inference requests.
- Analysis is blocked while the YOLO URL, key or protocol is missing. It returns
  an explicit 503 readiness error and creates no zero-vehicle results.
- Once the YOLO credential and endpoint are configured, a bounded 10–60 second run
  captures enabled pilot cameras, samples at up to 10 FPS using source PTS,
  requests detection, maintains independent CPU tracking state and computes
  counts/provisional speeds. Freeway crossing crops go to Gemma serially;
  intersections only count entries.

Bo confirmed the hosted detector accepts `mdot-yolo-v1` at
`https://yolo.cerra.cloud/v1/detect`, with 1–16 images per request. The app
serializes its YOLO and Gemma calls on the shared host. A deployment needs
its own configured access to those services before an analysis run can start.

During live monitoring the map updates after each successfully analyzed segment.
For bounded analysis it shows counts after the window completes. A capture probe
has `count: null`. The public directory, status roster and worker
use the same enabled pilot cameras from `traffic_analysis/multicam/cameras.json`.

## Live monitoring

The active camera directory can request `GET /api/camera-snapshot/<camera-key>`
even while counting is paused. The container retrieves the newest CHART segment
on demand and encodes its last frame on CPU. Viewers share a short in-memory
cache per enabled camera. The JSON response carries the segment receipt time,
age and a suggested refresh interval alongside a base64 JPEG. A request with
`?since=<last-receipt>` omits the JPEG when the client already has that
frame. While loading, or after the frame reaches 45 seconds old, the response
gives the current status and a retry delay. Opening the directory requires no
model request or recording session.

After configuring the model services, the operator can start a **two-minute live
round** on all enabled cameras or name a subset. Only the private operator
command can choose a different duration or request a run that lasts until stopped.

```sh
python webcam_site/configure_container.py --live
python webcam_site/configure_container.py --live md193_md586 md355_cedar
python webcam_site/configure_container.py --live i95_403028 --seconds 300
python webcam_site/configure_container.py --live --until-stopped
python webcam_site/configure_container.py --stop-live
```

Each start command returns a job ID and the public status URL. When a two-minute
round completes, capture pauses. A visitor can click **Continue for 2 minutes**
on [Pilot results](https://test.sites.cerra.cloud/#pilot) or the workspace map
to start the next round. If the worker reported zero validated frames, zero
analyzed segments, zero observed time and no count for every selected camera
before the round failed, **Retry for 2 minutes** repeats the same round. A
retry gets a new attempt ID and preserves the session ID, round number,
camera roster, model settings and prior counts. Counts from a later successful
attempt enter the next round’s totals once.

Both buttons send a same-origin JSON `POST /api/live/continue` containing only
`{"job_id":"<current-attempt-id>"}`. The public status response exposes
`live_round_action` as `continue`, `retry` or `null`. The server independently
checks the current job under its run lock. Replaying a request for the preceding
attempt returns its existing successor. No round starts automatically. Cancelled,
interrupted and partially observed failed attempts require an operator.

Each round has its own tracking state, coverage, flow, speed, vehicle classes,
throughput and delay. The session also displays cumulative vehicle counts for
each camera by adding crossings and entries observed across its rounds. Pause
time and unobserved traffic between rounds contribute nothing to those totals.

The selected cameras
acquire HLS independently. The CPU worker samples at 4 FPS of source video,
rotates between cameras and serializes requests to the shared model host.
After delivering a segment, a reader follows the live playlist and defers media downloads until the worker asks for another segment. The worker can poll the remaining cameras while a download is pending. An advancing playlist has the status `following_playlist` between downloads. The last receipt timestamp changes only when new media bytes arrive.
After a gap the worker resets tracking and keeps previously counted vehicles.
A forward jump longer than 0.55 seconds splits the sampled trajectory, including
when both sides belong to the same HLS segment.
Vehicles that pass during missing footage have no observation in these totals.

| Live metric | Interpretation |
|---|---|
| Round count | Observed crossings of the configured directional gate on a freeway or entries into the configured polygon at an intersection in this round. A camera has no round count until at least two analyzed samples span a usable interval. |
| Observed seconds | Source time covered by analyzed samples. Gaps between segments are excluded. |
| Flow | Freeway crossings per minute of observed video. The denominator is independent of wall-clock processing time. |
| Vehicle types | One Gemma 12B review per observed freeway crossing with a usable crop. Counts publish before reviews. In-progress or unavailable reviews are labeled separately. |
| Provisional mean mph | Mean over crossings with a usable trajectory and camera calibration or scale estimate. The sample count identifies how many contributed. |
| Frames per minute | Total successfully analyzed frames across all selected cameras divided by elapsed wall time in minutes. |
| Processing delay | Seconds from the container receiving the HLS segment to its count update. Camera and upstream encoder delay are unknown. |
| Source status and gaps | Latest receipt, skipped or rejected segments and tracking resets help distinguish a quiet road from missing footage. |

`GET /api/status` exposes the running totals. The selected map card also shows
the last analyzed image at `/api/live-preview/<job-id>/<camera-key>.jpg`.
Each thumbnail carries the publication time of the most recent available analyzed image. An intersection
card shows count and coverage. A freeway card also shows flow, types and speed.

The [four-camera monitoring report](../traffic_analysis/multicam/CERRA_LIVE_MONITOR_20261211.md) records observed coverage, throughput and count-update latency from the deployed service.

## Runtime

`cerra.json` uses `runtime: dockerfile`, health path `/api/health` and
`egress: public-http`. The Dockerfile uses Python 3.12, curl and pinned CPU
libraries. Cerra supplies `PORT=8080`, `DATA_DIR=/data`, UID/GID 10001 and its
outbound proxy; the application preserves those proxy settings. It accesses
models through their public HTTPS subdomains, not private host addresses.

Application state lives under `/data/traffic/jobs/`. The newest five runs are
retained. Bounded runs keep their short captures and tracking evidence. Live
rounds persist the latest totals and one replaceable JPEG per camera. The
live readers keep at most one pending segment each. A restart marks the
previous job interrupted and preserves the last published totals. An operator's
new live session begins a new set of cumulative counts. The service accepts one
active job at a time.

GPU VRAM is `null` because the models run outside this container. Request latency
includes outbound network and service time; capture-to-result latency starts at
HLS receipt and excludes upstream camera/encoder buffering. Host-level GPU
telemetry and coexistence testing are still required for single-5090 sizing.

## Credentials and control routes

The following routes require a Cerra **site deploy token**, verified against the
control plane for this exact site. Cerra's content gateway removes caller-supplied
authentication headers, so the HTTPS request uses the JSON envelope
`{"auth":{"site_token":"<private token>"},"payload":{...}}`. The helper constructs
this envelope in memory. Operators use these routes to configure services and
start sessions. Public visitors can continue a completed two-minute round or
retry an eligible zero-frame failure through the browser action described above. The Gemma API key
and Cerra site deploy token are separate credentials.

| Route | Purpose |
|---|---|
| `POST /api/admin/configure` | Update model credentials/configuration in process memory |
| `POST /api/admin/probe-gemma` | Read usage and optionally classify one supplied crop |
| `POST /api/admin/runs` | Start a capture probe, bounded analysis or live session |
| `POST /api/admin/cancel` | Signal cancellation, optionally guarded by the current job ID |

No management token is embedded in source or persisted by the application.
Model credentials are read from operator-injected environment variables or a
protected configuration request, and remain in memory. They are never written
to `/data`, logs, source history or browser JavaScript. With memory-only
configuration, **re-run configuration after every deployment/restart**. For
persistent configuration, ask Bo to inject the following runtime secrets through
the host/platform's supported mechanism; do not bake them into a Dockerfile:

- `GEMMA_API_KEY`
- `GEMMA_MODEL` (defaults to `gemma4-12b`, with `gemma4-12b-bf16` available for comparisons)
- `YOLO_API_KEY`
- `YOLO_ENDPOINT` defaults to `https://yolo.cerra.cloud/v1/detect`
- `YOLO_PROTOCOL` defaults to `mdot-yolo-v1`
- `YOLO_BATCH_SIZE` (default 1; maximum supported by this client is 16)
- `YOLO_TRANSPORT` selects `png` (default) or `jpeg90` for uploaded detection frames. Tracking and vehicle crops use the decoded source frames.

Gemma uses `https://gemma.cerra.cloud/v1`. The production alias `gemma4-12b`
serves Q4_K_M. The same key works with `gemma4-12b-bf16`. A model switch incurs
a reload on the shared card. Model URLs must use HTTPS on a Cerra domain.
The client rejects redirects to prevent credential forwarding. Every model operation uses the same inference lock. Bounded jobs handle HTTP 429, 502, 503 and 504 with at most three attempts and
honor supported `Retry-After` delays. During live monitoring, YOLO can retry once for HTTP 429, 502, 503 or 504 when the wait is at most five seconds and fits inside the round. A daily quota error ends the request immediately. Gemma makes one attempt per crop. The operator tool can retry a transient
failure while polling job status. Creating a job sends one POST. Authorization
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

For a one-camera pilot, configure the YOLO service from Bo's `access.json` or
access ZIP and run 10 seconds at batch 1. For a manually entered key, replace
`--yolo-access /path/to/access.json` with `--configure-yolo` to receive a hidden
prompt. Both use the confirmed detection URL by default. After the first run finishes,
repeat on the same camera at batch 16. Each invocation records a separate live
window, so the number and mix of vehicles can differ.

Compare `frames_per_minute` and `reviews_per_minute` over each run.
`yolo_batch_sizes` records the actual batch-size histogram, including partial
batches. `yolo_batches_per_minute` counts successful logical detector requests.
`detector_response` includes frame encoding, network and server time, retries
and response validation. It is measured before CPU tracking.

```sh
python webcam_site/configure_container.py \
  --yolo-access /path/to/access.json \
  --yolo-batch 1 --run i95_403028 --seconds 10

python webcam_site/configure_container.py \
  --yolo-batch 16 --run i95_403028 --seconds 10

python webcam_site/configure_container.py \
  --yolo-transport jpeg90 --run i95_403028 --seconds 10
```

`yolo_image_payload_bytes` gives the total encoded image bytes for successful
batches, before Base64 and the JSON envelope. Use `--yolo-transport png` to select
lossless frames again. `--yolo-batch` and `--yolo-transport` can be changed using
the existing credentials.

To use BF16 with the configured key, pass `--gemma-model gemma4-12b-bf16`.
Use `--probe-image /path/to/crop.jpg` to verify an image call. Select
`--gemma-model gemma4-12b` to return to the Q4 production default. An alias
change invalidates the earlier Gemma probe result. Check `/api/status` for the
selected alias, service verification and latest job. Each run starts on demand.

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
  traffic_analysis.multicam.test_remote_worker traffic_analysis.multicam.test_live_source \
  traffic_analysis.multicam.test_live_worker webcam_site.test_backend webcam_site.test_live_cli \
  webcam_site.test_live_continue webcam_site.test_camera_snapshots
```

Tests cover camera timing/counting, original-pixel detector responses, frame
identity, serialized Gemma calls, retry behavior, safe errors, credential-free
status, authorization scope and missing-service readiness. CPU integration tests
decode synthetic MPEG-TS and verify one freeway crossing triggers one Gemma
review, while an intersection entry triggers none. Mocked remote tests validate
the adapter contract; they do not replace a real YOLO endpoint test.

## Model integration deployment, December 11, 2026

Cerra activated deployment `ed24a892-95d7-44da-905b-e8f03539ec17` at source
revision `1735e9197544eb410929918e881876a52da0021675bcf3548707b7e138896ad6`.
The operator supplied the separate Gemma and YOLO credentials in memory. The
public status endpoint reports the selected Gemma alias, YOLO frame encoding
and actual verification flags. On a completed window the map shows vehicle
types and provisional mean speed with the number of contributing crossings
on freeways, and entry counts at intersections.

The five test modules above passed all 36 checks, including serial inference
retries, polling through a temporary 502, and single-attempt job creation.

The app successfully ran live CHART capture, hosted YOLO, CPU tracking and
serial freeway crop reviews on the shared host. The final browser check verified
the completed four-camera result, freeway and intersection cards, 554 camera
positions, the mobile layout and archive playback. The active process uses
PNG frames, YOLO batch limit 16 and the Q4 12B alias. See the
[deployed pilot measurements](../traffic_analysis/multicam/CERRA_YOLO_PILOT_20261211.md)
and [paired Q4/BF16 results](../traffic_analysis/multicam/CERRA_GEMMA_AB_20261211.md).

## Deployment verification — December 11, 2026

The initial container verification used deployment
`38440faf-c541-4b01-b855-41873b6eb655` at source revision
`9e614f0f9c82c139b49b3e7bda37df9e27f30a2bc13cebda22cddc4218de230f`.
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

Gemma was configured and image-verified in that process. At the time of this
check Bo had yet to deliver YOLO. The live `/api/status` response reports the
current deployment's configuration and verification flags. Credentials supplied
in memory must be reapplied after a deployment or restart unless the operator
injects them as runtime environment secrets.
