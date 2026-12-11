# CERRA host inference and CPU container handoff

Prepared December 11, 2026, from the current source, the December 8 measurements,
Bo's message, and Xiyang's existing Gemma access package. No email was sent.

The existing app is https://test.sites.cerra.cloud/. Its container handles HLS
capture, CPU decoding, independent per-camera tracking, counting, provisional
speed estimation and presentation. GPU models belong to separate keyed host
services. This deployment does not install PyTorch, Ultralytics or model weights
inside the app container.

## Information for Bo: YOLO

| Item | Current implementation / requested host service |
|---|---|
| Model | Ultralytics **YOLO11s**, COCO object detector; not segmentation or a fine-tuned checkpoint |
| Weights | `yolo11s.pt` from the official v8.3.0 assets release |
| Checkpoint size | 19,313,732 bytes, verified locally |
| Parameters | Approximately 9.4 million, per the official YOLO11 model table |
| Reference library | `ultralytics==8.3.200`; use a PyTorch/CUDA runtime compatible with the 5090 host |
| Precision | FP16 inference (`half=True`) |
| Input | Uploaded decoded frames, normally 640 × 480 or 704 × 480; initially lossless PNG |
| Preprocessing | `imgsz=640`, `rect=False`: letterbox to 640 × 640; return boxes in original image pixels |
| Vehicle labels | COCO IDs 2 car, 3 motorcycle, 5 bus, 7 truck |
| Postprocessing | `conf=0.10`, `iou=0.55`, `agnostic_nms=True`, `max_det=120` |
| Batch | Request support for 1–16 images. Container default is 1 until server capacity and contract are confirmed |
| Sampling | Current target is at most 10 frames/second/camera, using the actual source PTS |
| Output | Per-frame bounding boxes, confidence and COCO class ID, preserving frame identity |
| Host responsibility | Stateless GPU detection; the app retains tracking, counting lines, camera state and speed calibration |

Checkpoint download:
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt

SHA-256:
`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`

The repository's [download verifier](prepare_detector.py) pins this checksum.
Model size reference: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).
Use a dedicated Python/Ultralytics host inference service; this request does not
assume YOLO is an Ollama model or that app containers have CUDA devices.

## Request-volume estimates

The current tested set has five cameras; four are enabled for live runs because
I-495 / MD97 was unstable. These are sizing scenarios, **not a confirmed daily
schedule or a claim that the shared GPU can sustain them**.

`frames/day = cameras × sampled FPS × active seconds/day`

| Cameras | Sampling target | Active time/day | Frames/day = single-image requests/day | Ideal full batch-16 requests/day |
|---:|---:|---:|---:|---:|
| 4 | 10 FPS | 1 hour | 144,000 | 9,000 |
| 5 | 10 FPS | 1 hour | 180,000 | 11,250 |
| 4 | 10 FPS | 24 hours | 3,456,000 | 216,000 |
| 5 | 10 FPS | 24 hours | 4,320,000 | 270,000 |

While active, four/five cameras mean 40/50 images per second. With completely
filled batch-16 requests, that is 2.5/3.125 HTTP requests per second. Partial
batches at HLS boundaries increase request count; variable source FPS and gaps
can reduce delivered images. Batching reduces HTTP overhead, not the amount of
image inference. Start with short bounded runs and measure the shared host with
Gemma and the website assistant active before choosing a daily schedule.

The container exposes 10–60 second analysis runs, one run at a time. It does not
automatically start a continuous or daily workload. Capture-only checks use one
camera for 10–15 seconds and invoke no model endpoint.

## Proposed YOLO API contract: mdot-yolo-v1

The YOLO endpoint is not yet provided. The following adapter contract is a
proposal for Bo to implement or amend, not an assertion about an existing API.
If his endpoint differs, adapt and test the client before enabling it.

A keyed POST accepts:

```json
{
  "model": "yolo11s",
  "parameters": {
    "imgsz": 640, "rect": false, "conf": 0.10, "iou": 0.55,
    "classes": [2, 3, 5, 7], "agnostic_nms": true, "half": true, "max_det": 120
  },
  "frames": [{
    "frame_id": "i95_403028:123", "camera_id": "i95_403028", "pts_s": 100.1,
    "mime_type": "image/png", "image_base64": "<encoded frame>"
  }]
}
```

Expected response (illustrative values):

```json
{
  "model": "yolo11s", "coordinate_space": "original_pixels",
  "results": [{
    "frame_id": "i95_403028:123", "width": 640, "height": 480,
    "detections": [{"xyxy": [120, 200, 180, 260], "confidence": 0.91, "class_id": 2}]
  }]
}
```

The client rejects missing or duplicate frame IDs, wrong dimensions, non-finite
values and incompatible coordinates instead of converting failures to zero
vehicles. Per-image empty detections must be an explicit successful result.
The service should return 429/503 with `Retry-After` on overload. The client has
bounded retries, no authorization-error retries and one in-flight inference
request application-wide. It does not provide a global scheduler for other
apps on Bo's host; the provider sets any cross-service capacity policy.

## Gemma integration

The supplied package was read directly from the user-provided zip without
extracting its access file. An authenticated check on December 11 returned
`gemma4-12b` from `/v1/models` and `daily_limit: 0` from `/v1/usage`. The older
2,000/day limit in the package README is superseded by the live usage response
and Bo's message.

The deployed CPU container also successfully called `/v1/usage` and performed
one image classification on December 11. That request returned `uncertain` in
6.142 seconds including network/service time; it verifies connectivity and
schema compatibility, not accuracy or sustained throughput. A separate
capture-only check decoded 300 frames / 10 seconds from I-95. See the
[deployment verification](../../webcam_site/CONTAINER.md#deployment-verification--december-11-2026).

- Base URL: `https://gemma.cerra.cloud/v1`; OpenAI-compatible chat completions.
- The app sends one vehicle crop per request and enforces one in-flight model
  call. The API's four-image limit is not permission to make four parallel calls.
- It uses the supplied JSON-schema response format with five vehicle classes.
  Intersections do not call Gemma.
- A zero daily limit means no daily cap, not unlimited concurrency or throughput.
- The alias does not establish the server's exact weights or quantization.
  Confirm those with Bo before comparing with local 12B BF16 measurements.
- Remote JSON generation is different from the local classifier's candidate
  next-token scoring. The December 8 throughput and label-agreement results do
  not establish remote endpoint performance or equivalence.
- Host GPU memory is reported as unavailable (`null`), never as zero or as the
  local dual-A5000 result. Measuring shared 5090 VRAM requires host telemetry.

## Draft reply to Bo

Subject: YOLO11s details for the Maryland traffic pilot

Hi Bo,

Thanks for clarifying the setup and removing the Gemma daily cap. I confirmed
that the existing key works and `/v1/usage` reports `daily_limit: 0`. We will keep
Gemma requests serial. The CPU app is now deployed at
https://test.sites.cerra.cloud/; Gemma image input and CHART capture both passed
smoke tests from inside the container. Full analysis is waiting for YOLO.

For YOLO, we currently use the standard Ultralytics YOLO11s detection checkpoint
(`yolo11s.pt`, approximately 9.4M parameters), with FP16 inference at 640 × 640.
Our reference version is Ultralytics 8.3.200. We only need vehicle classes: car,
motorcycle, bus and truck.

The endpoint would receive decoded frames as uploaded images, rather than
owning an HLS stream. The source frames are typically 640 × 480 or 704 × 480.
Our Cerra app container will handle HLS capture, decoding, tracking, counts and
provisional speeds on CPU; the host service only needs to return detection
boxes, scores and class IDs in original-image coordinates. Batch support for
up to 16 frames would be helpful, subject to the shared GPU's headroom.

Our pilot currently has four working cameras, with a five-camera test set, at a
sampling target of up to 10 FPS per camera. For sizing, one hour of testing per
day would mean 144,000–180,000 images/day, or approximately 9,000–11,250 requests
with full batches of 16. Continuous operation would be much larger: 3.46–4.32M
images/day. These are planning estimates; we would start with short bounded
runs and agree on a safe rate before continuous operation.

Could you share the YOLO endpoint, its accepted batch size and request/response
format when ready? A recommended rate while Gemma and the website assistant
are active would also help. Could you also confirm the weights/quantization
behind the `gemma4-12b` alias so we can compare it correctly with our local BF16
baseline?

Weights: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
Technical handoff and proposed API contract:
https://github.com/wuxiyang1996/mdot-traffic-analysis/blob/main/traffic_analysis/multicam/CERRA_HANDOFF.md

Best,
Xiyang
