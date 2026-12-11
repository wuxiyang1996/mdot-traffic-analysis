# CERRA traffic pilot on the shared RTX 5090

On December 11, 2026, Bo confirmed the YOLO detection endpoint and two Gemma 4
12B model aliases. Both services accept one request at a time from this pilot.
The keys have no daily request cap. The [deployed application](https://test.sites.cerra.cloud/)
captures CHART HLS, decodes and samples frames, tracks vehicles per camera,
counts events and computes provisional speeds on CPU. YOLO processes sampled
frames on the host. Gemma reviews one vehicle crop per freeway crossing. An
intersection requires only YOLO detection and CPU entry counting.

## YOLO detection service

Send authenticated `POST` requests to `https://yolo.cerra.cloud/v1/detect`
using the YOLO access key. Bo confirmed support for `mdot-yolo-v1` with batches
of 1 to 16 decoded images and boxes in original-image coordinates.

| Item | Pilot configuration |
|---|---|
| Detector | Ultralytics YOLO11s COCO, FP16, approximately 9.4M parameters |
| Reference checkpoint | `yolo11s.pt`, 19,313,732 bytes in our local baseline |
| Reference library | `ultralytics==8.3.200` for the local baseline |
| Hosted library | Bo's access package lists Ultralytics 8.4.75 and PyTorch 2.11.0+cu128, with the same checkpoint checksum |
| Input | Lossless PNG by default, optional JPEG quality 90. Frames are typically 640 × 480 or 704 × 480, sampled at up to 10 FPS per camera using source timestamps |
| Preprocessing | Square 640 × 640 letterbox (`imgsz=640`, `rect=false`) |
| Vehicle classes | COCO IDs 2 car, 3 motorcycle, 5 bus, 7 truck |
| Detection options | `conf=0.10`, `iou=0.55`, `agnostic_nms=true`, `max_det=120` |
| Output | Frame ID, original image dimensions, bounding boxes, confidence and class ID |

The local baseline and hosted service use checkpoint SHA-256
`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.
[Weights download](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) ·
[Download verifier](prepare_detector.py) · [Model sizes](https://docs.ultralytics.com/models/yolo11/)

Example `mdot-yolo-v1` request body with the image payload abbreviated:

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

Example response with one detection:

```json
{
  "model": "yolo11s", "coordinate_space": "original_pixels",
  "results": [{
    "frame_id": "i95_403028:123", "width": 640, "height": 480,
    "detections": [{"xyxy": [120, 200, 180, 260], "confidence": 0.91, "class_id": 2}]
  }]
}
```

A successfully processed empty frame returns an empty `detections` list. The
client checks frame identity, dimensions, labels and box coordinates. It also
serializes both services within the app and bounds retries on 429/502/503/504.

## Sizing the camera pilot

Bo measured approximately **447 images/s (26,820 images/min)** at batch 16 with
640 × 480 frames and the GPU otherwise idle. This measures YOLO under those
conditions. End-to-end throughput also depends on HLS delivery, CPU decoding,
PNG upload, service latency, tracking, Gemma vehicle reviews and concurrent use
of the host by the website assistant.

Five cameras were tested locally. Four are enabled for live runs because I-495 /
MD97 had source interruptions. At 10 FPS each, four active cameras require up
to 2,400 sampled frames/min and five require up to 3,000. Daily volume depends
on the active hours. HTTP request estimates below assume full batches of 16.

| Cameras | Active time/day | Frames/day (also requests at batch 1) | Requests/day at full batch 16 |
|---:|---:|---:|---:|
| 4 | 1 hour | 144,000 | 9,000 |
| 5 | 1 hour | 180,000 | 11,250 |
| 4 | 24 hours | 3,456,000 | 216,000 |
| 5 | 24 hours | 4,320,000 | 270,000 |

Partial batches at segment boundaries increase request count. Source gaps and
lower camera frame rates reduce delivered images. Bo's pilot sequence starts
with one camera for 10–60 seconds at batch 1, then the same camera at batch 16.
Record processed frames/min, reviews/min, observed video duration, request and
segment latencies, and host load when available. Include normal shared use by
Gemma and the website assistant when sizing a larger deployment. Use the
[container runbook](../../webcam_site/CONTAINER.md) to configure the pilot.
For the measured serial PNG throughput, see the [CERRA live pilot results](CERRA_YOLO_PILOT_20261211.md).

## Gemma 4 12B services and memory

The OpenAI-compatible endpoint `https://gemma.cerra.cloud/v1` accepts either
model alias with the same Gemma key. Q4 is the production default. The app
uploads one vehicle crop per request and asks for a JSON vehicle class. Its
local December 8 baseline used a BF16 base checkpoint and candidate-token
scoring. Model format, checkpoint provenance, prompt, runtime and output method
all matter when comparing those results.

| Bo's host measurement on December 11 | `gemma4-12b` (production) | `gemma4-12b-bf16` (comparison) |
|---|---|---|
| Ollama model | `gemma4:12b`, Gemma 4 12B base, Q4_K_M GGUF (11.9B parameters, ~7.6 GB file) | `gemma4:12b-bf16`, `ggml-org/gemma-4-12B-it-GGUF`, BF16 GGUF and BF16 vision projector |
| VRAM at `num_ctx=2048` | 7.5 GiB | 22.8 GiB |
| Warm time per image, direct Ollama | 0.24–0.32 s | 0.26–0.42 s |
| First load, direct test | 3.9 s | 6.4 s |
| Approximate first call after switching at the gateway | 4 s | 12 s |

At gateway context length 8192, Bo loaded BF16 and observed about 2.4 GiB free
on the shared 32 GiB RTX 5090. Bo reports that only one of the two Gemma models
can reside in VRAM at a time. Group comparisons by alias and record the first
call in each pass separately from subsequent calls. The container reports
`gpu_memory_gib: null` because it cannot observe the host GPU. Bo's figures
apply to his runs and context settings.

Bo's direct Ollama comparison used the same three images, one-word prompt,
temperature 0 and `num_ctx=2048` for both aliases.

| Image | Q4 | BF16 | Image content reported by Bo |
|---|---|---|---|
| `bus.jpg` | bus | bus | Clearly visible bus |
| `vehicle_type_evidence.jpg` | truck | uncertain | Nine-panel collage without a single main vehicle |
| `video_reference.jpg` | truck | car | Nighttime road with essentially no vehicle visible |

The models agreed on the only clear vehicle in Bo's three-image check. In our
separate test on 12 freeway crossing crops, the aliases returned the same
label on seven. Class accuracy requires independent reference labels.
[Paired outputs, timings and sampling](CERRA_GEMMA_AB_20261211.md). Bo describes
the default as a base checkpoint and the BF16 source as instruction-tuned,
so the endpoint aliases alone cannot isolate the effect of quantization.

The first container check on December 11 returned `daily_limit: 0` from Gemma,
classified one crop as `uncertain` in 6.142 seconds and decoded 300 I-95 frames
from 10 seconds of source video. The timings include network and service time.
[Deployment verification](../../webcam_site/CONTAINER.md#deployment-verification--december-11-2026)
