# CERRA live YOLO pilot, December 11, 2026

The deployed container completed a four-camera live window in **113.28 seconds**,
processing **380 sampled frames (201.27 frames/min total)** and 31 Gemma crop
reviews. At 10 FPS on all four inputs, sustained processing would require
2,400 sampled frames/min, about 12 times the observed throughput.

On I-95 the deployed CPU container processed **184.5 sampled frames/min** with
YOLO batch limit 16, up from **30.0 frames/min** in the batch-1 run. A camera
delivering 10 sampled frames/s requires **600 frames/min** to keep pace. The
batch-16 window reached 31% of that rate. Both runs completed detection,
tracking, crossing counts, provisional speed estimation and Q4 Gemma reviews.
The count-only intersection run reached **278.5 frames/min** and recorded seven
entries with zero Gemma calls.

## I-95 throughput and response time

Each run requested 10 seconds from camera `i95_403028` at a sampling target of
10 FPS. The container sent PNG frames to the YOLO11s FP16 endpoint and one crop
per crossing to `gemma4-12b` (Q4_K_M), with one outstanding model request. The
runs captured different live windows. Vehicle mix and concurrent activity on
the shared host could vary. Each result represents one run at its batch setting.

| I-95 metric | Batch limit 1 | Batch limit 16 |
|---|---:|---:|
| Source time from first to last sampled frame | 9.901 s | 9.900 s |
| Sampled frames / HLS segments | 100 / 2 | 100 / 2 |
| Worker elapsed time | 200.242 s | 32.515 s |
| Sampled frames/min | 29.96 | 184.53 |
| Successfully completed YOLO requests | 100 × 1 frame | 6 × 16 frames + 2 × 2 frames |
| Successful YOLO requests/min | 29.96 | 14.76 |
| Completed Gemma reviews/min | 2.70 | 20.30 |
| YOLO request P50 / P95 | 1.883 / 2.235 s (n=100) | 2.834 / 3.330 s (n=8) |
| Gemma crop request P50 / P95 | 0.854 / 1.084 s (n=9) | 0.731 / 1.266 s (n=11) |
| HLS receipt to completed segment P50 / P95 | 149.098 / 192.653 s (n=2) | 21.839 / 29.251 s (n=2) |

The batch-16 run used eight detector calls for 100 frames, a mean of 12.5 frames
per call. Based on the mean request times and call counts, serial YOLO calls
occupied about 191.1 of 200.2 worker seconds at batch 1 and 21.7 of 32.5 seconds
at batch 16. Gemma calls occupied another 7.9 and 9.4 seconds respectively.

Throughput divides completed work by worker wall time. YOLO request time includes
PNG encoding, transport, server handling, any retry and response validation.
Gemma time is the client-observed crop call. Segment latency starts when the app
receives an HLS segment and ends after processing and crop review, including
waiting behind earlier segments. The two segment observations per run only
describe those windows. Upstream camera and encoder buffering, host-only GPU
kernel timing and independent website-assistant load were unmeasured.

## Vehicle outputs

I-95 counts include vehicles crossing the configured line toward increasing
image y on the near carriageway. Each vehicle triggered one Gemma call. Only
tracks in the calibrated lanes produced provisional numeric speeds in these
runs. These are automatic counts, labels and estimates. Independent reference
labels and speed measurements were unavailable for these windows.

| I-95 output | Batch limit 1 | Batch limit 16 |
|---|---:|---:|
| Crossings / Gemma reviews | 9 / 9 | 11 / 11 |
| Gemma labels | 6 passenger vehicles, 2 trucks, 1 uncertain | 8 passenger vehicles, 2 trucks, 1 bus |
| Crossings with provisional speed | 4 of 9 | 6 of 11 |
| Range of provisional speeds | 64.57–65.72 mph | 60.12–69.90 mph |
| Remaining crossings outside calibrated lanes | 5 | 5 |

## Intersection count-only run

At MD193 / MD586, the container counted **7 distinct tracks entering the
configured intersection polygon**. It made zero Gemma requests and produced no
vehicle classes or speeds, as configured for intersections. A 10-second request
covered three complete HLS segments and 14.913 seconds between the first and
last sampled timestamps. The analysis therefore covers 150 sampled frames.

| MD193 / MD586 metric, PNG batch limit 16 | Measurement |
|---|---:|
| Worker elapsed time | 32.321 s |
| Sampled frames/min | 278.45 (46% of 600 frames/min) |
| Successful YOLO requests | 11 (8 × 16 frames, 1 × 11, 1 × 6, 1 × 5) |
| Successful YOLO requests/min | 20.42 |
| YOLO request P50 / P95 | 3.038 / 3.178 s (n=11) |
| HLS receipt to completed segment P50 / P95 | 14.156 / 19.908 s (n=3) |
| Gemma reviews/min | 0 |

## Host measurements and local baseline

Bo measured **447 YOLO images/s (26,820/min)** at batch 16 with 640 × 480
frames on an otherwise idle RTX 5090. The application rates above include the
remote requests, CPU pipeline, HLS capture and Gemma reviews. The Dec 8 local
four-camera run achieved 1,856 sampled frames/min with a local YOLO detector,
Gemma BF16 candidate-token scoring and two RTX A5000 GPUs. It used a different
pipeline and different source material. [December 8 local benchmark](BENCHMARK_20261208.md)

The CPU container returned `gpu_memory_gib: null` for the live runs. Host peak
VRAM for YOLO and Gemma together during the pilot is unknown. In Bo's separate
`num_ctx=2048` Gemma comparison, Q4 used **7.5 GiB** and BF16 used **22.8 GiB**.
[Host measurements and model details](CERRA_HANDOFF.md)

At the pilot rate of 10 FPS per camera, 100 continuously analyzed streams need
60,000 sampled frames/min and 1,000 need 600,000. Both exceed even the separate
26,820 images/min idle-host YOLO measurement before accounting for Gemma or
the application. Directory pins and short analysis windows do not establish
capacity for continuously monitored streams.

## Matched frames with PNG and JPEG90 uploads

The workspace client sent the same 16 archived 640 × 480 I-95 frames to the
hosted detector twice, in serial batch-16 requests. Frames were sampled three
source seconds apart from the December 8 recording. Only the image encoding
changed. Request timing started after frame encoding and included JSON
serialization, the network round trip and remote handling.
The source clip SHA-256 is `14949af987265286ac5659e64127d6e46e92559bfa87af7a79d85e2190cabb41`.

| Same-frame test | PNG | JPEG quality 90 |
|---|---:|---:|
| Encoded images, bytes | 6,285,509 | 1,207,714 |
| JSON request body, bytes | 8,383,033 | 1,612,649 |
| Elapsed for one 16-frame request | 2.809 s | 2.305 s |
| Vehicle boxes returned | 143 | 156 |

JPEG reduced JSON upload size by 80.8%. There were 118 one-to-one matches of
the same COCO class and IoU ≥ 0.5 between the outputs. Matched boxes had a
median IoU of 0.954. PNG had 25 unmatched boxes and JPEG had 38. This small
paired check establishes that lossy upload can affect detections. Determining
which boxes were correct would require independent labels. Tracking and
Gemma vehicle crops always use the decoded source frames.

To repeat the matched-frame check, use the same archived I-95 clip and the
operator's private YOLO access package:

```sh
python -m traffic_analysis.multicam.compare_yolo_transport \
  --video .runtime/multicam-20261208/capture/i95_403028/window.mp4 \
  --yolo-access /path/to/yolo-access.zip --output .runtime/yolo-transport-repeat.json
```

In a separate live I-95 window, the container processed **100 frames in
35.130 seconds (170.80 frames/min)** using JPEG90 at batch limit 16. It uploaded
7,055,962 encoded image bytes across eight YOLO requests. YOLO request P50/P95
was 2.151/2.515 s. Gemma reviewed all 21 crossing crops at 35.87 reviews/min,
with P50/P95 of 0.765/0.877 s. It returned 11 trucks and 10 passenger vehicles.
Ten crossings yielded a provisional speed, ranging from 45.83 to 64.61 mph.
The PNG batch-16 window had 11 reviews. Those different traffic volumes affect
total time. The short trials support keeping PNG as the default while providing
JPEG90 as an option when upload bandwidth is limited.

## Four-camera live run

The app acquired all four sources concurrently and processed model requests
serially at batch limit 16 using PNG frames and the Q4 Gemma 12B alias. Each
source requested a 10-second window. Whole HLS segments and available source
timestamps determine the actual coverage for each camera.

| Camera | Source seconds | Sampled frames | Crossings or entries | Gemma review results | Provisional speed coverage |
|---|---:|---:|---:|---|---|
| I-95 / 403028 | 9.900 | 100 | 15 crossings | 6 passenger vehicles, 6 trucks, 1 bus, 2 uncertain | 9 of 15, 61.90–68.85 mph |
| I-495 / MD190 | 10.600 | 92 | 16 crossings | 4 passenger vehicles, 1 truck, 11 uncertain | 2 of 16, 33.87–35.10 mph using a vehicle-length proxy |
| MD193 / MD586 | 10.629 | 87 | 5 entries | Count only | Count only |
| MD355 / Cedar | 14.919 | 101 | 2 entries | Count only | Count only |

The app completed **29 YOLO batches** (20 full and nine partial), uploading
145,511,072 encoded image bytes before Base64. YOLO batch P50/P95 was
2.927/3.887 s. The 31 Gemma requests had P50/P95 of 0.765/1.004 s, yielding
16.42 reviews/min across the run. HLS receipt to completed segment P50/P95 was
61.936/104.156 s across nine segments. The host provided no joint GPU memory or
website-assistant load telemetry for this window.

An earlier four-camera attempt encountered a remote HTTP 502. Its last saved
partial progress was 321 frames. It contributed no counts or throughput to the
completed trial above. The next deployment added bounded 502/504 inference
retries and transient status-poll retries. The successful run used fresh live
windows. The live job report does not count individual retry attempts.

## Run receipts

| Trial | Job ID | UTC start on December 11 |
|---|---|---|
| I-95, batch 1 | `job-60e63e42-dddd-4fcb-b8f3-9b6389fd3c04` | 18:20:55 |
| I-95, batch 16 | `job-0711a104-4cb5-4ba1-8928-9a8556ad9db2` | 18:24:18 |
| MD193 / MD586, batch 16 | `job-f675ed29-9dda-432f-a554-0c2476289454` | 18:25:25 |
| I-95, JPEG90 batch 16 | `job-fc6d353e-95ed-4f3c-9a1a-88d3f951322b` | 18:28:04 |
| Four cameras, PNG batch 16, interrupted by HTTP 502 | `job-88cbb03e-a4eb-40ce-9029-25dbe6dae62f` | 18:28:55 |
| Four cameras, PNG batch 16, completed | `job-49ae4328-e9df-4781-9ca2-f5054c2d379f` | 18:33:58 |

The two I-95 jobs ran on deployment `6f81a48f-29a0-482d-b98e-b4a88314e536`.
Operator receipts are saved locally under `.runtime/cerra-pilot-dec11/`.
[Run commands and metric definitions](../../webcam_site/CONTAINER.md)
