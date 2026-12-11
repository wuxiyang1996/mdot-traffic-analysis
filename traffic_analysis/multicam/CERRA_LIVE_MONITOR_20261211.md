# Four-camera CHART live monitor on CERRA, December 11, 2026

The monitor follows two freeways and two intersections and publishes counts while capture continues. Each camera keeps its newest complete HLS segment in memory. When inference falls behind, newer segments replace waiting ones. The table therefore reports how much footage actually contributed to each count. [Camera geometry](cameras.json) · [Container operation](../../webcam_site/CONTAINER.md)

The CPU container samples up to 4 frames per source second per camera and sends PNG images to the hosted YOLO11s FP16 detector in batches of up to 16. It tracks vehicles separately for each camera using source presentation timestamps (PTS). Freeway crossings trigger a single-vehicle crop review by Gemma 4 12B Q4_K_M (`gemma4-12b`). Intersections count entries into a configured polygon. The container issues model requests serially on the shared RTX 5090. [Prior CERRA pilot and model configuration](CERRA_YOLO_PILOT_20261211.md)

## Initial deployment trial

Job `job-5ba33d1c-5836-4866-87ab-67ac9d3b07aa` started at 13:54:13 EST and was stopped after **129.128 seconds**. The detector processed **199 sampled frames (92.47 frames/min)**. Gemma completed **55 crop reviews (25.56 reviews/min)**.

| Camera | Automatic crossings or entries | Observed source seconds | Completed / skipped / rejected segments |
|---|---:|---:|---:|
| I-95 / 403028 | 31 | 23.702 | 5 / 16 / 4 |
| I-495 / MD190 | 24 | 18.732 | 4 / 15 / 5 |
| MD193 / MD586 | 5 | 4.166 | 1 / 18 / 6 |
| MD355 / Cedar | unavailable | 0.000 | 0 / 12 / 9 |

Cedar continued receiving video, but the initial worker rejected entire segments containing a forward timestamp gap over 0.55 s. With zero observed time, it reported a null count. Vehicle accuracy was unevaluated.

## Timestamp check on the two intersection feeds

Between 13:55:49 and 13:56:15 EST, PyAV decoded five consecutive public CHART HLS segments per intersection. Across 980 frames, every frame had a timestamp and all timestamps advanced within each segment. The per-segment median frame interval ranged from 0.033 to 0.034 s on both feeds.

| Camera and media sequences | Decoded frames | First-to-last PTS span per segment | Segments containing a gap over 0.55 s | Number of gaps and range |
|---|---:|---:|---:|---|
| MD193 / MD586, 1276–1280 | 585 | 4.266–5.310 s | 2 of 5 | 4 gaps, 1.053–1.082 s |
| MD355 / Cedar, 1264–1268 | 395 | 5.306–8.533 s | 5 of 5 | 11 gaps, 1.067–2.165 s |

Cedar also had a 1.104 s gap between two adjacent segments. The updated worker processes continuous stretches on either side of a forward gap, resets the tracks at the gap and excludes the missing time from coverage. A track must establish a new crossing or entry after a reset.

## How to read the follow-up measurements

- **Count and flow.** Count is the number of tracked crossings in the configured freeway direction or entries into the intersection polygon during observed footage. Flow is count × 60 / observed source seconds. A null count means zero observed seconds. Freeway mean speed uses only crossings with a provisional estimate and is reported with its sample count.
- **Coverage.** Per-camera observed seconds sum the elapsed source time between consecutive analyzed samples within a continuous stretch. Divide by worker wall seconds for per-camera coverage. Skipped segments include live-edge replacements and known missing sequences. Rejected segments reached the worker but failed processing.
- **Throughput and delay.** Frames/min and reviews/min divide completed work across all cameras by worker wall minutes. Processing delay runs from receipt of a complete HLS segment to the count update, before Gemma crop review. Source encoding and upstream HLS buffering occur before this measurement. When polling status, each distinct camera update contributes at most one delay sample. The interval between successive observed updates describes the refresh cadence seen by the client.
- **GPU memory.** The CPU container has no host GPU telemetry, so joint YOLO/Gemma peak VRAM during monitoring is unknown. Separate host measurements at `num_ctx=2048` found **7.5 GiB for Gemma Q4** and **22.8 GiB for Gemma BF16**. [Host measurements](CERRA_HANDOFF.md)

## Deployed two-minute round

The four cameras started at 14:03:41 EST and the worker finished at 14:05:41 EST, including shutdown of in-flight work. The job was `job-a6724504-f55f-455f-ad1a-9f8a9f7a9baf` on deployment `787286f2-b1d5-4342-a36f-f0b44ccd54d7`. After the round the map retains the final observations. **Continue for 2 minutes** starts another round with the same cameras.

At 4 sampled FPS, the worker analyzed **262 frames in 120.48 wall seconds (130.48 frames/min)** and completed **60 Gemma reviews (29.88/min)**. These rates include capture, network, inference and tracking.

| Camera | Observed count | Observed video seconds (% of elapsed) | Segments analyzed / skipped / rejected | Mean provisional mph (tracks) |
|---|---:|---:|---:|---:|
| I-95 at I-195 | 32 | 18.93 (15.7%) | 4 / 19 / 0 | 56.10 (3) |
| I-495 at MD 190 | 29 | 15.67 (13.0%) | 4 / 20 / 0 | 26.84 (11) |
| MD 193 at MD 586 | 8 | 14.52 (12.0%) | 3 / 20 / 0 | Count only |
| MD 355 at Cedar Lane | 3 | 10.12 (8.4%) | 3 / 20 / 0 | Count only |

| Freeway | Gemma vehicle classes among observed crossings | Gate crossings / observed minute |
|---|---|---:|
| I-95 at I-195 | 25 passenger vehicles, 7 trucks | 101.4 |
| I-495 at MD 190 | 10 passenger vehicles, 16 uncertain, 2 trucks, 1 unreviewed | 111.07 |

The status observer captured 14 distinct camera updates. Receipt-to-count latency was **6.99 s median**, **13.21 s P95**. The median interval between consecutive updates observed on the same camera was **33.16 s**.

Coverage is partial on the shared host. Counts include only observed events, and the round has no independent count or speed accuracy measurement. Individual camera snapshots and the continuation button remain available on the [Pilot results page](https://test.sites.cerra.cloud/#pilot).

## Continuation verification

Anonymous Chromium displayed four separate live metric cards and four analyzed JPEG frames during the deployed round. After completion the desktop and mobile views both displayed an enabled **Continue for 2 minutes** button and stayed paused through the next status poll. The deployed route returned HTTP 409 for an out-of-date round ID. The production round was left paused.

A local Chromium click through the real HTTP handler and job backend, with deterministic inference results, started round 2 once and displayed both round and cumulative counts. All 59 pipeline, backend and operator tests passed, including simultaneous continuation requests and restart recovery.
