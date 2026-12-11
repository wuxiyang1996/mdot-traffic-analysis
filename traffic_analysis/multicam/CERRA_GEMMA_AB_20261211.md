# Cerra Gemma 4 12B comparison on freeway crossing crops

On December 11, 2026, the two remote 12B models returned the same vehicle
class for **7 of 12 crops (58.3%)**. For all five disagreements, Q4 returned
`passenger_vehicle`. BF16 returned `uncertain` for three and `truck` for two.
This sample has no independently labeled reference classes, so its accuracy
and the relative accuracy of the two models remain unknown.
Bo identifies the production Q4 model as Gemma 4 12B base and the BF16 source
as `gemma-4-12B-it-GGUF`. The observed differences may reflect both checkpoint
and quantization differences. [Provider model details](CERRA_HANDOFF.md)

## Sampling and requests

The 12 JPEGs came from the 225 freeway crossings in the December 8 replay.
We grouped events by camera and the detector's proposed class
(`passenger_vehicle` or `truck`). Within each of the six groups we visually
inspected candidates spaced across the source window and chose two distinct
tracks with a visible primary vehicle before calling either model. The set
includes small, blurry and shadowed vehicles as well as larger trucks. The
balanced selection gives each camera and detector class equal representation.
Buses and motorcycles had no separate detector group in this replay.
[Replay measurements](BENCHMARK_20261208.md)

The client sent the original JPEG bytes once per model, in the same order,
using the deployed five-class JSON-schema prompt and temperature 0. All 12
BF16 requests finished before the first Q4 request. Each request completed
before the next began. The production Q4 alias served the final request.

| Input in request order | SHA-256 prefix | Pixels | BF16 | Q4_K_M |
|---|---|---:|---|---|
| `i495_md190_21.jpg` | `ce761948218b` | 28 × 23 | uncertain | passenger_vehicle |
| `i495_md97_38.jpg` | `1b5e59dc5ec5` | 75 × 82 | truck | truck |
| `i95_403028_6.jpg` | `c097d33bb53a` | 84 × 39 | uncertain | uncertain |
| `i495_md190_227.jpg` | `37ce144ff3a1` | 51 × 89 | truck | truck |
| `i495_md97_153.jpg` | `e0bf7af4f989` | 45 × 44 | truck | passenger_vehicle |
| `i95_403028_73.jpg` | `6bd227e0686a` | 86 × 78 | truck | truck |
| `i495_md190_124.jpg` | `a9a6d1c107e8` | 42 × 28 | uncertain | passenger_vehicle |
| `i495_md97_277.jpg` | `0e9cfd32148c` | 73 × 50 | uncertain | passenger_vehicle |
| `i95_403028_88.jpg` | `837ced5ac6a5` | 99 × 51 | passenger_vehicle | passenger_vehicle |
| `i495_md190_230.jpg` | `7dce4e6923b4` | 34 × 32 | truck | passenger_vehicle |
| `i495_md97_305.jpg` | `f44c1f2e4dd7` | 50 × 55 | uncertain | uncertain |
| `i95_403028_186.jpg` | `4a9b2b253751` | 60 × 73 | truck | truck |

## Client response times and reviews per minute

| Cerra model alias | First request | Following 11 median | Following 11 range | Reviews/min, following 11 | Reviews/min, all 12 |
|---|---:|---:|---:|---:|---:|
| `gemma4-12b-bf16` | 26.25 s | 0.783 s | 0.681–0.925 s | 75.7 | 20.6 |
| `gemma4-12b` (Q4_K_M) | 11.39 s | 0.654 s | 0.507–0.895 s | 88.6 | 38.2 |

Timings cover a single crop from the workspace client through Cerra HTTPS,
including image encoding for transport, network round trip, shared-service wait
and JSON generation. Rates normalize the completed requests by the sum of
their elapsed times. Model residency and other users' requests were outside
the client's control. The first-request durations can include model loading.
These short runs measure the Gemma crop-review stage only.

Bo separately measured **7.5 GiB for Q4_K_M and 22.8 GiB for BF16** on the
shared 32 GiB RTX 5090 at `num_ctx=2048`. Loading BF16 at the gateway's
`num_ctx=8192` left about 2.4 GiB free. These are the operator's host
measurements. The HTTPS comparison had no access to concurrent GPU memory
telemetry. The local December 8 BF16 results use a different classifier
(candidate next-token scoring), and its local 4-bit run used NF4.

## Repeat from the repository root

Use Bash and an environment with the webcam site's CPU dependencies installed.
Supply the private credential bundle path and the directory of the saved
December 8 replay crops. Each invocation creates a new receipt with one full
image digest, label and elapsed time per request.

```bash
CROPS=.runtime/multicam-20261208/bf16_prefetch/detector_batch16_repeat0/crops
python -m traffic_analysis.multicam.compare_remote_gemma \
  --gemma-bundle /path/to/cerra-gemma-api-xiyang.zip \
  --output .runtime/gemma-ab-repeat.jsonl \
  "$CROPS"/{i495_md190_21,i495_md97_38,i95_403028_6,i495_md190_227,i495_md97_153,i95_403028_73,i495_md190_124,i495_md97_277,i95_403028_88,i495_md190_230,i495_md97_305,i95_403028_186}.jpg
```
