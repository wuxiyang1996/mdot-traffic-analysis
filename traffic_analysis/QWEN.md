# Qwen / JEV replacement for the CERRA Gemma client

The client preserves the supplied `ask(prompt, image_paths=(), max_tokens=200,
schema=None)` interface. Qwen chat uses the unchanged multimodal backbone in
`autotrust/JEV-27B-VL`; JEV System 1 additionally loads its decision LoRA and
applies the bundled decision-head bias and temperature to option log probabilities.

The requested model alias now resolves to
[`autotrust/AutoTrust-Decider-Pro-Vision-27B`](https://huggingface.co/autotrust/AutoTrust-Decider-Pro-Vision-27B).
The model card identifies the backbone as Qwen3.8-27B, with architecture
`Qwen3_5ForConditionalGeneration`. The pinned revision is
`9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a`.
This checkout starts at repository commit `190c5ed`.

## Completed pilot: 5 December 2026

All 96 image requests succeeded: the same 32 task cases for each backend,
covering 29 distinct events from 15 checksum-verified source videos.
These are new public-review cases, not the previous private 32-case comparison.

| Backend | Vehicle-class agreement | Trigger-label agreement | Median request time, class / trigger |
| --- | --- | --- | --- |
| CERRA Gemma 4 12B | 12/16 | 6/16 | 0.92 / 0.93 s |
| Qwen base chat, thinking disabled | 13/16 | 11/16 | 9.27 / 8.63 s |
| JEV System 1, full decision adapter | 12/16 | 10/16 | 6.07 / 6.36 s |

All three models matched the 12 clear vehicle-type references. Qwen also chose
`unknown` on one of four unresolved examples. On eight known duplicate events,
Gemma detected zero, Qwen seven and JEV four. However, **Qwen would wrongly
suppress 3/6 independent-vehicle controls and JEV 1/6** if their trigger labels
were used to delete events automatically. Keep human confirmation for count
corrections. The compatible Qwen client is ready for review experiments; this
pilot does not establish a safe unattended replacement for the counting logic.

The local run used four RTX A4000 GPUs, BF16 weights, TP=4 and 4 GiB of CPU
offloading per worker. Its latency is not directly comparable to the remotely
hosted Gemma server. Slurm job `8730413` completed with exit code `0:0`; the
service stopped and the GPU allocation was released. Three client protocol
tests passed, and an additional text control verified the JEV probability path.

[Per-case comparison](qwen_pilot/comparison.csv) ·
[Full pilot summary](qwen_pilot/pilot_report.json) ·
[Gemma responses](qwen_pilot/gemma_results.jsonl) ·
[Qwen responses](qwen_pilot/qwen_results.jsonl) ·
[JEV responses and probabilities](qwen_pilot/jev_results.jsonl)

## Environments

Run commands from the repository root. The current workspace has:

- `.venv-client`: Python 3.10, OpenCV, Pillow, Requests and Hugging Face Hub.
- `.venv-jev`: Python 3.10, using the existing Video_Skills serving packages
  read-only through `jev_shared_runtime.pth`. The shared environment was not
  modified. Versions: vLLM 0.25.1, PyTorch 2.11.0, Transformers 5.14.1.
- `.models/JEV-27B-VL`: approximately 56 GB of BF16 weights plus the decision
  adapter, tokenizer and calibration files. `download_complete.json` records
  the pinned model identity after all downloads finish.

The shared serving package directory must remain available for the current
`.venv-jev` to work. For an independent installation on another machine, omit
`SERVER_SITE_PACKAGES`:

```bash
PYTHON=python3.10 bash traffic_analysis/setup_qwen.sh
.venv-client/bin/python traffic_analysis/download_jev.py
```

To reproduce the current lightweight environment layout on this cluster:

```bash
PYTHON=/fs/gamma-projects/vlm-robot/conda/envs/swift/bin/python \
SERVER_SITE_PACKAGES=/fs/gamma-projects/vlm-robot/Video_Skills/.venv-qwen35-vllm/lib/python3.10/site-packages \
  bash traffic_analysis/setup_qwen.sh
```

Full package lists and model/configuration hashes are in
[`qwen_pilot/environment.json`](qwen_pilot/environment.json),
[`client_requirements.lock.txt`](qwen_pilot/client_requirements.lock.txt) and
[`server_requirements.lock.txt`](qwen_pilot/server_requirements.lock.txt).
The client itself only uses the Python standard library; the image preparation
and download scripts need the client environment's additional packages.

## Serve and call

In an allocated GPU session, serve on localhost:

```bash
# Two 48 GB GPUs; no quantization.
TP=2 bash traffic_analysis/serve_jev.sh
# Alternatively, one >=80 GB GPU:
TP=1 bash traffic_analysis/serve_jev.sh
# Four 16 GB Ampere GPUs, with 4 GiB of weights offloaded per worker:
TP=4 CPU_OFFLOAD_GB=4 bash traffic_analysis/serve_jev.sh
```

To allocate GPUs and keep just the service running for up to four hours:

```bash
mkdir -p .runtime/jev
sbatch traffic_analysis/jev_server.sbatch
# Small-GPU profile used in this trial:
sbatch --qos=high --gres=gpu:rtxa4000:4 --export=ALL,TP=4,CPU_OFFLOAD_GB=4 \
  traffic_analysis/jev_server.sbatch
```

Find the assigned node in `squeue -u "$USER"` or the serving log. Run the client
on that node, or forward its loopback port from a login node with
`ssh -N -L 8027:127.0.0.1:8027 <assigned-node>`. Stop the service allocation with
`scancel <job-id>`. The pilot batch below stops its service when evaluation ends.

The latter is the memory-saving profile validated in this pilot.
CPU offloading preserves BF16 weights but may substantially increase latency.
The default context is 8,192 tokens, at most four images per request and four
concurrent sequences. The model card requires no more than eight sequences for
correct multimodal LoRA probabilities. The pilot sends requests sequentially.

vLLM 0.25.1 also omits the LM-head LoRA declaration on this model class.
`jev_vllm_plugin.py`, registered only in `.venv-jev`, enables the existing nested
`LogitsProcessorWithLoRA` implementation for `language_model.lm_head`. This is
required to load JEV's trained decision head. The plugin is version-guarded and
does not modify the shared vLLM installation or model weights. The launcher
loads it through vLLM's general-plugin mechanism. `setup_qwen.sh` registers it;
to register it separately, run `.venv-jev/bin/python traffic_analysis/jev_vllm_plugin.py`.

The upstream `serve_decide.py` imports a vLLM development-only server layout
absent from the installed version. The launcher therefore uses standard vLLM;
`VLMClient.decide()` implements the model card's documented client-side method.
There is no `/v1/decide` HTTP route in this deployment. The client requests every
allowed option token, disables top-k/top-p truncation, applies the decision-head
bias and temperature, and rejects incomplete probability distributions. Native
choices are limited to 2–16 options. These probabilities have not been calibrated
against this traffic task.

```bash
export QWEN_BASE_URL=http://127.0.0.1:8027/v1
export QWEN_MODEL=autotrust/JEV-27B-VL
.venv-client/bin/python traffic_analysis/qwen_client.py \
  'Is the marked vehicle a car or a truck?' /path/to/frame.jpg
```

Replace the previous import with:

```python
from traffic_analysis.qwen_client import ask, VLMClient
answer = ask(prompt, image_paths, max_tokens=200, schema=schema)
decision = VLMClient().decide(prompt, image_paths, ["passenger car", "truck", "unknown"])
```

`QWEN_ACCESS_FILE` can point to a private JSON containing `base_url`, `model` and
optionally `api_key`; otherwise the environment variables above apply.
`QWEN_MODEL_DIR` selects the local decision-head/calibration directory.
Keep the server on localhost; use an SSH tunnel for clients on another host.
The Gemma access configuration supplied in the ZIP is stored only under
`.runtime/gemma-original`, with restricted filesystem permissions and Git ignores.

## Reproduce the new 32-case pilot

The supplied ZIP contains the Gemma client and access configuration, not the
earlier private 32-case experiment. This is a **new development pilot** from the
published review CSVs, with 16 vehicle-class cases and 16 trigger cases. It uses
six passenger cars, six trucks, four unresolved classes, six independent vehicle
triggers, eight duplicate triggers and two false triggers. Cases are selected
deterministically across the public review tables; near-boundary events are
excluded because they need neighboring clips. Some events occur in both tasks.
This is not an independent held-out evaluation or a prevalence estimate.

Each request receives the same four full 640×480 JPEG frames, at offsets
−0.6, 0, +0.6 and +1.2 seconds, with the fixed target location and timestamps
marked. The preparation script verifies source video SHA-256 checksums; the
runner verifies every image hash. The model input contains no review decisions
or review explanations. Reference labels are used only after inference.

```bash
.venv-client/bin/python traffic_analysis/prepare_qwen_pilot.py
# In the GPU session, after the server becomes healthy:
.venv-client/bin/python traffic_analysis/run_qwen_pilot.py --backend qwen
.venv-client/bin/python traffic_analysis/run_qwen_pilot.py --backend jev
# Optional Gemma baseline with the supplied private config:
.venv-client/bin/python traffic_analysis/run_qwen_pilot.py --backend gemma \
  --access-file .runtime/gemma-original/access.json
```

The runner saves each raw response immediately, includes failed requests in the
denominator, exits nonzero on errors and refuses to overwrite prior results.
Use `--output /path/to/new_results.jsonl` for a fresh run. The generated summary
contains agreement with public review labels, per-task confusion counts and
median end-to-end request time; comparing latency across remote Gemma and a
local offloaded server does not isolate model compute speed.

For a self-contained GPU batch that starts the service, runs both local
backends, then releases the allocation:

```bash
mkdir -p .runtime/jev
sbatch traffic_analysis/jev_pilot.sbatch
# Alternative small-GPU profile:
sbatch --qos=high --gres=gpu:rtxa4000:4 --export=ALL,TP=4,CPU_OFFLOAD_GB=4 \
  traffic_analysis/jev_pilot.sbatch
```

These experiments write separate outputs under `qwen_pilot`; the existing
crossing, count, speed and review tables are preserved. Model-only visual
classification does not establish calibrated vehicle speed in mph. Keep the
existing geometric speed pipeline when changing the review model.

Protocol checks:

```bash
.venv-client/bin/python -m unittest discover -s traffic_analysis -p test_qwen_client.py
```
