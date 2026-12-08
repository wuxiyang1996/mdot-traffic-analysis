# Tool-assisted vehicle review

The target is to match or exceed Astra's reported **26/32 agreement** on the
original 32 difficult nighttime vehicles, using the locally served Qwen 27B base
plus visual tools. The same runtime can call the lab Gemma API. Astra is neither
an online judge nor a fallback in this implementation.

**That target has not been verified.** The original `paired_results.csv` and
`inputs/case_*.jpg` are not present in this checkout. The supplied Gemma ZIP
contains a client and credentials, not those experiments. Public development
cases below must not be substituted for the original benchmark.

## Runtime

`agentic_review/agent.py` asks the base model to select a structured action,
executes it, returns the resulting images, and lets the model decide whether to
inspect again or finish. There are at most three tool actions and five model
requests per event by default. The model can finish immediately. The tool set is:

| Tool | Evidence returned |
| --- | --- |
| `inspect_crossing` | A magnified fixed scene window around the supplied crossing position in each original frame. This is not a vehicle tracker. |
| `crop` | A model-selected `box_pixels` region of an available image, with coordinates mapped to its original frame. |
| `brighten` | Gamma adjustment of existing pixels, explicitly not recovery of hidden body structure. |
| `show` | A previously observed image. |
| `sample_video` | Four actual frames at model-selected offsets within three seconds of the crossing. Only enabled in the extra-video condition. |

There is no synthetic reconstruction, arbitrary file access or shell tool. Image
and video checksums, source times, crop coordinates, actions, responses, token
usage and latencies are retained. Crops from the same frame share one source ID.
The model must identify the target rather than a neighbouring truck and cite
class-specific body evidence. A deterministic gate checks the declared identity,
body-cue category and citations. It cannot prove that a visual claim is true.

A definite answer receives a separate audit request to the **same base model**,
with the selected images but without the earlier answer. This is a fresh prompt,
not a statistically independent expert. Disagreement or inadequate evidence
returns `unknown`; agreement does not eliminate correlated mistakes. The
baseline uses the same policy and original images, one request and no tools or
audit. `--no-audit` allows a tool-only ablation.

This initial prototype accepts uncertain crossing events and produces suggested
classes and evidence. The subsequent [multitask review pipeline](TRAFFIC_REVIEW.md)
also checks source-selected high-risk events whose existing answers are definite,
as required by the current objective. Its separate accounting and geometry
stages export experimental counts and speed eligibility; neither prototype
overwrites the original dashboard classifications.

```mermaid
flowchart LR
    E[Uncertain crossing and source images] --> M[Base VLM]
    M -->|Select inspection| T[Bounded visual tool]
    T --> L[Images with source and time records]
    L --> M
    M -->|Finish| G[Check declared evidence and citations]
    G -->|Definite class| A[Fresh prompt to same base model]
    G -->|Insufficient evidence| U[Unknown]
    A -->|Consistent evidence| S[Suggested class]
    A -->|Disagreement| U
```

## Evaluation conditions

1. **Baseline:** original images, one Qwen request.
2. **Fixed frames:** the same original pixels, with adaptive crop/brightness tools
   and the evidence audit. This isolates the system's benefit without adding video.
3. **Video tools:** additional source frames are allowed. Report this separately
   because Astra's historical trial saw only the original four frames.

Keep per-class results alongside total agreement. Astra's reported breakdown is
12/12 passenger cars, 12/12 trucks and 2/8 unresolved cases retained as unknown.
An overall gain that introduces truck errors is a different tradeoff. The scorer
also reports paired wins/losses when per-case Astra outputs are supplied, request
counts and latency. Missing cases and runtime errors remain in the denominator.

The historical reference involved Astra, and these were selected difficult
cases. Even a complete 26/32 result establishes agreement on that sample, not
independent human-ground-truth accuracy or a whole-stream accuracy estimate.
Freeze the policy/code and input hashes before the original benchmark. Any later
policy tuning on those cases turns them into development data and requires new
independent acquisition and blind reference review for a generalisation check.
The user authorized Astra model references instead of human review; human
annotation is not a prerequisite. Agreement with Astra must still be identified
as model-reference agreement rather than human-ground-truth accuracy.
The original 32 may overlap the public development pool. Check event/video/time
and image identities when those assets become available; do not describe the
original set as held out without that check.

## Run locally

First use [QWEN.md](QWEN.md) to prepare the client, model and serving environment.
The agent server uses the BF16 base with its decision LoRA disabled: four RTX
A4000 GPUs, tensor parallelism 4, one active sequence, a 4096-token context and no
CPU offload. It serves only localhost on its allocated compute node.

From the repository root:

```bash
mkdir -p .runtime/jev .runtime/agentic
# Runs all three conditions sequentially and releases its server when finished.
sbatch traffic_analysis/agent_experiment.sbatch
```

Alternatively, start a persistent server with
`sbatch traffic_analysis/agent_server.sbatch`, wait for `/health`, then run clients
on the same allocation (replace `JOB_ID`):

```bash
srun --jobid=JOB_ID --overlap --ntasks=1 --cpus-per-task=1 \
  .venv-client/bin/python -m traffic_analysis.agentic_review.run \
  --manifest traffic_analysis/agentic_data/development_8_inputs.json \
  --output traffic_analysis/agentic_runs/my_fixed_run --mode fixed_frames

.venv-client/bin/python -m traffic_analysis.agentic_review.evaluate \
  --run traffic_analysis/agentic_runs/my_fixed_run \
  --labels traffic_analysis/agentic_data/development_labels.json
```

Use `--mode baseline` or `--mode video_tools` with a new output directory for the
other conditions. `--resume` requires exactly matching code, policy, inputs and
configuration. Stop a persistent server with `scancel JOB_ID` when finished.
Gemma uses `--backend gemma --access-file .runtime/gemma-original/access.json`
and does not require a GPU allocation; its quota counts every model request.
Never add that access file to version control.

## Import the original comparison

Inspect the actual CSV headers and images first. The importer requires explicit
column names rather than guessing which model's answer is the reference. For a
CSV with IDs such as `case_02` and one four-panel montage per case:

```bash
.venv-client/bin/python -m traffic_analysis.agentic_review.import_benchmark \
  --csv /path/to/paired_results.csv --asset-root /path/to/paired_model_comparison \
  --case-column case_id --image-pattern 'inputs/{case_id}.jpg' \
  --reference-column REFERENCE_COLUMN --astra-column ASTRA_COLUMN \
  --output traffic_analysis/agentic_data/original_32
```

Replace the uppercase column placeholders with actual headers. Alternatively,
`--images-column` can name a column containing a relative path or a JSON list of
four paths. `--label-map` accepts an explicit JSON map to `passenger_car`, `truck`
and `unknown`. `--metadata` accepts a JSON object keyed by case ID containing
optional `frame_times_s`, `target_time_s`, `target_xy`, `image_coordinate_size`,
`lane` and `video` source facts. The known crossing tool requires real coordinates
in the supplied original image; do not reuse full-frame coordinates on a montage.
Extra-video mode requires a source video and crossing time. A single montage
remains a single source image; the importer does not invent its panel geometry.

The importer verifies the expected 12/12/8 reference composition and writes two
files: `inputs.json` contains source facts and hashes; `labels.json` contains
reference and Astra answers. Only the offline evaluator reads the latter. Ensure
the image pixels themselves contain no reference answers. The solver does not
receive case IDs, previous labels or historical review prose in its prompts.

## Development evidence

The completed v4 comparison contains 48 decisions across two models and three
conditions, using the same eight cases and classification policy. All 106 model
requests returned valid outputs. These are development results, not Astra scores:

| Base model | Condition | Reference agreement | Known types correct (6) | Unknown retained (2) | Model calls | Median seconds/event |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 27B | Direct baseline | 4/8 | 3/6 | 1/2 | 8 | 18.77 |
| Qwen 27B | Same-frame tools + audit | 5/8 | 3/6 | 2/2 | 17 | 27.44 |
| Qwen 27B | Video tools allowed + audit | 4/8 | 3/6 | 1/2 | 17 | 31.59 |
| Gemma 4 12B | Direct baseline | 7/8 | 5/6 | 2/2 | 8 | 1.54 |
| Gemma 4 12B | Same-frame tools + audit | 4/8 | 4/6 | 0/2 | 28 | 4.63 |
| Gemma 4 12B | Video tools allowed + audit | 4/8 | 4/6 | 0/2 | 28 | 4.76 |

Neither model selected `sample_video` in the video-enabled condition. Thus that
condition did **not** test the benefit of additional frames; it tested a planner
that had the option but did not use it. The video decoder itself was separately
exercised on four verified source frames. Timing is from the local four-GPU
configuration and the remote lab endpoint, respectively, not a controlled
hardware-efficiency comparison.

The earlier short-prompt, label-only pilot scored **Qwen 7/8, Gemma 6/8 and JEV
6/8 on these exact same image hashes**. See
[the matched earlier-baseline subset](agentic_runs/legacy_baseline_subset.json).
Its prompt and serving configuration differ, so it is not a tool-only ablation;
however, it is an existing stronger Qwen system baseline that must not be omitted.
The new evidence-heavy prompt reduced Qwen's direct score from 7/8 to 4/8.

The current agent does not meet the replacement requirement or improve on the
earlier Qwen baseline. Qwen's same-frame
gain came from one unresolved case; all three known passenger vehicles remained
unknown. Gemma's tool loop regressed three cases relative to its baseline. In two
reference-unresolved cases, the model and its audit agreed on a definite passenger
classification after cropping. This confirms that same-model agreement and a
declared body cue do not verify actual vehicle use or target identity.

Use the [per-case comparison CSV](agentic_runs/comparison_v4.csv),
[aggregate report](agentic_runs/report_v4.json), and each run's `results.jsonl`
for decisions and traces. The exact shared inference implementation is archived
under `agentic_runs/v4_source`; `environment.json` records the serving setup.
The next substantive experiment should bind evidence to a verified vehicle track
and test deliberate selection of less-occluded source frames. It needs the
original comparison assets and a separate validation set before an accuracy claim
or automatic dashboard classification is justified.

`agentic_data/development_inputs.json` contains the 16 vehicle-class cases from
the earlier public development pilot. `development_8_inputs.json` selects the
first three passenger, first three truck and first two unresolved entries before
the v2 runs. These are engineering checks, not held-out benchmark results.

The first two-case smoke run is preserved as `agentic_runs/dev_fixed_v1_smoke`.
It completed valid tool loops but abstained on both known passenger vehicles.
Inspection showed misplaced crops; v2 adds a crossing-coordinate tool and makes
the normalised crossing location explicit. This is a documented development
change, not an improvement claim on the original 32.

The v2 run was stopped after two completed cases because the model supplied a
plausible pixel-coordinate box to the normalised-coordinate interface. Its
partial results remain in `dev_fixed_v2` and are not a completed comparison.
V3 uses an explicit `box_pixels` interface, with bounds checked against each
displayed image. The no-tool baseline is reused from `dev_baseline_v2`:
`agentic_runs/baseline_reuse_check.json` confirms that all eight baseline prompt
hashes exactly matched v3's no-tool prompts; the finish schema was unchanged.
Only the available tool interface changed between these versions.

V3 then exposed inconsistent answer fields (for example, `passenger_car` paired
with `ambiguous_van`), which the evidence gate rejected. The incomplete Qwen v3
run and complete Gemma v3 runs are retained as development failures. V4 explains
each evidence code in the prompt, generates the body evidence before the class,
and removes unavailable tools from the action schema. Both baselines are rerun
for v4 because the classification instructions changed. V4 results are the
comparison for the current implementation; earlier runs are not pooled into it.

Run the protocol tests with:

```bash
.venv-client/bin/python -m unittest traffic_analysis.agentic_review.test_agent
```
