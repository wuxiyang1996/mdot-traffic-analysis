# Missed-vehicle recovery experiments: 6 December 2026

The new motion candidates and repeated Gemma checks are **not accepted for adding
vehicles to the event ledger**. A local detector veto removes many reflection
errors but also loses the only candidate linked to a previously unrepresented
unit. Original counts and the existing experimental dashboard are unchanged.
All references below are Astra model annotations, not human ground truth.

## Source diagnosis and candidate selection

Five unrepresented units in the first four-clip comparison were reconfirmed by
the separate Astra window review. Tracing the source motion code found nearby
responses rejected by the dark-body tests for three units. For the other two,
nearby responses were suppressed by a stronger maximum at a different position
and time. Proximity to a reference unit does not verify the response's identity.

The frozen source-only development variants on clips 005, 010 and 020 contain
74 original-policy proposals, 141 with relaxed dark-body tests, 118 with
direction-aware suppression, and 235 with both changes. These are motion peaks,
not vehicle counts. The local rerun is not a bitwise reproduction of the archived
motion output: clip 010 produces 29 rather than 28 peaks, and some coordinates
or times differ slightly. A direct rerun of the original function and the new
trace agree exactly under the same local inputs. Archived outputs are preserved.

To avoid consuming the reserved next test, this diagnosis omits adjacent source
clips 006 and 019 and excludes affected boundary intervals. Its source hashes,
cache receipts and code snapshots are retained. The candidate review includes
all 67 additional relaxed-body peaks and nine original-peak controls selected by
a stable hash, before reading their Astra candidate annotations.

## Gemma and actual source-frame retrieval

Each of the 76 candidates has twelve real source frames. Gemma accepts at most
four images per request: a first twelve-image capability probe failed with HTTP
400 and is retained. The completed experiment starts with four native frames,
then retrieves a disjoint four-frame group for each front/unknown proposal.
Two front votes must cite observed times within 0.35 seconds; disagreement stays
unknown. A third group is available for an initially unknown answer, but no case
used it. The second call does not see the first answer.

Astra annotated 11 front crossings, 21 later vehicle parts and 44 reflections or
background signals. The 67 additional peaks contain only two front crossings;
the nine controls are all fronts. Results must therefore be separated by source
candidate group.

| Policy, all 76 candidates | Correct front claims / all front claims | Fronts retained / 11 | Reflections incorrectly called fronts | Unknown answers |
| --- | ---: | ---: | ---: | ---: |
| Initial four frames | 10/58 | 10/11 | 44 | 0 |
| Conditional additional frames | 6/36 | 6/11 | 29 | 22 |
| Conditional frames + full-frame detector veto | 5/6 | 5/11 | 1 | 52 |
| Conditional frames + local-crop detector veto | 1/1 | 1/11 | 0 | 57 |

On the **67 additional peaks alone**, front-claim precision is 2/50 before
retrieval, 2/32 after retrieval, 1/2 with the full-frame detector veto, and no
positive claims with the crop veto. The full-frame detector's one retained true
front belongs to an already represented vehicle. The only confirmed previously
unrepresented front, `010-v001`, is rejected by both detector conditions.
These identity/novelty diagnostics use reference labels after inference; they
are not an implemented runtime novelty filter or authorization to add counts.

## Detector tool

Both conditions use the same pinned YOLO11s weights and all twelve unannotated
original frames. One detects on the full 640×480 frame, the other on the packet's
native 240×290 target-region crop. Both request an internal input size of 960,
confidence 0.10 and NMS IoU 0.55. Predictions are mapped back to original pixels.
The model never receives the colored source-packet markers as input.

Body support requires boxes within eight source pixels of the fixed target in
at least two distinct decoded frames within 0.205 seconds of the target time.
Crop-boundary boxes are excluded. This checks nearby body evidence; it does not
verify target identity, the front crossing or a new traffic unit.

Full-frame support covers 8/32 reference body signals and 3/44 reflections.
Crop support covers 1/32 body signals and 0/44 reflections. Cropping did not
improve this fixed configuration. Its low coverage prevents a useful automatic
recovery policy despite fewer false claims. No post-result threshold change is
included in these scores. See the official [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/)
for the model family; this experiment pins Ultralytics 8.3.200.

## Resources, evidence and environment

The completed Gemma experiment has 76 results, zero case errors, 134 HTTP
requests and 58 additional frame-group retrievals. Including the failed
capability probe, this stage used 135 HTTP requests. Every completed-run attempt
has a durable start and finish record. Median per-candidate wall time was 2.25 s,
and the 95th percentile was 3.31 s. Three Astra candidate-annotation tasks used
Codex quota; internal Astra tokens and dollar billing are not exposed.

Detector job 8758648 completed successfully in 1m42s on one RTX A4000 and released
the GPU. It ran 1,824 local image inferences: 76 candidates × 12 frames × two
conditions. Median candidate time for source decoding and both detector
conditions was 0.38 s, excluding model/environment startup. This is not a
production throughput measurement. The scorer verifies 988 packet images, model
code snapshots, journal completeness, detector source timestamps and result
hashes before producing [the machine-readable report](traffic_review_runs/recovery_report.json).

The detector environment uses local PyAV 16.1.0 and SciPy 1.15.3, with existing
Torch/torchvision and headless OpenCV accessed through a read-only package path.
The headless distribution provides `cv2`; pip reports that Ultralytics names the
separate `opencv-python` distribution in its metadata. No headful replacement
was installed. Weights SHA-256:
`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.

An installation command mistakenly resolved the virtualenv Python symlink to
its base interpreter and upgraded the base conda environment's PyAV from 16.0.1
to 16.1.0. PyAV 16.0.1 was reinstalled there and its imported version/path checked.
Byte-for-byte restoration is not claimed. The corrected setup script validates
both parent and child `sys.prefix` and preserves the virtualenv executable path.
The [environment receipt](traffic_review_runs/body_detector_environment_setup.json)
records the incident, restoration and actual module locations.

```bash
.venv-detector/bin/python traffic_analysis/setup_body_detector.py
# For a new run, choose a fresh output directory in the batch script.
sbatch traffic_analysis/body_detector.sbatch
.venv-client/bin/python -m traffic_analysis.traffic_review.recovery_evaluate
.venv-client/bin/python -m unittest traffic_analysis.traffic_review.test_recovery traffic_analysis.traffic_review.test_body_detector
```

These are development experiments on previously reviewed footage. They do not
replace the missing original 32-case test, establish absolute speed accuracy,
or change the fixed policy for the separate reserved-clip confirmation.
