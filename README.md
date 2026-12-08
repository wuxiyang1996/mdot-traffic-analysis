# Maryland freeway traffic video study

This study uses MDOT CHART video to count vehicles by lane, distinguish passenger vehicles from trucks, and estimate speeds in miles per hour. The archive contains 100 nighttime clips from 13 cameras on I-95, I-495, and I-695. The detection pilot covers 27 clips and 21 minutes at camera 403028 on I-95 south of the I-195 interchange. [Study brief](traffic_data_extraction_brief.docx) · [Video index](MDOT_CHART/video_index.csv) · [Capture notes](MDOT_CHART/sample_notes.txt)

Download the 100 source clips, five annotated examples, and SHA-256 checksums from the [public MDOT traffic video dataset on Hugging Face](https://huggingface.co/datasets/IntelligenceLab/mdot-traffic-videos).

## Live webcam processing

The [multi-camera infrastructure](traffic_analysis/multicam/README.md) resolves public CHART HLS streams, captures and processes independent webcams, counts freeway crossings and intersection entries, estimates provisional freeway speeds, and reviews vehicle types with resident Gemma 4 12B BF16. It includes bounded queues, source-timestamp tracking, recovery checks, Slurm jobs, setup scripts, and per-minute throughput, latency and GPU-memory reporting. The [December 8 benchmark](traffic_analysis/multicam/BENCHMARK_20261208.md) covers five captured cameras and a successful four-camera live run; accuracy remains unevaluated.

The new workflow publishes code, configuration and documentation. Experimental evidence and machine-readable results referenced under `traffic_review_data/`, `traffic_review_runs/`, `agentic_data/`, `agentic_runs/`, `qwen_pilot/` and `.runtime/` remain local; reproduction requires those inputs or a new capture. Model weights and virtual environments are prepared by the setup scripts.

## Pilot results

The detector recorded 675 crossing events in five lanes. The original labels were 370 passenger vehicles, 149 trucks, one bus, and 155 uncertain events. A single vehicle can trigger several events. The lane-flow tables retain the original counts so that the effect of manual review can be traced. [Pilot report](traffic_analysis/pilot_detection_report.docx) · [Lane totals and hourly flow](traffic_analysis/results/lane_summary.csv)

Review of the 155 uncertain events initially identified 65 passenger vehicles and 19 trucks. Of the 16 events held for another look at vehicle type, five could be identified as passenger vehicles and one as a pickup. Seven had insufficient body detail and three had visible van bodies whose passenger or cargo use remained unclear. Of the 55 suspected duplicate or false triggers, 52 were matched to another record of the same vehicle, two were caused by light or shadow on the roadway, and one remains unresolved. [Vehicle type review](traffic_analysis/vehicle_review/review_vehicle_types_16.csv) · [Trigger review and matching IDs](traffic_analysis/vehicle_review/review_triggers_55.csv)

The speed estimate passed the trajectory and calibration checks for 139 events in lanes L3 and L4. Their respective median speeds were 61.93 mph and 67.37 mph. An independent ground-speed reference is still needed to quantify absolute error. [Speed summary](traffic_analysis/results/speed_summary.csv) · [Calibration notes](traffic_analysis/camera_403028/calibration_notes.txt)

## View the evidence

Clone or download the repository, then open the [offline review viewer](traffic_analysis/vehicle_review/review.html) in a browser. Select an event to replay the source clip around the crossing. The [car-carrier example](traffic_analysis/vehicle_review/01_car_carrier_clip_002.mp4) shows how the cab and its load triggered several records. The [vehicle type comparison](traffic_analysis/vehicle_review/vehicle_type_evidence.jpg) shows an occluded vehicle, a high-roof van, and a pickup.

To obtain lane counts and flow rates, vehicle classes and provisional speeds in mph from a single pilot-camera MP4, follow the [single-video instructions](traffic_analysis/README.md#process-one-video). The [analysis guide](traffic_analysis/README.md) also covers batch reproduction, validation and dashboard exports.
