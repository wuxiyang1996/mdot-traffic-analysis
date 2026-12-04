# Nighttime traffic counts on I-95 at camera 403028

The archive contains 100 videos from 13 Maryland traffic cameras. This pilot uses 27 nighttime clips totaling 21 minutes from camera 403028, south of the I-95 interchange with I-195. Traffic on the near carriageway moves toward the lower right of the image. L1 is the auxiliary lane outside the double white line and L5 is next to the median. [Full video index](../MDOT_CHART/video_index.csv)

## Results

- The [pilot report](pilot_detection_report.docx) covers counts, vehicle classes, hourly flow rates and validation for five lanes. The [60-second annotated video](results/403028_001_annotated.mp4) shows the counting line, vehicle boxes and cumulative crossings over the source footage.
- Each lane was observed for 1,260.064 seconds. Flow in vehicles per hour per lane equals the number of crossings in that lane multiplied by 3,600 and divided by the observed seconds. [Lane totals](results/lane_summary.csv) · [Counts by clip and lane](results/clip_lane_counts.csv)
- The automated run recorded 675 crossings, including 370 passenger cars, 149 trucks, one bus and 155 vehicles of uncertain class. All 675 contributed to flow. The event ledger gives the clip, time, lane, class and evidence for each crossing. [Crossing events](results/crossings.csv)
- Of 397 crossings in L3 and L4, 139 tracks qualified for provisional speed estimates. Their combined median was 66.1 mph. Join the speed table to crossings using `track_id`. Each row reports a speed or an exclusion reason. [Speed estimates](results/speeds.csv) · [Calibration notes](camera_403028/calibration_notes.txt)
- The [archive export](results/dashboard.json) contains camera metadata, source clips, crossing events, lane statistics and manual validation metrics. The [live-window export](results/live_fused.json) contains acquisition times, events, lane flow rates and available speeds from one actual HLS capture. A dashboard can read each file independently.

## Review of uncertain vehicle classes

Reviewers inspected all 155 initially uncertain events in the original footage. In the first pass, they identified 65 passenger cars and 19 trucks. Of 16 events initially retained as vehicles of uncertain class, a second review identified five passenger cars and one pickup. Ten remained unclassified. Of 55 suspected duplicate or false events, 52 were linked to another record for the same vehicle, two were false triggers and one remained unresolved. The automated results above retain their original labels. The event-level review records each later decision.

[Replay by event](vehicle_review/review.html) · [Review of 16 vehicle classifications](vehicle_review/review_vehicle_types_16.csv) · [Review of 55 suspected triggers](vehicle_review/review_triggers_55.csv) · [All 155 reviews](vehicle_review/review_all_155.csv) · [Car-carrier event links](vehicle_review/car_carrier_links.csv)

## Detection and limitations

YOLO11s samples about 10 frames per second. A tracker associates vehicle boxes across frames and checks their direction of travel. A separate method follows paired headlights above and below the counting line and uses the vehicle body's occlusion of the road to reject some reflections. The two sets of observations are matched one-to-one using time and lateral position. Confirmed movements with insufficient evidence of vehicle type retain an uncertain label. Tracks continue across file boundaries within each continuous recording session and reset between the two sessions. [Detection and motion methods](DETECTION.md)

Counts cover the near carriageway at this fixed camera position. Two worn lane boundaries were interpolated, which can shift vehicles near a boundary into the adjacent lane. All 27 clips passed a fixed-background alignment check. [Lane geometry](camera_403028/video_reference.jpg) · [Camera alignment checks](results/pose_checks.csv)

Speed estimates use video timestamps and a local lane-marking interval measured from state orthophotography. They apply to tracks that meet the quality criteria in the two central lanes. The median describes only those qualifying tracks. The manual timings use the same aerial scale. Independent radar or surveyed distances are still needed to establish real-world accuracy. [Manual speed comparison](results/speed_manual_comparison.csv)

Clip 001 was the development clip. Manual and automated counts both totaled 38, with 34 matched vehicles, four misses and four unmatched detections. Clip 018 was withheld until the method was locked. Of 21 manual events, 20 matched, one was missed and there were no unmatched detections. All 20 matched events agreed on lane. Of the 19 with a definite manual class, 17 agreed on class. [Manual review protocol](validation/manual_review_notes.md) · [Clip 018 event matches](validation/matches_018.csv)

## Process one video

With the [detector environment and weights](DETECTION.md#reproduce-inference) available, pass a local MP4 from the fixed view of camera 403028 to the pipeline. From the repository root:

```powershell
python traffic_analysis/live_window.py "MDOT_CHART/expanded_samples/I-95_pilot/403028_I-95_2026-12-03_B15.mp4"
```

This runs detection, tracking, motion fusion and speed estimation on the file. It writes `403028_I-95_2026-12-03_B15.traffic.json` beside the video. Use `--output <path>` to choose another destination. The archive index and pilot reference clip from this repository are used to check the camera view.

- **Counts and flow.** `observation_vehicles` is the total number of automated crossings. Each entry in `lanes` gives the lane count and `flow_veh_h_lane`, calculated from that lane's count and the decoded video duration.
- **Vehicle type.** Each crossing in `events` has a `vehicle_class`. Each lane reports passenger cars, trucks, buses, motorcycles and uncertain events separately.
- **Speed.** Qualifying L3 and L4 events have a `provisional_mph` value. A null value and its `speed_status` explain when an estimate is unavailable. Each lane also reports its number of estimates and median speed in mph.

In the [single-video result for clip 018](results/replay_018.json), 45.034 seconds produced 20 crossing events: 17 passenger vehicles, two trucks and one uncertain. L4 had eight crossings (639.51 vehicles per hour per lane). Seven of the 12 L3/L4 crossings qualified for speed estimates. The L4 passenger vehicle at 10.501 seconds was estimated at 69.87 mph. Manual review counted 21 vehicles in this clip. [Validation matches](validation/matches_018.csv)

Check `status` before using any counts. A different camera view needs its own lane boundaries and counting line. Speed estimates also require a road-distance calibration for that view. When the view cannot be matched to the pilot geometry, the file result leaves lane metrics empty. The workflow has been tested on short nighttime freeway clips.

## Reproduce the analysis

Use Python in the environment described in the [detector setup](DETECTION.md). From the repository root, run the following commands. The full run replaces the generated outputs under `traffic_analysis`.

```powershell
cd traffic_analysis
python infer.py
python check_pose.py
python measure.py
python motion.py
python fuse.py
python speed.py
python evaluate.py --manual validation/manual_crossings_001.csv
python evaluate.py --manual validation/manual_crossings_018.csv
python preview.py
python export_dashboard.py
```

For a new observation from the official live feed, run the command below from the same directory. It captures complete HLS segments, checks that the camera still matches the reference view, and releases the temporary video on completion. The output distinguishes host receipt times from video presentation timestamps. Feeding these observations to the lab dashboard requires a platform-side data connection.

```powershell
python live_window.py --seconds 30 --fused --with-speeds --output results/live_new.json
```
